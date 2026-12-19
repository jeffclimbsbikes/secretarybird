"""Load the speech model once and keep it warm. It is Parakeet TDT 0.6B v2 on parakeet-mlx, at the pinned revision."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, get_args

import huggingface_hub.constants
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from parakeet_mlx import ParakeetTDT, from_pretrained
from parakeet_mlx.audio import get_logmel

from secretarybird import model_files
from secretarybird.saving import SAMPLE_RATE

REPO = model_files.MODEL.repo
REVISION = model_files.MODEL.revision
Precision = Literal["float32", "bfloat16", "int8", "int4"]
PRECISIONS = get_args(Precision)
QUANTIZED_BITS = {"int8": 8, "int4": 4}
QUANT_GROUP_SIZE = 64
CACHE_LIMIT_BYTES = 512 * 2**20  # Without a cap, MLX keeps about 15 GB of freed buffers.
WARM_UP_S = 1.0


class ModelError(RuntimeError):
    """Raised when the checkpoint is not on this Mac at the pinned revision, or is not a Parakeet TDT model."""


def snapshot() -> Path:
    """Return the pinned checkpoint's folder: the app's download once complete, otherwise the Hugging Face cache."""
    downloaded = model_files.folder()
    if model_files.installed(downloaded):
        return downloaded
    huggingface_hub.constants.HF_HUB_OFFLINE = True  # Only model_files.download uses the network, when asked.
    try:
        return Path(snapshot_download(REPO, revision=REVISION, local_files_only=True))
    except LocalEntryNotFoundError:
        raise ModelError(
            f"{REPO} at revision {REVISION[:7]} is not on this Mac: open Secretarybird.app once to download it, "
            f"or get it with `hf download {REPO} --revision {REVISION}`"
        ) from None


def present() -> bool:
    try:
        snapshot()
    except ModelError:
        return False
    return True


def load(precision: str) -> ParakeetTDT:
    mx.set_cache_limit(CACHE_LIMIT_BYTES)
    bits = QUANTIZED_BITS.get(precision)
    # Quantizing from bfloat16 rather than float32 keeps the load peak near 2 GB instead of 2.8 GB, same accuracy.
    dtype = getattr(mx, precision) if bits is None else mx.bfloat16
    model = from_pretrained(str(snapshot()), dtype=dtype)
    if not isinstance(model, ParakeetTDT):
        raise ModelError(f"{REPO} loaded as a {type(model).__name__}, not a Parakeet TDT model")
    if bits is not None:
        nn.quantize(model, group_size=QUANT_GROUP_SIZE, bits=bits)
    mx.eval(model.parameters())
    mx.clear_cache()  # Free buffers left from converting or quantizing the weights before the warm-up.
    warm(model)
    return model


def warm(model: ParakeetTDT) -> None:
    """Run the model once on silence to compile the kernels and keep the weights resident.

    An idle model costs 250-600 ms on its next call.
    """
    transcribe(model, np.zeros(round(WARM_UP_S * SAMPLE_RATE), dtype=np.float32))


def transcribe(model: ParakeetTDT, samples: np.ndarray) -> str:
    """Return the model's text for 16 kHz mono samples, trimmed and otherwise unchanged."""
    mel = get_logmel(mx.array(samples, dtype=mx.float32), model.preprocessor_config)
    return model.generate(mel)[0].text.strip()


def free_cache() -> None:
    mx.clear_cache()


class Engine(Protocol):
    """Transcribe 16 kHz mono samples."""

    def transcribe(self, samples: np.ndarray) -> str: ...

    def warm(self) -> None: ...


@dataclass
class LocalEngine:
    model: ParakeetTDT

    @classmethod
    def load(cls, precision: str) -> LocalEngine:
        return cls(load(precision))

    def transcribe(self, samples: np.ndarray) -> str:
        return transcribe(self.model, samples)

    def warm(self) -> None:
        warm(self.model)
