from __future__ import annotations

import functools
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
import soundfile as sf

from secretarybird import engine
from secretarybird.check import CLIP
from secretarybird.settings import Settings

if TYPE_CHECKING:
    from parakeet_mlx import ParakeetTDT
from secretarybird.standins import dictate_clip

MISSING = "Parakeet v2 at the pinned revision is not on this Mac"


def need_checkpoint() -> None:
    """Skip when the checkpoint is not on this Mac, or fail when SECRETARYBIRD_MODEL_TESTS=1 asked for the tests."""
    try:
        engine.snapshot()
    except engine.ModelError:
        if os.environ.get("SECRETARYBIRD_MODEL_TESTS") == "1":
            pytest.fail(MISSING)  # Without this, `pixi run test-model` would exit 0 having run nothing.
        pytest.skip(MISSING)


@pytest.fixture(scope="module")
def model() -> ParakeetTDT:
    """Load Parakeet v2 at full precision."""
    need_checkpoint()
    return engine.load("float32")


@pytest.mark.model
@pytest.mark.parametrize("precision", ["bfloat16", "int8", "int4"])
def test_the_bundled_clip_is_transcribed_at_a_smaller_precision(precision: str) -> None:
    need_checkpoint()
    loaded = engine.load(precision)
    samples, _ = sf.read(CLIP, dtype="float32")
    entry = dictate_clip(
        samples, functools.partial(engine.transcribe, loaded), functools.partial(engine.warm, loaded), Settings()
    )
    assert entry.text == "He tried to think how it could be."


def no_checkpoint() -> None:
    raise engine.ModelError


def test_a_missing_checkpoint_skips_the_model_tests_unless_they_were_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "snapshot", no_checkpoint)
    monkeypatch.delenv("SECRETARYBIRD_MODEL_TESTS", raising=False)
    with pytest.raises(pytest.skip.Exception):
        need_checkpoint()
    monkeypatch.setenv("SECRETARYBIRD_MODEL_TESTS", "1")
    with pytest.raises(pytest.fail.Exception):
        need_checkpoint()


@pytest.mark.model
def test_the_bundled_clip_is_transcribed_and_pasted(model: ParakeetTDT) -> None:
    samples, _ = sf.read(CLIP, dtype="float32")
    entry = dictate_clip(
        samples, functools.partial(engine.transcribe, model), functools.partial(engine.warm, model), Settings()
    )
    # The silence in the release tail adds the full stop.
    assert entry.text == "He tried to think how it could be."
    assert entry.outcome == "pasted"
    assert {"warm_up", "warm_wait"} <= set(entry.timings_ms)


@pytest.mark.model
def test_the_loaded_model_has_no_librosa(model: ParakeetTDT) -> None:
    script = (
        "import sys, soundfile as sf, secretarybird.cli\n"
        "from secretarybird import engine\n"
        "from secretarybird.check import CLIP\n"
        "model = engine.load('float32')\n"
        "print(repr(engine.transcribe(model, sf.read(CLIP, dtype='float32')[0])))\n"
        "print(*sys.modules)\n"
    )
    run = subprocess.run([sys.executable, "-"], input=script, capture_output=True, text=True, check=True)
    text, modules = run.stdout.split("\n", 1)
    assert text == repr(engine.transcribe(model, sf.read(CLIP, dtype="float32")[0]))
    librosa_and_its_imports = {"librosa", "numba", "llvmlite", "scipy", "sklearn"}
    assert not {name.partition(".")[0] for name in modules.split()} & librosa_and_its_imports
