"""Load the settings from settings.toml on top of the defaults.

An unknown setting or a bad value stops the load.
"""

from __future__ import annotations

import threading
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from annotated_types import Ge, Le
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from secretarybird import tomlfile
from secretarybird.engine import Precision
from secretarybird.keys import Modifier, StrayKeys
from secretarybird.pause_media import PauseMedia, PauseWhen

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pydantic_core import ErrorDetails

DEFAULT_FILE = Path("~/.config/secretarybird/settings.toml").expanduser()

Seconds = Annotated[float, Field(ge=0, le=10)]


class Settings(BaseModel):
    """Secretarybird settings: ~/.config/secretarybird/settings.toml."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        # A TOML int is accepted as a float, but a bool or a string is never accepted as a number.
        strict=True,
        allow_inf_nan=False,
        validate_default=True,
        hide_input_in_errors=True,
        title="Secretarybird settings",
        field_title_generator=lambda name, _info: name,
    )

    dictation_key: Modifier = Field("right_option", description="The key you hold to dictate.")
    release_tail_s: Seconds = Field(0.3, description="Seconds of audio kept after you release the key.")
    restore_delay_s: Seconds = Field(1.0, description="Seconds before your previous clipboard is restored.")
    mic_start_warning_s: Seconds = Field(
        0.2, description="Show a warning if the microphone takes longer than this to start."
    )
    max_recording_s: float = Field(
        300.0, ge=1, le=3600, description="Longest recording. A longer hold is stopped and transcribed."
    )
    stray_keys: StrayKeys = Field(
        "paste",
        description=(
            "What another key does after the first 0.3 s of a hold: keep recording and paste, keep recording and copy, "
            "or cancel and save to History. Esc always cancels."
        ),
    )
    precision: Precision = Field("float32", description="Model weight precision. Smaller values use less memory.")
    pill: bool = Field(True, description="Show the pill at the bottom of the screen.")
    pause_media: PauseMedia = Field(
        "off",
        description=(
            "Pause what is playing while you dictate, and resume it after: off or pause. Needs System Audio Recording."
        ),
    )
    pause_media_when: PauseWhen = Field(
        "speakers", description="Pause only when the sound comes from the Mac's speakers, or on any output."
    )
    sounds: bool = Field(False, description="Play start and stop sounds (app only).")
    menu_previews: bool = Field(False, description="Show dictation text in the Paste Recent menu (app only).")
    microphone: str = Field(
        "", description="Core Audio UID of the microphone. Empty means the system default (app only)."
    )
    typing_wpm: float = Field(
        40.0, ge=5, le=250, description="Your typing speed, used for Home's time-saved figure (app only)."
    )


class SettingsError(ValueError):
    """A setting is unknown or its value cannot be used."""


def bounds(name: str) -> tuple[float, float]:
    """Return a number setting's lowest and highest allowed values."""
    meta = Settings.model_fields[name].metadata
    low = next(m.ge for m in meta if isinstance(m, Ge))
    high = next(m.le for m in meta if isinstance(m, Le))
    return float(low), float(high)


UNITS = {"_s": " seconds", "_wpm": " words per minute"}
KINDS = {
    "float_type": "a number",
    "bool_type": "true or false",
    "string_type": "a string",
    "finite_number": "a finite number",
}


def _said(error: ErrorDetails) -> str:
    name = str(error["loc"][0])
    kind = error["type"]
    if kind in KINDS:
        return f"{name}: must be {KINDS[kind]}"
    if kind == "literal_error":
        return f"{name}: must be one of {error.get('ctx', {}).get('expected', '')}"
    if kind in {"greater_than_equal", "less_than_equal"}:
        low, high = bounds(name)
        unit = next((u for suffix, u in UNITS.items() if name.endswith(suffix)), "")
        return f"{name}: must be between {low:g} and {high:g}{unit}"
    return f"{name}: {error['msg']}"


def _settings(values: Mapping[str, object]) -> Settings:
    try:
        return Settings.model_validate(values)
    except ValidationError as error:
        # Leave out the input values so that an error never shows a value such as a device name.
        errors = error.errors(include_input=False, include_url=False)
    unknown = sorted(str(e["loc"][0]) for e in errors if e["type"] == "extra_forbidden")
    if unknown:
        raise SettingsError(
            f"unknown setting {', '.join(unknown)}; the settings are {', '.join(Settings.model_fields)}"
        )
    raise SettingsError("; ".join(_said(e) for e in errors))


def load(path: Path) -> Settings:
    """Load the defaults, then the values in `path`. Only the default file may be missing."""
    values: dict[str, object] = {}
    if path != DEFAULT_FILE or path.exists():
        try:
            values.update(tomllib.loads(path.read_text(encoding="utf-8")))
        except UnicodeDecodeError:
            # The decode error's own message quotes bytes of the file, so it is left out.
            raise SettingsError(f"{path}: not UTF-8 text") from None
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise SettingsError(f"{path}: {error}") from None
    return _settings(values)


def parse(text: str) -> Settings:
    try:
        return _settings(tomllib.loads(text))
    except tomllib.TOMLDecodeError as error:
        raise SettingsError(f"not TOML: {error}") from None


def parse_values(text: str) -> dict[str, Any]:
    """Run `parse` in the form that the file writer expects of its loader."""
    return parse(text).model_dump()


class Live[T]:
    """Hold a value shared across threads. Reads never block on I/O."""

    def __init__(self, value: T) -> None:
        self._value = value
        self._lock = threading.Lock()

    def get(self) -> T:
        with self._lock:
            return self._value

    def set(self, value: T) -> None:
        with self._lock:
            self._value = value


class SettingsFile:
    """Read and write settings.toml through the single file writer.

    Keep both the settings this run started with and the settings saved since.
    """

    def __init__(self, path: Path, submit: Callable[[Callable[[], object], Callable[[object], None]], None]) -> None:
        self.path, self.submit = path, submit  # `submit` belongs to the file writer.
        self.launched = Settings()  # Saved changes take effect only after a relaunch.
        self.live = Live(Settings())

    def load(self) -> None:
        """Read the file at launch. Raise SettingsError when the file cannot be used."""
        self.launched = load(self.path)
        self.live.set(self.launched)

    def current(self) -> Settings:
        return self.live.get()

    def save(
        self, changes: Mapping[str, object], done: Callable[[object], None], decimals: Mapping[str, int] | None = None
    ) -> None:
        """Write `changes` through the file writer.

        Once the write finishes, in the writer's order, the live value takes the changes and `done` gets the result.
        """

        def written(result: object) -> None:
            if not isinstance(result, BaseException):
                self.live.set(Settings.model_validate({**self.current().model_dump(), **changes}))
            done(result)

        changes = dict(changes)
        self.submit(lambda: tomlfile.write(self.path, changes, parse_values, decimals), written)
