"""Build the Settings page, with the controls over settings.toml and the login item."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, override

import AppKit

from secretarybird import audio_devices, keys, logs, settings, store, tomlfile
from secretarybird.engine import PRECISIONS, Precision
from secretarybird.keys import DICTATION_KEYS, STRAY_KEYS
from secretarybird.logs import log
from secretarybird.macos import login_item
from secretarybird.macos.login_item import Result, Status, Switch
from secretarybird.pause_media import PAUSE_MEDIA, PAUSE_WHEN
from secretarybird.sounds import Cue, Player
from secretarybird.ui import design
from secretarybird.ui.design import SPACE_M, SPACE_S, SPACE_XL, SPACE_XS, Style
from secretarybird.ui.shell import Page

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import datetime

    from secretarybird.audio_devices import Device
    from secretarybird.ui.shell import PageFactory, Shell


PRESS_TO_CONFIRM = "Press it now to confirm:"
PRESS_TO_TRY = "Press it to try it:"
SHORTCUTS = "Shortcuts"
SHORTCUT_TITLES = {keys.PASTE_LAST.name: "Paste last dictation", keys.COPY_LAST.name: "Copy last dictation"}
DICTATE = "Dictate"
HOLD = "hold"
IN_USE = "In use by another app"
HELD = "held"
HELD_SYMBOL = "checkmark.circle.fill"
NOT_CONFIRMED_SYMBOL = "exclamationmark.triangle"
FN_LINE = "macOS may use Fn for the emoji picker. Check Keyboard settings."
AFTER_RELAUNCH = "(after Relaunch)"
RELOADED_LINE = "Reloaded: the file changed outside Secretarybird."
NOT_SAVED_LINE = "The change could not be saved."
SOUNDS_LINE = "Short cues when it starts hearing you and when it stops."
PREVIEWS_LINE = "Off: the menu shows the time, the app and the word count only."
PILL_LINE = "Off: no pill while you dictate. Cards for a copied, empty or failed dictation still show."
TAIL_LINE = "Audio kept after you let go, so the last word is not cut. Shorter is faster."
TYPING_LINE = "Home estimates the time saved against typing at this speed."
APPROVAL_LINE = "Allowed in Login Items is off."
LOGIN_FAILED_LINE = "Open at login could not be changed."
LOGIN_FIRST_LINE = "If Secretarybird is in Login Items already, remove it there first."
NOT_CONNECTED = "(not connected)"
DEFAULT_DEVICE = "default"  # Value logged for the system default microphone.

PAUSE_MEDIA_TITLE = "Pause media while dictating"
PAUSE_MEDIA_CHOICES = [("Off", "off"), ("Pause", "pause")]
PAUSE_MEDIA_LINE = (
    "Presses Play/Pause when something is playing, and again once the text is pasted. "
    "macOS sends the key to the app it counts as Now Playing."
)
PAUSE_WHEN_TITLE = "Pause media on"
PAUSE_WHEN_CHOICES = [("Only through the Mac's speakers", "speakers"), ("On any output", "always")]

STRAY_KEYS_TITLE = "When another key is pressed while dictating"
STRAY_KEYS_LINE = "After the first 0.3 s of a hold. Esc always cancels."
STRAY_KEYS_CHOICES = [
    ("Keep recording and paste", "paste"),
    ("Keep recording and copy", "copy"),
    ("Cancel and save to History", "cancel"),
]

SHOW_IN_FINDER = "Show in Finder"
SHOW_SETTINGS_FILE = "Show Settings File"
KEY_MADE = "Encryption key made"
SHOW_PREVIEWS = "Show text in Paste Recent"
# Smaller precisions have not been shown to be faster, so their labels claim only less memory.
# Each precision's name and the memory it uses once the model is loaded, in GiB (Activity Monitor's "GB").
PRECISION_CHOICES: dict[Precision, tuple[str, float]] = {
    "float32": ("Full", 2.5),
    "bfloat16": ("Less memory", 1.8),
    "int8": ("Small", 1.0),
    "int4": ("Smallest", 0.8),
}
PRECISION_LINE = "Memory figures are approximate. The smallest can miss rare words."
OPEN_LOG = "Open Log"
SHOW_LOG = "Show Log in Finder"
REPORT_LINE = (
    "To report a problem, send the log file (Show Log in Finder). It names the apps you dictated into and the times, "
    "never your dictated words."
)
OPEN_LOGIN_ITEMS = "Open Login Items"
RELAUNCH = "Relaunch"
ADVANCED = "Advanced"


@dataclass(frozen=True)
class Stepper:
    """Describe a number in settings.toml that has a stepper and a field.

    The range allowed in the file comes from the settings model.
    """

    name: str
    title: str
    maximum: float  # The stepper's maximum. A larger value in the file is kept.
    step: float
    decimals: int
    unit: str = "s"

    @property
    def minimum(self) -> float:
        return settings.bounds(self.name)[0]

    @property
    def file_max(self) -> float:
        return settings.bounds(self.name)[1]


TAIL = Stepper("release_tail_s", "Keep listening after you let go", 1.0, 0.05, 2)
LONGEST = Stepper("max_recording_s", "Longest recording", 3600.0, 1.0, 0)
MIC_WARNING = Stepper("mic_start_warning_s", "Warn if the microphone takes longer to start than", 10.0, 0.05, 2)
TYPING = Stepper("typing_wpm", "Typing speed", 150.0, 5.0, 0, "wpm")
STEPPERS = (TAIL, LONGEST, MIC_WARNING, TYPING)
STEPPER_LINES = {TAIL: TAIL_LINE, TYPING: TYPING_LINE}
# Round so a 0.05 step writes 0.15, not a long float.
DECIMALS = {stepper.name: stepper.decimals for stepper in STEPPERS}

SETTINGS_EDITED = (
    "dictation_key",
    "pill",
    "release_tail_s",
    "precision",
    "max_recording_s",
    "mic_start_warning_s",
    "pause_media",
    "pause_media_when",
    "stray_keys",
    "sounds",
    "menu_previews",
    "microphone",
    "typing_wpm",
)  # restore_delay_s has no control, because it is edited by hand.
LOGIN = "open_at_login"  # This setting is not stored in a file.

# The running loop reads these settings only when it starts.
AFTER_START = {
    "dictation_key": "the dictation key",
    "release_tail_s": "the release tail",
    "precision": "the precision",
    "max_recording_s": "the longest recording",
    "mic_start_warning_s": "the slow-microphone warning",
    "pill": "the pill",
    "restore_delay_s": "the clipboard restore delay",
}

# Written like the settings above, but read at each key-down.
KEY_DOWN_SETTINGS = ("pause_media", "pause_media_when", "stray_keys")


def precision_title(precision: Precision) -> str:
    name, gb = PRECISION_CHOICES[precision]
    return f"{name} · {gb:.1f} GB" + (", may miss rare words" if precision == "int4" else "")


def joined(names: Sequence[str]) -> str:
    """Join names as "a", "a and b" or "a, b and c"."""
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def pending_line(names: Sequence[str]) -> str:
    """Return one line about the settings that wait for a relaunch, or "" when none do."""
    if not names:
        return ""
    text = joined([AFTER_START[name] for name in names])
    verb = "applies" if len(names) == 1 else "apply"
    reload = " (it reloads the model)" if "precision" in names else ""
    return f"{text[0].upper()}{text[1:]} {verb} after a relaunch{reload}."


def shown_path(path: Path) -> str:
    home = Path.home()
    return f"~/{path.relative_to(home)}" if path.is_relative_to(home) else str(path)


class Login(Protocol):
    """Describe the calls of `login_item.LoginItem`. Each may block, so they run on the worker."""

    def status(self) -> Status: ...
    def turn_on(self) -> Result: ...
    def turn_off(self) -> Result: ...


class KeySource(Protocol):
    """Deliver flags-changed events (key code, modifier flags) while the page shows."""

    def start(self, handler: Callable[[int, int], None]) -> None: ...
    def stop(self) -> None: ...


# A Worker runs a job off the main thread and hands `done` its result or exception on the main thread.
type Worker = Callable[[Callable[[], object], Callable[[object], None]], None]
WORKER_THREAD = "settings-read"


@dataclass(frozen=True)
class Devices:
    inputs: tuple[Device, ...] = ()
    default_uid: str | None = None


def read_devices() -> Devices:
    """Read the input devices and the default's UID. This is slow, so it runs on a worker."""
    return Devices(tuple(audio_devices.input_devices()), audio_devices.default_input_uid())


@dataclass(frozen=True)
class Parts:
    """Hold everything the page reaches outside itself."""

    settings: settings.SettingsFile
    login: Login
    worker: Worker
    player: Player
    keys: KeySource
    devices: Callable[[], Devices] = read_devices
    reveal: Callable[[Path], bool] = lambda _path: False  # Shows a path in Finder.
    open_url: Callable[[str], bool] = lambda _url: False
    # While this is set and the app is in front, the loop ignores the key.
    page_shown: settings.Live[bool] | None = None
    data_folder: Path = store.DATA_FOLDER
    security: Security | None = None
    unavailable: Callable[[], frozenset[str]] = frozenset  # Returns the keys.CHORDS names that another app holds.
    microphone_name: Callable[[], str] = str  # Returns the chosen input's name, kept in state.json.
    name_microphone: Callable[[str], None] = lambda _name: None
    ask_system_audio: Callable[[], object] = lambda: None  # Asks for System Audio Recording, which pausing media needs.
    pause_media_changed: Callable[[], object] = lambda: None  # Runs after each saved change, before the ask.


@dataclass(frozen=True)
class Security:
    """Describe what the Security box shows and does. The key itself is never here."""

    confirmed: Callable[[], bool]
    since: Callable[[], datetime | None]  # The Keychain item's modification date (mdat).
    show_key: Callable[[], None]


SAVED_AND_CONFIRMED = "Saved and confirmed"
NOT_CONFIRMED = "Not confirmed"
SINCE_FORMAT = "%-d %b %Y"  # "27 Nov 2026"
SECURITY_LINE = (
    "History is encrypted on this Mac. Without the encryption key or the recovery key, saved dictations cannot be "
    "recovered."
)


def since_line(when: datetime | None) -> str:
    return when.astimezone().strftime(SINCE_FORMAT) if when is not None else "not known"


@dataclass(frozen=True)
class Files:
    """Hold the file as last read. `settings` is None when the file cannot be used."""

    settings: settings.Settings | None
    settings_problem: str


def read_files(settings_file: Path) -> Files:
    """Read the file on the writer's worker. A file that cannot be used is never written."""
    try:
        return Files(settings.parse(tomlfile.read(settings_file).text), "")
    except (tomlfile.TomlFileError, settings.SettingsError) as error:
        return Files(None, f"{shown_path(settings_file)} cannot be used, so it is not changed: {error}")


@dataclass
class SettingsModel:
    """Model the page in plain Python, on the main thread only. `changed` asks the view to draw."""

    parts: Parts
    files: Files | None = None
    busy: set[str] = field(default_factory=set)  # A control stays off until its write answers.
    message: str = ""  # Says the file was reloaded, or why the last change was not saved.
    candidate: keys.Modifier | None = None  # A chosen key that a press has not confirmed yet.
    held: bool = False
    devices: Devices | None = None
    login: Switch | None = None
    login_line: str = ""
    advanced_open: bool = False
    changed: Callable[[], None] = lambda: None

    def shown(self) -> None:
        """Read the file, the devices and the login item, start the key test and set the flag."""
        if self.parts.page_shown is not None:
            self.parts.page_shown.set(True)
        self.parts.keys.start(self.key_event)
        self.reload()
        self.parts.worker(self.parts.devices, self._devices_read)
        self.parts.worker(self.parts.login.status, self._login_read)

    def hidden(self) -> None:
        """Stop the key test, clear the flag and drop an unconfirmed key."""
        self.parts.keys.stop()
        if self.parts.page_shown is not None:
            self.parts.page_shown.set(False)
        self.candidate, self.held = None, False

    def reload(self) -> None:
        """Read the file on the writer's worker, after any queued write."""
        path = self.parts.settings.path
        self.parts.settings.submit(lambda: read_files(path), self._files_read)

    def _files_read(self, result: object) -> None:
        if isinstance(result, BaseException):
            self._failed("settings.read", result)
            return
        if not isinstance(result, Files):
            return
        self.files = result
        if result.settings is not None:
            self.parts.settings.live.set(result.settings)
        self.changed()

    def _devices_read(self, result: object) -> None:
        if isinstance(result, BaseException):
            self._failed("settings.devices", result)
            result = Devices()
        if isinstance(result, Devices):
            self.devices = result
            self.changed()

    def _login_read(self, result: object) -> None:
        if isinstance(result, BaseException):
            self._failed("settings.login_status", result)
            self.login, self.login_line = None, LOGIN_FAILED_LINE
        elif isinstance(result, Status):
            self.login = login_item.switch(result)
            self.login_line = APPROVAL_LINE if self.login.needs_approval else ""
        self.changed()

    @property
    def file_settings(self) -> settings.Settings | None:
        return None if self.files is None else self.files.settings

    @property
    def current(self) -> settings.Settings:
        """Return the file's values, or the running loop's until the file is usable."""
        return self.file_settings or self.parts.settings.launched

    def problem(self) -> str:
        """Return why the file's controls are off, or ""."""
        return "" if self.files is None else self.files.settings_problem

    def enabled(self, name: str) -> bool:
        """Return whether a control can be used, meaning its file is usable and no write of it is waiting."""
        if name in self.busy or self.files is None:
            return False
        if name == "pause_media_when" and self.current.pause_media == "off":
            return False
        if name in SETTINGS_EDITED:
            return self.files.settings is not None
        if name == LOGIN:
            return self.login is not None
        return True

    def pending(self) -> list[str]:
        """Return the settings whose file value differs from the running loop's."""
        values = self.file_settings
        if values is None:
            return []
        return [name for name in AFTER_START if getattr(values, name) != getattr(self.parts.settings.launched, name)]

    def after_relaunch(self, name: str) -> bool:
        return name in self.pending()

    def key_shown(self) -> keys.Modifier:
        """Return the chosen key that is waiting for its press, or else the file's key."""
        values = self.file_settings
        return self.candidate or (
            values.dictation_key if values is not None else self.parts.settings.launched.dictation_key
        )

    def key_prompt(self) -> str:
        return PRESS_TO_CONFIRM if self.candidate is not None else PRESS_TO_TRY

    def fn_line(self) -> str:
        return FN_LINE if self.key_shown() == "fn" else ""

    def microphone_choices(self) -> list[tuple[str, str]]:
        """Return the popup's (title, UID) pairs. A chosen input that is not connected keeps its stored name."""
        devices = self.devices or Devices()
        default = audio_devices.find(devices.inputs, devices.default_uid or "")
        system = audio_devices.SYSTEM_DEFAULT
        first = f"{system} ({default.name})" if default is not None else system
        choices = [(first, ""), *((d.name, d.uid) for d in devices.inputs)]
        chosen = self.current.microphone
        if chosen and self.devices is not None and audio_devices.find(devices.inputs, chosen) is None:
            choices.append((f"{self.parts.microphone_name() or chosen} {NOT_CONNECTED}", chosen))
        return choices

    def choose_key(self, name: str) -> None:
        """Take a key chosen in the popup. Nothing is written until the key test sees it held."""
        key = keys.modifier(name)
        if key is None:
            raise ValueError(f"no key named {name}")
        values = self.file_settings
        self.candidate = None if values is not None and key == values.dictation_key else key
        self.held = False
        self.changed()

    def key_event(self, keycode: int, flags: int) -> None:
        """Light the keycap, and confirm a chosen key when it is pressed."""
        key = DICTATION_KEYS[self.key_shown()]
        # An event for another key leaves this key held while its side-blind flag is set.
        held = bool(flags & key.mask) if keycode == key.keycode else self.held and bool(flags & key.poll_mask)
        if held == self.held:
            return
        self.held = held
        if held and self.candidate is not None and self.enabled("dictation_key"):
            self._write_settings("dictation_key", self.candidate)
        self.changed()

    def set_setting(self, name: str, value: object) -> None:
        """Write a settings.toml value from an Advanced control."""
        stepper = next((s for s in STEPPERS if s.name == name), None)
        written = (*AFTER_START, *KEY_DOWN_SETTINGS)  # Through the settings file, not as an app toggle.
        if name not in SETTINGS_EDITED or name == "dictation_key" or (name not in written and stepper is None):
            raise ValueError(f"the page does not edit {name}")
        if not self.enabled(name):
            return
        if stepper is not None and isinstance(value, int | float):
            value = round(min(max(float(value), stepper.minimum), stepper.file_max), stepper.decimals)
        if name not in written:
            self._write_app(name, {name: value}, value)
            return
        if name == "precision" and value not in PRECISIONS:
            raise ValueError(f"no precision named {value}")
        if (
            (name == "pause_media" and value not in PAUSE_MEDIA)
            or (name == "pause_media_when" and value not in PAUSE_WHEN)
            or (name == "stray_keys" and value not in STRAY_KEYS)
        ):
            raise ValueError(f"no {name} named {value}")
        values = self.file_settings
        if values is not None and getattr(values, name) == value:
            return
        self._write_settings(name, value)

    def set_sounds(self, *, on: bool) -> None:
        self._write_app("sounds", {"sounds": on}, on)

    def set_previews(self, *, on: bool) -> None:
        self._write_app("menu_previews", {"menu_previews": on}, on)

    def choose_microphone(self, uid: str) -> None:
        """Choose a microphone by its UID, or "" for the system default."""
        if uid == self.current.microphone:
            return
        devices = self.devices or Devices()
        device = audio_devices.find(devices.inputs, uid)
        if uid and device is None:
            return
        name = device.name if device is not None else ""
        kind = device.kind.value if device is not None else DEFAULT_DEVICE
        self._write_app("microphone", {"microphone": uid}, kind)
        self.parts.name_microphone(name)

    def set_login(self, *, on: bool) -> None:
        """Turn Open at login on or off, on the worker."""
        if not self.enabled(LOGIN):
            return
        self.busy.add(LOGIN)
        self.changed()
        login = self.parts.login
        call = login.turn_on if on else login.turn_off
        self.parts.worker(call, lambda result: self._login_set(result, on=on))

    def _login_set(self, result: object, *, on: bool) -> None:
        self.busy.discard(LOGIN)
        if isinstance(result, BaseException):
            self._failed("settings.login_item", result)
            self.login_line = LOGIN_FAILED_LINE
        elif isinstance(result, Result):
            self.login = login_item.switch(result.status)
            if result.failed:
                log.warning("ui.login_item_failed", action="register" if on else "unregister", code=result.error_code)
                self.login_line = f"{LOGIN_FAILED_LINE} {LOGIN_FIRST_LINE}" if on else LOGIN_FAILED_LINE
            else:
                self.login_line = APPROVAL_LINE if self.login.needs_approval else ""
                log.info("ui.settings_changed", setting=LOGIN, value=self.login.on)
        self.changed()

    def show_login_line_button(self) -> bool:
        return bool(self.login_line)

    def open_login_items(self) -> None:
        login_item.open_login_items(self.parts.open_url)

    def reveal_settings(self) -> None:
        self.parts.reveal(self.parts.settings.path)

    def reveal_data_folder(self) -> None:
        self.parts.reveal(self.parts.data_folder)

    def toggle_advanced(self) -> None:
        self.advanced_open = not self.advanced_open
        self.changed()

    def _write_settings(self, name: str, value: object) -> None:
        self._write(name, {name: value}, value)

    def _write_app(self, name: str, changes: dict[str, object], logged: object) -> None:
        """Write an app-only setting at once, unless its control is off or nothing changed."""
        if self.enabled(name) and any(getattr(self.current, key) != value for key, value in changes.items()):
            self._write(name, changes, logged)

    def _write(self, name: str, changes: dict[str, object], logged: object) -> None:
        self.busy.add(name)
        self.message = ""
        before = getattr(self.current, name, None)
        written = lambda result: self._written(name, logged, result, before)
        self.parts.settings.save(changes, written, DECIMALS)
        self.changed()

    def _written(self, name: str, logged: object, result: object, before: object) -> None:
        self.busy.discard(name)
        if isinstance(result, tomlfile.Outcome):
            self.message = RELOADED_LINE if result is tomlfile.Outcome.RELOADED else ""
            if name == "dictation_key":
                self.candidate = None
            log.info("ui.settings_changed", setting=name, value=_loggable(logged))
            if name == "sounds" and logged is True:
                self._play_start()
            if name == "pause_media":
                self.parts.pause_media_changed()
            if name == "pause_media" and before == "off" and logged != "off":
                self._ask_system_audio()
        else:
            if name == "dictation_key":
                self.candidate = None
            self.message = str(result) if isinstance(result, tomlfile.TomlFileError) else NOT_SAVED_LINE
            if isinstance(result, BaseException):
                self._failed(f"settings.write.{name}", result)
        self.reload()
        self.changed()

    def _ask_system_audio(self) -> None:
        """Ask for System Audio Recording as pausing media turns on, because a tap never makes macOS prompt for it."""
        try:
            self.parts.ask_system_audio()
        except Exception as error:
            self._failed("settings.system_audio", error)

    def _play_start(self) -> None:
        """Play the start cue as Sounds turns on."""
        try:
            self.parts.player.play(Cue.START)
        except Exception as error:
            self._failed("settings.sounds_cue", error)

    def _failed(self, where: str, error: BaseException) -> None:
        logs.report_error(where, error)


def _loggable(value: object) -> bool | int | float | str:
    """Return a value that `ui.settings_changed` may carry, which is never a path or a device name."""
    if isinstance(value, bool | int | float):
        return value
    text = str(value)
    allowed = {*DICTATION_KEYS, *PRECISIONS, DEFAULT_DEVICE, *(kind.value for kind in audio_devices.DeviceKind)}
    return text if text in allowed else type(value).__name__


class LocalFlags:
    """Watch flags-changed events to this app's own windows through a local NSEvent monitor, which needs no grant."""

    def __init__(self) -> None:
        self._monitor: Any = None

    def start(self, handler: Callable[[int, int], None]) -> None:
        self.stop()

        def seen(event: Any) -> Any:
            handler(int(event.keyCode()), int(event.modifierFlags()))
            return event

        self._monitor = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
            AppKit.NSEventMaskFlagsChanged, seen
        )

    def stop(self) -> None:
        if self._monitor is not None:
            AppKit.NSEvent.removeMonitor_(self._monitor)
            self._monitor = None


CONTROL_MIN_PT = 180.0  # Keeps a long device name from pushing the label out.
FIELD_PT = 64.0
PATH_STYLE = Style.CALLOUT


class SBSettingsTarget(AppKit.NSObject):
    """Act as the target of every control."""

    page: SettingsPage

    def keyChosen_(self, sender: Any) -> None:
        self.page.act(
            "settings.key", lambda: self.page.model.choose_key(str(sender.selectedItem().representedObject()))
        )

    def microphoneChosen_(self, sender: Any) -> None:
        uid = str(sender.selectedItem().representedObject() or "")
        self.page.act("settings.microphone", lambda: self.page.model.choose_microphone(uid))

    def switched_(self, sender: Any) -> None:
        self.page.act("settings.switch", lambda: self.page.switched(str(sender.identifier()), sender.state() == 1))

    def stepped_(self, sender: Any) -> None:
        self.page.act(
            "settings.stepper", lambda: self.page.stepped(str(sender.identifier()), float(sender.doubleValue()))
        )

    def precisionChosen_(self, sender: Any) -> None:
        value = str(sender.selectedItem().representedObject())
        self.page.act("settings.precision", lambda: self.page.model.set_setting("precision", value))

    def pauseMediaChosen_(self, sender: Any) -> None:
        value = str(sender.selectedItem().representedObject())
        self.page.act("settings.pause_media", lambda: self.page.model.set_setting("pause_media", value))

    def pauseWhenChosen_(self, sender: Any) -> None:
        value = str(sender.selectedItem().representedObject())
        self.page.act("settings.pause_media_when", lambda: self.page.model.set_setting("pause_media_when", value))

    def strayKeysChosen_(self, sender: Any) -> None:
        value = str(sender.selectedItem().representedObject())
        self.page.act("settings.stray_keys", lambda: self.page.model.set_setting("stray_keys", value))

    def advanced_(self, _sender: object) -> None:
        self.page.act("settings.advanced", self.page.toggle_advanced)

    def revealSettings_(self, _sender: object) -> None:
        self.page.act("settings.reveal", self.page.model.reveal_settings)

    def revealData_(self, _sender: object) -> None:
        self.page.act("settings.reveal_data", self.page.model.reveal_data_folder)

    def showRecoveryKey_(self, _sender: object) -> None:
        if (security := self.page.model.parts.security) is not None:
            self.page.act("settings.show_key", security.show_key)

    def openLoginItems_(self, _sender: object) -> None:
        self.page.act("settings.login_items", self.page.model.open_login_items)

    def openLog_(self, _sender: object) -> None:
        self.page.act("settings.open_log", self.page.shell.open_log)

    def showLog_(self, _sender: object) -> None:
        self.page.act("settings.show_log", self.page.shell.show_log)

    def relaunch_(self, _sender: object) -> None:
        self.page.act("settings.relaunch", self.page.shell.relaunch)


def _row(title: str, *controls: Any, description: str = "", lines: Sequence[Any] = ()) -> Any:
    """Build a `design.row` with any live lines under it."""
    line = design.row(title, description, *controls)
    if not lines:
        return line
    row = design.vertical([line, *lines], spacing=SPACE_XS)
    line.widthAnchor().constraintEqualToAnchor_(row.widthAnchor()).setActive_(True)
    return row


def _line(text: str = "") -> Any:
    return design.label(text, Style.CALLOUT, secondary=True, wrapping=True)


def _switch(name: str, title: str, target: Any) -> Any:
    switch = AppKit.NSSwitch.alloc().init()
    switch.setIdentifier_(name)
    switch.setTarget_(target)
    switch.setAction_("switched:")
    switch.setAccessibilityLabel_(title)
    return switch


def _popup(target: Any, action: str, title: str) -> Any:
    popup = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(((0, 0), (CONTROL_MIN_PT, 0)), False)
    popup.setTarget_(target)
    popup.setAction_(action)
    popup.setAccessibilityLabel_(title)
    popup.setTranslatesAutoresizingMaskIntoConstraints_(False)
    popup.widthAnchor().constraintGreaterThanOrEqualToConstant_(CONTROL_MIN_PT).setActive_(True)
    return popup


def _fill(popup: Any, choices: Sequence[tuple[str, str]], chosen: str) -> None:
    """Fill the popup, rebuilding its items only when the choices changed, because a redraw runs on every key press."""
    held = [(str(item.title()), str(item.representedObject())) for item in popup.itemArray()]
    if held != [(title, value) for title, value in choices]:
        popup.removeAllItems()
        for title, value in choices:
            popup.addItemWithTitle_(title)
            popup.lastItem().setRepresentedObject_(value)
    index = next((n for n, (_, value) in enumerate(choices) if value == chosen), 0)
    if popup.indexOfSelectedItem() != index:
        popup.selectItemAtIndex_(index)


@dataclass
class _Number:
    stepper: Stepper
    control: Any
    field: Any


class SettingsPage(Page):
    """Thin view that builds the controls once and draws the model into them."""

    def __init__(self, model: SettingsModel, shell: Shell) -> None:
        self.model, self.shell = model, shell
        self.model.changed = self.draw
        self.target: Any = SBSettingsTarget.alloc().init()
        self.target.page = self
        self.controls: dict[str, Any] = {}
        self.lines: dict[str, Any] = {}
        self.numbers: dict[str, _Number] = {}
        self.advanced: Any = None
        self.keycap: design.Keycap | None = None
        self.shortcut_lines: dict[str, Any] = {}
        self.pending_row: Any = None
        self._view: Any = None
        self._drawing = False

    def act(self, where: str, work: Callable[[], object]) -> None:
        self.shell.guard(where, work)

    @override
    def view(self) -> Any:
        if self._view is None:
            self._view = self._build()
            self.draw()
        return self._view

    @override
    def shown(self, *, focus: bool) -> None:
        self.model.shown()

    @override
    def hidden(self) -> None:
        self.model.hidden()
        self.draw()

    def switched(self, name: str, on: bool) -> None:
        if name == "sounds":
            self.model.set_sounds(on=on)
        elif name == "menu_previews":
            self.model.set_previews(on=on)
        elif name == LOGIN:
            self.model.set_login(on=on)
        elif name == "pill":
            self.model.set_setting("pill", on)
        self.draw()  # Redraw so a refused change puts the switch back.

    def stepped(self, name: str, value: float) -> None:
        self.model.set_setting(name, value)
        self.draw()

    def toggle_advanced(self) -> None:
        self.model.toggle_advanced()

    def _build(self) -> Any:
        problem = design.label("", Style.BODY, wrapping=True)
        problem.setTextColor_(design.color(design.SIGNAL))
        problem.setSelectable_(True)
        message = _line()
        self.lines |= {"problem": problem, "message": message}
        dictation = design.group(self._dictation_rows(), label="Dictation")
        app = design.group(self._app_rows(), label="App")
        security = self._security() if self.model.parts.security is not None else []
        shortcuts = self._shortcuts()
        fold = self._fold()
        self.advanced = design.group(self._advanced_rows(), label=ADVANCED)
        self.advanced.setHidden_(True)
        pending_row = self._pending_row()
        footer = self._footer()
        views = [
            problem,
            design.section("Dictation"),
            dictation,
            design.section("App"),
            app,
            *shortcuts,
            *security,
            fold,
            self.advanced,
            message,
            pending_row,
            footer,
        ]
        stack = design.vertical(views, spacing=SPACE_S)
        for after in (dictation, app, shortcuts[1], *security[1:2], self.advanced):
            stack.setCustomSpacing_afterView_(SPACE_XL, after)
        for view in (problem, dictation, app, shortcuts[1], *security[1:], self.advanced, message, footer):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            view.widthAnchor().constraintEqualToAnchor_(stack.widthAnchor()).setActive_(True)
        return design.scrolling(design.column(stack))

    def _draw_security(self) -> None:
        if (security := self.model.parts.security) is None:
            return
        confirmed = security.confirmed()
        self.lines["key_state"].setStringValue_(SAVED_AND_CONFIRMED if confirmed else NOT_CONFIRMED)
        self.lines["key_state"].setTextColor_(design.status_color(ok=confirmed, signal=not confirmed))
        self.lines["key_warning"].setHidden_(confirmed)
        self.lines["key_since"].setStringValue_(since_line(security.since()))

    def _security(self) -> list[Any]:
        """Build the Security box, which shows the recovery key's state and the key's age."""
        t = self.target
        state = design.label("", Style.BODY)
        since = design.label("", Style.BODY, secondary=True)
        show = design.button("Show Recovery Key…", t, "showRecoveryKey:")
        warning = AppKit.NSImageView.imageViewWithImage_(design.symbol(NOT_CONFIRMED_SYMBOL, NOT_CONFIRMED))
        warning.setContentTintColor_(design.color(design.SIGNAL))
        design.silent(warning)
        recovery_row = _row("Recovery key", warning, state, show, description=SECURITY_LINE)
        since_row = _row(KEY_MADE, since)
        self.lines |= {"key_state": state, "key_since": since, "key_warning": warning}
        self.controls |= {"show_key": show}
        box = design.group([recovery_row, since_row], label="Security")
        return [design.section("Security"), box]

    def _shortcuts(self) -> list[Any]:
        """Show the dictation key and the global shortcuts in keycaps, read only."""
        key = keys.name_of(self.model.parts.settings.launched.dictation_key)
        dictate = design.keycap(key.symbol, key.spoken)
        hold = design.label(HOLD, Style.CALLOUT, secondary=True)
        rows = [_row(DICTATE, hold, dictate.view)]
        for chord in keys.CHORDS:
            cap = design.keycap(chord.text, chord.spoken)
            in_use = design.label(IN_USE, Style.CALLOUT)
            in_use.setTextColor_(design.color(design.SIGNAL))
            self.shortcut_lines[chord.name] = in_use
            rows.append(_row(SHORTCUT_TITLES[chord.name], in_use, cap.view))
        return [design.section(SHORTCUTS), design.group(rows, label=SHORTCUTS)]

    def _dictation_rows(self) -> list[Any]:
        t = self.target
        key = _popup(t, "keyChosen:", "Dictation key")
        _fill(key, [(keys.NAMES[name].popup, name) for name in DICTATION_KEYS], "")
        self.keycap = design.keycap("", "")
        held = design.label("", Style.SUBHEADLINE, secondary=True)
        tick = AppKit.NSImageView.imageViewWithImage_(design.symbol(HELD_SYMBOL, HELD))
        tick.setContentTintColor_(design.success_color())
        design.silent(tick)
        prompt = _line()
        test = design.horizontal([prompt, self.keycap.view, tick, held, design.spacer()], spacing=SPACE_S)
        test.setDetachesHiddenViews_(True)
        key_pending, fn = _line(), _line()
        key_row = _row("Dictation key", key_pending, key, lines=[test, fn])
        microphone = _popup(t, "microphoneChosen:", "Microphone")
        microphone_row = _row("Microphone", microphone)
        pause = _popup(t, "pauseMediaChosen:", PAUSE_MEDIA_TITLE)
        _fill(pause, PAUSE_MEDIA_CHOICES, "off")
        pause_pending = _line()
        pause_row = _row(PAUSE_MEDIA_TITLE, pause_pending, pause, description=PAUSE_MEDIA_LINE)
        when = _popup(t, "pauseWhenChosen:", PAUSE_WHEN_TITLE)
        _fill(when, PAUSE_WHEN_CHOICES, "speakers")
        when_pending = _line()
        when_row = _row(PAUSE_WHEN_TITLE, when_pending, when)
        stray = _popup(t, "strayKeysChosen:", STRAY_KEYS_TITLE)
        _fill(stray, STRAY_KEYS_CHOICES, "paste")
        stray_row = _row(STRAY_KEYS_TITLE, stray, description=STRAY_KEYS_LINE)
        sounds = _switch("sounds", "Sounds", t)
        sounds_row = _row("Sounds", sounds, description=SOUNDS_LINE)
        self.controls |= {
            "dictation_key": key,
            "microphone": microphone,
            "pause_media": pause,
            "pause_media_when": when,
            "stray_keys": stray,
            "sounds": sounds,
        }
        self.lines |= {
            "prompt": prompt,
            "held": held,
            "tick": tick,
            "dictation_key_pending": key_pending,
            "fn": fn,
            "pause_media_pending": pause_pending,
            "pause_media_when_pending": when_pending,
        }
        return [key_row, microphone_row, stray_row, pause_row, when_row, sounds_row]

    def _app_rows(self) -> list[Any]:
        t = self.target
        login = _switch(LOGIN, "Open at login", t)
        login_line = _line()
        login_items = design.button(OPEN_LOGIN_ITEMS, t, "openLoginItems:")
        login_row = _row("Open at login", login, lines=[design.horizontal([login_line, login_items, design.spacer()])])
        previews = _switch("menu_previews", SHOW_PREVIEWS, t)
        previews_row = _row(SHOW_PREVIEWS, previews, description=PREVIEWS_LINE)
        self.controls |= {LOGIN: login, "login_items": login_items, "menu_previews": previews}
        self.lines["login"] = login_line
        return [login_row, previews_row]

    def _fold(self) -> Any:
        disclosure = AppKit.NSButton.alloc().init()
        disclosure.setBezelStyle_(AppKit.NSBezelStyleDisclosure)
        disclosure.setButtonType_(AppKit.NSButtonTypePushOnPushOff)
        disclosure.setTitle_("")
        disclosure.setTarget_(self.target)
        disclosure.setAction_("advanced:")
        disclosure.setAccessibilityLabel_(ADVANCED)
        self.controls["advanced"] = disclosure
        return design.horizontal([disclosure, design.label(ADVANCED, Style.HEADLINE)], spacing=SPACE_XS)

    def _pending_row(self) -> Any:
        pending = _line()
        relaunch = design.button(RELAUNCH, self.target, "relaunch:")
        relaunch.setKeyEquivalent_("\r")
        self.pending_row = design.horizontal([pending, relaunch], spacing=SPACE_M)
        self.lines["pending"] = pending
        self.controls["relaunch"] = relaunch
        return self.pending_row

    def _footer(self) -> Any:
        t = self.target
        path = design.label(shown_path(self.model.parts.settings.path), PATH_STYLE, secondary=True)
        path.setSelectable_(True)
        reveal, log = design.button(SHOW_SETTINGS_FILE, t, "revealSettings:"), design.button(OPEN_LOG, t, "openLog:")
        show_log = design.button(SHOW_LOG, t, "showLog:")
        self.controls |= {"reveal_settings": reveal, "open_log": log, "show_log": show_log}
        self.lines["report"] = report = _line(REPORT_LINE)
        rows = [  # Use two rows so the path and the buttons fit the narrowest window.
            design.horizontal([path, design.spacer(), reveal], spacing=SPACE_S),
            design.horizontal([design.spacer(), log, show_log], spacing=SPACE_S),
            report,
        ]
        path.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        path.setContentCompressionResistancePriority_forOrientation_(
            AppKit.NSLayoutPriorityDefaultLow, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        footer = design.vertical(rows, spacing=SPACE_S)
        for row in rows:
            row.setTranslatesAutoresizingMaskIntoConstraints_(False)
            row.widthAnchor().constraintEqualToAnchor_(footer.widthAnchor()).setActive_(True)
        return footer

    def _advanced_rows(self) -> list[Any]:
        t = self.target
        pill = _switch("pill", "Show the pill", t)
        pill_pending = _line()
        pill_row = _row("Show the pill", pill_pending, pill, description=PILL_LINE)
        self.controls["pill"] = pill
        self.lines["pill_pending"] = pill_pending
        rows = [pill_row]
        for stepper in STEPPERS:
            control = AppKit.NSStepper.alloc().init()
            control.setIdentifier_(stepper.name)
            control.setMinValue_(stepper.minimum)
            control.setMaxValue_(stepper.maximum)
            control.setIncrement_(stepper.step)
            control.setValueWraps_(False)
            control.setAutorepeat_(False)  # Write once per click.
            control.setTarget_(t)
            control.setAction_("stepped:")
            control.setAccessibilityLabel_(stepper.title)
            number = AppKit.NSTextField.labelWithString_("")
            number.setAlignment_(AppKit.NSTextAlignmentRight)
            number.setTranslatesAutoresizingMaskIntoConstraints_(False)
            number.widthAnchor().constraintGreaterThanOrEqualToConstant_(FIELD_PT).setActive_(True)
            waiting = _line()
            row = _row(stepper.title, waiting, number, control, description=STEPPER_LINES.get(stepper, ""))
            rows.append(row)
            self.numbers[stepper.name] = _Number(stepper, control, number)
            self.lines[f"{stepper.name}_pending"] = waiting
        precision = _popup(t, "precisionChosen:", "Precision")
        _fill(precision, [(precision_title(p), p) for p in PRECISIONS], PRECISIONS[0])
        precision_pending = _line()
        precision_row = _row("Precision", precision_pending, precision, description=PRECISION_LINE)
        self.controls["precision"] = precision
        self.lines["precision_pending"] = precision_pending
        data = design.label("", PATH_STYLE, secondary=True)
        data.setSelectable_(True)
        data.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        data.setContentCompressionResistancePriority_forOrientation_(
            AppKit.NSLayoutPriorityDefaultLow, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        reveal = design.button(SHOW_IN_FINDER, t, "revealData:")
        data_row = _row("Data folder", data, reveal)
        self.lines["data_folder"] = data
        self.controls["reveal_data"] = reveal
        return [*rows[:2], precision_row, *rows[2:], data_row]

    def draw(self) -> None:
        if self._view is None or self._drawing:
            return
        self._drawing = True
        try:
            self._draw()
        finally:
            self._drawing = False

    def _draw(self) -> None:
        model, c, lines = self.model, self.controls, self.lines
        problem = model.problem()
        lines["problem"].setStringValue_(problem)
        lines["problem"].setHidden_(not problem)
        lines["message"].setStringValue_(model.message)
        lines["message"].setHidden_(not model.message)
        values = model.current

        shown_key = model.key_shown()
        c["dictation_key"].selectItemAtIndex_(list(DICTATION_KEYS).index(shown_key))
        c["dictation_key"].setEnabled_(model.enabled("dictation_key"))
        lines["prompt"].setStringValue_(model.key_prompt())
        if self.keycap is not None:
            name = keys.name_of(shown_key)
            self.keycap.set_text(name.symbol, name.spoken, held=model.held)
        lines["held"].setStringValue_(HELD if model.held else "")
        lines["tick"].setHidden_(not model.held)
        lines["fn"].setStringValue_(model.fn_line())
        lines["fn"].setHidden_(not model.fn_line())
        for name in (
            "dictation_key",
            "pill",
            "precision",
            "pause_media",
            "pause_media_when",
            *(s.name for s in STEPPERS),
        ):
            pending = lines[f"{name}_pending"]
            pending.setStringValue_(AFTER_RELAUNCH if model.after_relaunch(name) and model.candidate is None else "")

        for name, choices in (
            ("pause_media", PAUSE_MEDIA_CHOICES),
            ("pause_media_when", PAUSE_WHEN_CHOICES),
            ("stray_keys", STRAY_KEYS_CHOICES),
        ):
            c[name].selectItemAtIndex_([value for _, value in choices].index(getattr(values, name)))
            c[name].setEnabled_(model.enabled(name))
        _fill(c["microphone"], model.microphone_choices(), values.microphone)
        c["microphone"].setEnabled_(model.enabled("microphone") and model.devices is not None)
        for name, on in (("sounds", values.sounds), ("menu_previews", values.menu_previews)):
            c[name].setState_(1 if on else 0)
            c[name].setEnabled_(model.enabled(name))
        login = model.login
        c[LOGIN].setState_(1 if login is not None and login.on else 0)
        c[LOGIN].setEnabled_(model.enabled(LOGIN))
        lines["login"].setStringValue_(model.login_line)
        lines["login"].superview().setHidden_(not model.show_login_line_button())

        c["advanced"].setState_(1 if model.advanced_open else 0)
        if bool(self.advanced.isHidden()) == model.advanced_open:
            display = design.read_display()
            design.animate(
                display, design.PANEL_S, lambda: self.advanced.animator().setHidden_(not model.advanced_open)
            )
        c["pill"].setState_(1 if values.pill else 0)
        c["pill"].setEnabled_(model.enabled("pill"))
        for name, number in self.numbers.items():
            value = float(getattr(values, name))
            number.control.setMaxValue_(max(number.stepper.maximum, value))
            number.control.setDoubleValue_(value)
            number.control.setEnabled_(model.enabled(name))
            number.field.setStringValue_(f"{value:.{number.stepper.decimals}f} {number.stepper.unit}")
        c["precision"].selectItemAtIndex_(list(PRECISIONS).index(values.precision))
        c["precision"].setEnabled_(model.enabled("precision"))
        lines["data_folder"].setStringValue_(shown_path(model.parts.data_folder))
        self._draw_security()
        unavailable = self.model.parts.unavailable()
        for name, in_use in self.shortcut_lines.items():
            in_use.setHidden_(name not in unavailable)

        line = pending_line(model.pending())
        lines["pending"].setStringValue_(line)
        self.pending_row.setHidden_(not line)


def page_factory(parts: Parts) -> PageFactory:
    """Return the shell's factory for this page."""

    return lambda shell: SettingsPage(SettingsModel(parts), shell)
