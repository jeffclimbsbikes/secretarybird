from __future__ import annotations

import ast
import json
import logging
import subprocess
import sys
import threading
import warnings
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, override

import numpy as np
import pytest
import structlog
from structlog.contextvars import bound_contextvars
from structlog.testing import capture_logs

from secretarybird import app, cli, dbkey, dictation, dictionary, logs, loop, paste, standins, startup
from secretarybird.dbkey import Key
from secretarybird.dictation import Entry
from secretarybird.indicator import Guarded, NoticeKind, NullIndicator, State
from secretarybird.interrupts import Interrupts, watchdog
from secretarybird.requests import Request, RequestKind, Via
from secretarybird.settings import Settings
from secretarybird.stamp import Mode
from secretarybird.standins import EDITOR, STAMP, stand_ins
from secretarybird.store import Saver
from tests import support
from tests.support import FakeKeychain

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

SENTINEL = "ZEBRA-QUARTZ-SENTINEL"  # The dictated text.
CHANGED = "Zebra-QUARTZ-SENTINEL"  # The sentinel after the dictionary's "Zebra" term applies.
CLIPBOARD = "OTTER-BASALT-SENTINEL"  # The clipboard's contents before the dictation.
MICROPHONE = "HERON-FLINT-SENTINEL"  # The input device's name.
LEVELS = {"debug", "info", "warning", "error", "exception", "critical"}
TINY_LIMIT_S = 0.05  # A watchdog limit that trips at once in these tests.
SLOW_S = 0.3  # A stand-in call takes this long, which outlasts TINY_LIMIT_S.


def tone(seconds: float) -> np.ndarray:
    t = np.arange(round(seconds * 16_000)) / 16_000
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class Path_:
    """Set up one dictation on stand-ins. `run` dictates once."""

    def __init__(self, folder: Path) -> None:
        self.out, self.clock, self.keys, self.mic, self.clipboard = stand_ins(tone(5.0), lambda _s: SENTINEL)
        self.clipboard.held = CLIPBOARD
        self.mic.name = MICROPHONE
        self.settings, self.folder = Settings(pill=False), folder
        self.exits: list[int] = []
        self.out = replace(self.out, exit_now=self.exits.append, save=support.history_in(folder).save)

    def desktop(self, **changes: object) -> None:
        self.out = replace(self.out, desktop=replace(self.out.desktop, **changes))

    def run(self, hold_s: float = 1.0) -> Entry | None:
        down = self.keys.press(0.0, hold_s)
        self.keys.next(0)
        try:
            return dictation.dictate(down, self.out, self.settings)
        except KeyboardInterrupt:
            return None


def raises(error: Exception) -> Callable[..., Any]:
    def call(*_args: object) -> Any:
        raise error

    return call


def pasted(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    p.run()


def copied(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    p.desktop(own_bundle_id=EDITOR.bundle_id)  # Secretarybird "itself is frontmost", so the text is copied.
    p.run()


def write_fails(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    p.desktop(write=raises(RuntimeError(f"could not write {SENTINEL}")))
    p.run()


def post_fails(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    p.desktop(post=raises(RuntimeError(f"posted {SENTINEL} nowhere")))
    p.run()


def restore_fails(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    p.desktop(restore=raises(RuntimeError(f"could not put back {CLIPBOARD}")))
    p.run()


def late(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    def slow(_samples: np.ndarray) -> str:
        p.clock.sleep(dictation.LATE_TEXT_S + 1)
        return SENTINEL

    p.out = replace(p.out, transcribe=slow)
    p.run()


def ctrl_c(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    interrupts = Interrupts()

    def stopped(_samples: np.ndarray) -> str:
        interrupts.stop()  # A stop during the model call lands just after it, once the text is back.
        return SENTINEL

    p.out = replace(p.out, transcribe=stopped, check_stop=interrupts.check, shield=interrupts.shield)
    p.run()


def model_hangs(p: Path_, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(dictation, "MODEL_LIMIT_S", TINY_LIMIT_S)
    mp.setattr(dictation, "MODEL_LIMIT_PER_AUDIO_S", 0.0)
    exited = threading.Event()
    p.out = replace(p.out, exit_now=lambda code: (p.exits.append(code), exited.set()))

    def stuck(_samples: np.ndarray) -> str:
        exited.wait(5.0)
        return SENTINEL

    p.out = replace(p.out, transcribe=stuck)
    p.run()


def close_hangs(p: Path_, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(dictation, "MIC_CLOSE_LIMIT_S", TINY_LIMIT_S)
    p.mic.close_s = SLOW_S
    p.run()


def raises_in_dictate(p: Path_, mp: pytest.MonkeyPatch) -> None:
    def broken(_clipboard: object, text: str, *_args: object, **_kwargs: object) -> None:
        raise RuntimeError(f"the paste broke on {text}")  # The text is in a local and in the message.

    mp.setattr(paste.Clipboard, "paste", broken)
    p.run()


def indicator_raises(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    entries: list[Entry] = []

    class Telling:
        def show(self, state: State) -> None:
            if state is State.REST and entries:
                raise ValueError(repr(entries[0]))  # The entry's repr has no text in it.

        def level(self, value: float) -> None:
            pass

        def notice(self, title: str, detail: str, kind: NoticeKind = NoticeKind.TROUBLE) -> None:
            pass

        def microphone(self, name: str) -> None:
            pass

    p.out = replace(p.out, indicator=Telling(), track=lambda entry: entries.append(entry) if entry else None)
    p.run()
    # Wrap the pill as the tool does, which turns it off after a line.
    p.out = replace(p.out, indicator=Guarded(Telling()))
    p.run()


def tag_raises(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    class Naming(NullIndicator):
        @override
        def microphone(self, name: str) -> None:
            raise ValueError(name)

    p.out = replace(p.out, indicator=Guarded(Naming()))
    p.run()


def crash_after_the_text(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    def broken(kept: dict[str, Any], _flac: bytes | None) -> BaseException | None:
        raise ValueError(f"cannot keep {kept['text']}")  # Raised, not returned, so it ends the dictation's thread.

    p.out = replace(p.out, save=broken)
    worker = threading.Thread(target=p.run, name="dictation")
    worker.start()
    worker.join()


def nothing(*_args: object) -> None:
    return None


def stand_in_session(**given: Any) -> app.Session:
    """Make a session whose parts do nothing, except those given."""
    parts: dict[str, Any] = {f.name: nothing for f in fields(app.Parts)} | given
    return app.Session(app.Parts(**parts))


def quit_cut_off(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    session = stand_in_session()
    entry = Entry("cut-off", "", text=SENTINEL)
    blocked = p.folder / "a file"
    blocked.parent.mkdir(parents=True, exist_ok=True)
    blocked.write_text("")
    session.current, session.saver = entry, Saver(blocked, support.TEST_KEY)  # `blocked` is a file, so the save fails.
    logs.scrub.texts = (SENTINEL,)  # The dictation was in flight.
    session.wind_down(late=True)
    logs.scrub.texts = ()


def dictionary_changes(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    terms = dictionary.check([dictionary.Term("Zebra", replace_common=True)])
    p.out = replace(p.out, dictionary=lambda: (terms, None))
    # The text is copied, so the terminal shows the pasted text under its line.
    p.desktop(own_bundle_id=EDITOR.bundle_id)
    p.run()

    def broken(kept: dict[str, Any], _flac: bytes | None) -> BaseException | None:
        raise ValueError(f"cannot keep {kept['text']} pasted as {CHANGED}")  # The crash line carries both texts.

    p.out = replace(p.out, save=broken)
    worker = threading.Thread(target=p.run, name="dictation")
    worker.start()
    worker.join()


KEY_SENTINEL = Key(bytes.fromhex("5ec2e7" * 10 + "5ec3"))  # No form of this key may appear in a line.


def key_forms(key: Key) -> list[str]:
    shown = key.recovery()
    return [key.hex(), key.hex().upper(), shown, shown.replace("-", ""), shown.lower(), *key.recovery_lines()]


def key_paths(p: Path_, mp: pytest.MonkeyPatch) -> None:
    """Log the key events: create, restore, promote, Keychain error and copy."""
    folder, other = p.folder / "history", Key(bytes(range(32)))
    mp.setattr(Key, "new", classmethod(lambda _cls: KEY_SENTINEL))
    keychain = FakeKeychain()
    dbkey.start(folder, keychain, app=True)
    keychain.delete(dbkey.KEY_ACCOUNT)
    for typed in ("AAAA", other.recovery(), KEY_SENTINEL.recovery()):
        dbkey.restore(folder, keychain, typed)
    keychain.update(dbkey.KEY_ACCOUNT, other.hex())
    keychain.add(dbkey.PENDING_ACCOUNT, KEY_SENTINEL.hex())
    keychain.fail[("delete", dbkey.PENDING_ACCOUNT)] = -25293
    dbkey.start(folder, keychain, app=True)
    keychain.fail.clear()
    keychain.fail[("read", dbkey.KEY_ACCOUNT)] = -25293
    dbkey.start(folder, keychain, app=True)
    copy = Request(RequestKind.COPY_SECRET, None, 0.0, Via.MENU, secret=KEY_SENTINEL.recovery())
    loop.serve_request(copy, p.out, p.settings, None)


def window_paths(p: Path_, _mp: pytest.MonkeyPatch) -> None:
    """Raise a page error that holds the text, and run History's Copy with and without the loop."""

    def look_up() -> None:
        raise KeyError(SENTINEL)

    def act() -> None:
        try:
            look_up()
        except KeyError as error:
            raise RuntimeError("the page failed") from error

    logs.guarded("history.copy", act)
    loop.serve_request(Request(RequestKind.COPY_TEXT, None, 0.0, Via.MENU, secret=SENTINEL), p.out, p.settings, None)
    stand_in_session(desktop=p.out.desktop).copy_text(SENTINEL)


PATHS = [
    pasted,
    copied,
    write_fails,
    post_fails,
    restore_fails,
    late,
    ctrl_c,
    model_hangs,
    close_hangs,
    raises_in_dictate,
    indicator_raises,
    tag_raises,
    crash_after_the_text,
    dictionary_changes,
    quit_cut_off,
    key_paths,
    window_paths,
]
SHOWN = f"{logs.TEXT_INDENT}{SENTINEL}"  # The only line allowed the text, under a dictation that was not pasted.


def run_every_path(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for n, path in enumerate(PATHS):
        with monkeypatch.context() as mp:
            path(Path_(folder / str(n)), mp)


@pytest.mark.parametrize("mode", list(Mode))
def test_no_line_on_any_path_holds_the_dictated_text_or_the_earlier_clipboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], mode: Mode
) -> None:
    monkeypatch.setattr(logs, "LOG_LEVEL", logging.DEBUG)
    logs.configure(mode)
    run_every_path(tmp_path, monkeypatch)
    out, err = capfd.readouterr()
    assert CLIPBOARD not in out + err
    assert MICROPHONE not in out + err
    assert SENTINEL not in err
    assert not [form for form in key_forms(KEY_SENTINEL) if form in out + err]
    lines = out.splitlines()
    shown = [n for n, line in enumerate(lines) if SENTINEL in line]
    assert all(lines[n] == SHOWN for n in shown)
    assert all(lines[n - 1].startswith(("copied: ", "failed: ")) for n in shown)  # Right under its head line.
    # Terminal mode scrubs messages, and app mode writes none.
    assert (logs.SCRUBBED in out) is (mode is Mode.TERMINAL)
    changed = [line for line in lines if CHANGED in line]
    # The pasted text appears only under its line.
    assert all(line == f"{logs.TEXT_INDENT}{CHANGED}" for line in changed)
    if mode is Mode.TERMINAL:
        assert shown  # Each dictation that was copied, or failed after the text, shows it under its line.
        assert changed
        return
    assert shown == changed == []
    events = {json.loads(line)["event"] for line in lines}  # Every line is JSON.
    assert {"dictation", "crash", "hang", "ui.error", "pill.failed", "history.write_failed"} <= events


def test_no_events_fields_hold_the_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with capture_logs() as seen:
        run_every_path(tmp_path, monkeypatch)
    assert len(seen) > len(PATHS)
    for event in seen:
        fields = json.dumps({k: v for k, v in event.items() if k != "exc_info"}, default=repr)
        assert SENTINEL not in fields, event["event"]
        assert CHANGED not in fields, event["event"]
        assert CLIPBOARD not in fields, event["event"]
        assert MICROPHONE not in fields, event["event"]
        assert not [form for form in key_forms(KEY_SENTINEL) if form in fields], event["event"]


def test_an_entrys_repr_never_holds_its_text() -> None:
    assert SENTINEL not in repr(Entry("id", "time", text=SENTINEL))
    assert dictation.record(Entry("id", "time", text=SENTINEL))["text"] == SENTINEL


DEFAULT_PROGRAM = f"""
import structlog
import secretarybird.dictation  # configures terminal mode as it imports logs.py
def fail():
    text = {SENTINEL!r}
    raise ValueError("boom")
try:
    fail()
except ValueError:
    structlog.get_logger().exception("crash", thread="main")
"""


def test_a_process_that_never_configures_still_writes_no_locals() -> None:
    done = subprocess.run([sys.executable, "-c", DEFAULT_PROGRAM], capture_output=True, text=True, check=True)
    assert "ValueError: boom" in done.stdout
    assert SENTINEL not in done.stdout + done.stderr


@pytest.mark.parametrize("mode", list(Mode))
def test_no_mode_uses_the_console_renderer(mode: Mode) -> None:
    logs.configure(mode)
    chain = structlog.get_config()["processors"]
    assert not any(isinstance(step, structlog.dev.ConsoleRenderer) for step in chain)


class Odd:
    """Stand in for a value that no line expects."""


@pytest.mark.parametrize("event", sorted(logs.LINES))
def test_every_event_renders_with_no_fields_or_wrong_ones_without_raising(event: str) -> None:
    wrong = {"outcome": Odd(), "lines": 3, "limit_s": "soon", "seconds": None, "timings_ms": [1], "key": Odd()}
    for given in ({"event": event}, {"event": event, **wrong}):
        assert isinstance(logs.human(None, "info", dict(given)), str)
        assert json.loads(logs.json_line(None, "info", dict(given)))["event"] == event


def test_a_value_json_cannot_take_is_its_type_never_its_repr() -> None:
    line = json.loads(logs.json_line(None, "info", {"event": "x", "entry": Entry("id", "t", text=SENTINEL)}))
    assert line["entry"] == "Entry"
    odd_key: dict[Any, Any] = {"event": "x", (1, 2): "a key JSON cannot take"}
    line = json.loads(logs.json_line(None, "info", odd_key))
    assert line == {"event": "x", "level": "None", "timestamp": "None", "render_error": "TypeError"}


def test_a_writer_that_raises_loses_the_line_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        encoding = "utf-8"

        def write(self, _text: str) -> int:
            raise ValueError("I/O operation on closed file")

        def flush(self) -> None:
            raise OSError(5, "Input/output error")

    monkeypatch.setattr(sys, "stdout", Broken())
    for mode in Mode:
        logs.configure(mode)
        logs.log.error("hang", what="x", limit_s=1.0)
        logs.WRITER.show_text(SENTINEL)


class Refusing:
    def __getattr__(self, _name: str) -> Callable[..., None]:
        def refuse(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("logging is broken")

        return refuse


def test_a_hang_whose_line_cannot_be_logged_still_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dictation, "log", Refusing())
    monkeypatch.setattr(startup, "log", Refusing())
    monkeypatch.setattr(app, "log", Refusing())
    codes: list[int] = []
    out = replace(stand_ins(tone(1.0), lambda _s: "")[0], exit_now=codes.append)
    with pytest.raises(RuntimeError):
        dictation.hung(out, "the model call", 1.0)()
    monkeypatch.setattr(startup.os, "_exit", codes.append)
    with pytest.raises(RuntimeError):
        startup.load_hung()

    def refuse() -> str | None:
        raise RuntimeError("the relaunch is broken")

    session = stand_in_session(relaunch=refuse, exit_now=codes.append)
    with pytest.raises(RuntimeError):
        session.load_hung()
    assert codes == [dictation.EXIT_HUNG] * 3


def logged_events() -> set[str]:
    """Return every event that a log call in src/ or tools/ names."""
    found: set[str] = set()
    demos = [path.read_text() for path in sorted((support.REPO / "tools").rglob("*.py"))]
    for source in [*support.sources().values(), *demos]:
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            methods = [func] if isinstance(func, ast.Attribute) else []
            if isinstance(func, ast.IfExp):  # (log.info if granted else log.warning)("name", ...)
                methods = [m for m in (func.body, func.orelse) if isinstance(m, ast.Attribute)]
            for method in methods:
                if method.attr not in LEVELS | {"log"} or "log" not in ast.unparse(method.value):
                    continue
                args = node.args[1:] if method.attr == "log" else node.args
                if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
                    found.add(args[0].value)
    return found


def test_every_event_logged_has_its_console_line_and_every_line_is_logged() -> None:
    assert logged_events() == set(logs.LINES)


GOLDEN: list[tuple[str, dict[str, Any], str]] = [
    (
        "dictation",
        {
            "outcome": "pasted",
            "reason": "",
            "duration_ms": 900.0,
            "timings_ms": {
                "pause_media": 260.0,
                "down_to_first_frame": 350.0,
                "release_to_paste": 372.0,
                "resume_media": 255.0,
            },
        },
        "pasted  [rec 900, pause 260, first frame 350, paste 372, resume 255 ms]",
    ),
    ("media.resumed", {"mode": "pause"}, "resumed what was playing (pause)"),
    (
        "media.fade_unavailable",
        {},
        "the output's volume cannot be set, so the media is paused without a fade",
    ),
    (
        "media.failed",
        {"what": "pause", "error_type": "OSError"},
        "the media pause failed (OSError); dictating goes on",
    ),
    (
        "media.slow",
        {"what": "resume", "limit_s": 2.0},
        "the media resume took more than 2 s; dictating did not wait for it",
    ),
    (
        "media.decided",
        {
            "outcome": "paused",
            "bundles": "com.google.Chrome.helper",
            "before_key": "n=2, loudest -13, last -13",
            "after_key": "n=5, loudest -8, last -21",
            "steps_ms": {"check": 90.0, "key": 1.5, "settle": 150.0},
            "capped": True,
        },
        "media: paused; output running: com.google.Chrome.helper; before the key n=2, loudest -13, last -13,"
        " after n=5, loudest -8, last -21 dBFS; check 90, key 1.5, settle 150 ms; waited to the limit",
    ),
    (
        "media.decided",
        {
            "outcome": "nothing_outputting",
            "bundles": "",
            "before_key": "none",
            "after_key": "none",
            "steps_ms": {},
            "capped": False,
        },
        "media: nothing_outputting; output running: none; before the key none, after none dBFS",
    ),
    (
        "media.unavailable",
        {},
        "media cannot be paused: no sound can be heard (System Audio Recording is off)",
    ),
    (
        "media.wrong_target",
        {"bundles": "com.spotify.client"},
        "media key reached another app (com.spotify.client) and was pressed again to undo it",
    ),
    (
        "media.busy",
        {"waited_s": 1.0},
        "the volume was not put back: a volume change was still running after 1 s",
    ),
    (
        "dictation",
        {"outcome": "pasted", "reason": "", "duration_ms": 4210.0, "timings_ms": {"release_to_paste": 372.4}},
        "pasted  [rec 4210, paste 372 ms]",
    ),
    (
        "dictation",
        {"outcome": "copied", "reason": "the frontmost app changed from Terminal to Safari", "timings_ms": {}},
        "copied: press Cmd+V (the frontmost app changed from Terminal to Safari)",
    ),
    (
        "dictation",
        {"outcome": "ignored", "reason": "too short to be a dictation"},
        "ignored: too short to be a dictation",
    ),
    (
        "microphone.slow_start",
        {"down_to_first_frame_ms": 412.3, "warning_ms": 200.0},
        "warning: the microphone took 412 ms to start; the first word may be clipped",
    ),
    (
        "press.dropped",
        {"why": "busy"},
        "ignored a press made while the last dictation was being finished: hold the key again",
    ),
    ("press.dropped", {"why": "paused"}, "ignored a press while paused: resume from the menu bar"),
    ("press.dropped", {"why": "loading"}, "ignored a press while the model loads: try again in a moment"),
    (
        "press.dropped",
        {"why": "recovery"},
        "ignored a press while the recovery key is shown: save it first, or close the window",
    ),
    (
        "microphone.refreshed",
        {"portaudio_refresh_ms": 303.4},
        "the input devices changed: PortAudio restarted in 303 ms",
    ),
    (
        "microphone.refresh_failed",
        {"error_type": "PortAudioError"},
        "the input devices changed, but PortAudio did not restart (PortAudioError); it tries again",
    ),
    ("press.ignored_settings", {}, "ignored a press made in Secretarybird's own Settings page"),
    (
        "ui.paste_last",
        {"dictation": "d", "seconds": 12.0, "outcome": "pasted", "copied_why": ""},
        "paste last: pasted",
    ),
    (
        "ui.copy_last",
        {"dictation": "d", "seconds": 12.0, "outcome": "copied", "copied_why": "asked"},
        "copy last: copied: press Cmd+V (asked)",
    ),
    (
        "ui.recent_paste",
        {"dictation": "", "seconds": None, "outcome": "dropped", "copied_why": ""},
        "a recent dictation: dropped: a dictation was in flight",
    ),
    (
        "clipboard.restored",
        {"dictation": "d", "late_ms": 12.5, "still_ours": True, "result": "restored", "error_type": ""},
        "",
    ),
    (
        "clipboard.restored",
        {"dictation": "d", "late_ms": 0.0, "still_ours": False, "result": "changed", "error_type": ""},
        "the clipboard changed after the paste, so the new contents are kept",
    ),
    (
        "clipboard.restored",
        {"dictation": "d", "late_ms": 0.0, "still_ours": False, "result": "unread", "error_type": "OSError"},
        "the clipboard was left as it is (its state could not be read: OSError)",
    ),
    (
        "clipboard.restored",
        {"dictation": "d", "late_ms": 0.0, "still_ours": True, "result": "failed", "error_type": "OSError"},
        "the earlier clipboard could not be put back (OSError); the text is left on it",
    ),
    (
        "clipboard.restored",
        {"dictation": "d", "late_ms": 0.0, "still_ours": True, "result": "emptied", "error_type": "OSError"},
        "",
    ),
    (
        "clipboard.left_empty",
        {"after": "restore", "error_type": "OSError", "second_error_type": "ValueError"},
        "the clipboard is left empty: the restore failed (OSError, then ValueError)",
    ),
    (
        "clipboard.left_empty",
        {"after": "write", "error_type": "OSError", "second_error_type": ""},
        "the clipboard is left empty: the write failed (OSError)",
    ),
    (
        "clipboard.busy",
        {"waited_s": 1.0},
        "the clipboard was not given back: a clipboard call was still running after 1 s",
    ),
    (
        "clipboard.count_failed",
        {"error_type": "OSError"},
        "the clipboard's change count could not be read (OSError); it is saved afresh",
    ),
    (
        "clipboard.access_failed",
        {"error_type": "OSError"},
        "the clipboard's access setting could not be read (OSError); it is read as allowed",
    ),
    (
        "paste.layout_unread",
        {"error_type": "OSError"},
        "the keyboard layout could not be read (OSError); the paste uses the US position of V",
    ),
    (
        "dictionary.refused",
        {"why": "dictionary.toml: term 2: written as is empty"},
        "the dictionary did not load; the last good one is in use: dictionary.toml: term 2: written as is empty",
    ),
    ("dictionary.failed", {"error_type": "TypeError"}, "the dictionary failed (TypeError); the model's text was used"),
    (
        "history.write_failed",
        {"error_type": "OperationalError", "error_name": "SQLITE_FULL"},
        "the dictation was not saved to History (OperationalError: SQLITE_FULL); it is kept in memory",
    ),
    (
        "history.dropped",
        {"dictation": "20261127-101500-0a1b2c3d", "why": "limit"},
        "a dictation that was not saved was let go (limit): 20261127-101500-0a1b2c3d",
    ),
    ("history.lost", {"count": 2}, "2 dictations were not saved to History before the quit"),
    ("dbkey.created", {}, "a new encryption key for the history was made and kept in the Keychain"),
    ("dbkey.unconfirmed", {}, "Open Secretarybird.app once to save the recovery key."),
    ("dbkey.confirmed", {}, "the recovery key was saved and confirmed"),
    ("dbkey.shown", {"result": "denied"}, "show the recovery key: denied"),
    ("dbkey.promoted", {}, "the history's new key, left by a rotation, is now the key in the Keychain"),
    (
        "dbkey.pending_clear_failed",
        {"result": "failed", "error_type": "errSecAuthFailed"},
        "a rotation's leftover key could not be deleted (errSecAuthFailed)",
    ),
    (
        "dbkey.start_failed",
        {"error_type": "AttributeError", "frames": ["dbkey.py:187 in start", "dbkey.py:210 in _start"]},
        "the history could not be opened: an error in the app (AttributeError)\n"
        "  dbkey.py:187 in start\n  dbkey.py:210 in _start",
    ),
    (
        "model.downloaded",
        {"gb": 2.47, "seconds": 312.4},
        "the speech model was downloaded and checked: 2.5 GB in 312 s",
    ),
    (
        "model.download_failed",
        {"error_type": "TimeoutError", "why": "no connection to huggingface.co"},
        "the speech model's download stopped: no connection to huggingface.co",
    ),
    ("history.set_aside", {"files": 2}, "the history's 2 files were set aside, not deleted: it starts empty"),
    ("dbkey.restored", {"result": "wrong", "error_type": ""}, "recovery key: wrong"),
    ("dbkey.restored", {"result": "damaged", "error_type": "SQLITE_CORRUPT"}, "recovery key: damaged (SQLITE_CORRUPT)"),
    (
        "hang",
        {"what": "the model call", "limit_s": 30.4},
        "the model call did not return within 30 s; exiting so it cannot stall every later dictation",
    ),
    (
        "run.ready",
        {"seconds": 0.8, "dictation_key": "right_option", "how_to_stop": "Ctrl-C stops"},
        "ready in 0.8 s: hold right option, speak, release; Ctrl-C stops",
    ),
    (
        "run.summary",
        {"dictations": 3, "text_p50_ms": 372, "text_p90_ms": 410, "paste_p50_ms": None, "paste_p90_ms": None},
        "3 dictations; release to text p50 372 ms, p90 410 ms; release to paste none",
    ),
    (
        "setup.stopped",
        {"step": "lock", "lines": ["the app is running: quit it first"]},
        "the app is running: quit it first",
    ),
    ("setup.warning", {"grant": "accessibility", "lines": ["one", "two"]}, "one\ntwo"),
    ("model.load_hung", {"limit_s": 300.0}, "loading the model did not finish within 300 s; exiting"),
    ("pill.start_failed", {"error_type": "OSError"}, "the pill could not start and is off for this run: OSError"),
    ("pill.failed", {"error_type": "ValueError"}, "the pill failed and is off for the rest of this run: ValueError"),
    (
        "sounds.failed",
        {"error_type": "KeyError"},
        "the sounds failed and are off for the rest of this run: KeyError",
    ),
    ("relaunch.refused", {"why": "not_an_app"}, "relaunch refused: not running as an app"),
    (
        "relaunch.refused",
        {"why": "limit", "recent": 3, "limit": 3, "window_s": 600.0},
        "relaunch refused: 3 relaunches in the last 600 s (limit 3)",
    ),
    (
        "relaunch.arranged",
        {"app": "Secretarybird.app", "count": 1, "limit": 3, "window_s": 600.0},
        "relaunching Secretarybird.app once this process exits (1 of 3 in 600 s)",
    ),
    ("microphone.answered", {"granted": True}, "microphone: allowed"),
    (
        "microphone.answered",
        {"granted": False},
        "microphone: not allowed; System Settings > Privacy & Security > Microphone turns it on",
    ),
    ("system_audio.answered", {"granted": True}, "system audio recording: allowed; relaunch to use it"),
    (
        "system_audio.answered",
        {"granted": False},
        "system audio recording: not allowed; media is never paused until it is turned on in System Settings",
    ),
    ("app.error", {"where": "on_main"}, "an error in the app (on_main); it goes on"),
    (
        "ui.error",
        {"where": "history.copy", "error_type": "ValueError"},
        "an error in a window (history.copy: ValueError); it goes on",
    ),
    (
        "ui.history_fix",
        {"dictation_id": "d-1", "chars": 4, "new_term": True, "seconds": 6.3},
        "a fix saved in History: 4 characters changed, a new term, 6.3 s from Cmd-D",
    ),
    ("ui.history_delete", {"dictation_id": "d-1", "found": True}, "a dictation deleted in History: d-1"),
    (
        "ui.history_delete",
        {"dictation_id": "d-1", "found": False},
        "a dictation deleted in History: d-1 (it was already gone)",
    ),
    ("ui.settings_changed", {"setting": "release_tail_s", "value": 0.15}, "settings: release_tail_s is now 0.15"),
    ("ui.settings_changed", {"setting": "microphone", "value": "bluetooth"}, "settings: microphone is now bluetooth"),
    (
        "ui.login_item_failed",
        {"action": "register", "code": 1},
        "open at login: turning it on failed (code 1)",
    ),
    (
        "ui.login_item_failed",
        {"action": "unregister", "code": 1},
        "open at login: turning it off failed (code 1)",
    ),
    (
        "ui.hotkey_unavailable",
        {"shortcut": "paste_last", "status": -9878},
        "the paste_last hot key could not be registered (status -9878): its menu item shows no key",
    ),
    (
        "tap.refused",
        {"attempt": 0, "retry_s": 2.0},
        "the key tap did not start again after a wake or a user switch; trying again in 2 s",
    ),
    (
        "tap.lost",
        {"attempts": 5},
        "the key tap did not start after 5 tries: the key is not heard until the next wake; check Input Monitoring",
    ),
    ("tap.rebuilt", {"attempt": 2}, "the key tap started again: the key is heard"),
    ("ui.pause", {"paused": True}, "dictation paused from the menu bar"),
    ("ui.pause", {"paused": False}, "dictation resumed from the menu bar"),
    (
        "ui.microphone_chosen",
        {"kind": "bluetooth", "default": False},
        "microphone chosen: a device (bluetooth)",
    ),
    (
        "ui.microphone_chosen",
        {"kind": "built_in", "default": True},
        "microphone chosen: the system default (built_in)",
    ),
    (
        "ui.onboarding_step",
        {"screen": "accessibility", "how": "done", "seconds": 12.34, "recovery": False},
        "onboarding: accessibility done after 12.3 s",
    ),
    (
        "ui.onboarding_step",
        {"screen": "microphone", "how": "later", "seconds": 25.0, "recovery": True},
        "onboarding: microphone later after 25.0 s, with the recovery lines",
    ),
    ("ui.onboarding_done", {"how": "practiced", "seconds": 95.0}, "onboarding done (practiced) in 95.0 s"),
    (
        "microphone.list_failed",
        {"error_type": "OSError"},
        "the microphone list could not be read (OSError); the last one stays",
    ),
    (
        "file_writer.close_timed_out",
        {"limit_s": 5.0},
        "a file write was still running after 5 s; the quit goes on",
    ),
    (
        "quit.cleanup_failed",
        {"error_type": "OSError"},
        "the clean-up before the quit failed (OSError); the app quits anyway",
    ),
    ("crash", {"thread": "dictation"}, "an uncaught error ended the dictation thread"),
    ("library.log", {"logger": "huggingface_hub", "message": "offline"}, "huggingface_hub: offline"),
    (
        "check.result",
        {"name": "model", "passed": True, "value": "loaded"},
        "model         PASS  loaded",
    ),
    ("check.total", {"seconds": 4.25}, "total 4.2 s"),
    ("check.verdict", {"failures": 0}, "CHECK PASS"),
    ("check.verdict", {"failures": 2}, "CHECK FAIL (2 failed)"),
    (
        "demo.started",
        {},
        "the pill is on the display that holds the pointer; Ctrl-C stops the demo",
    ),
]


@pytest.mark.parametrize(("event", "fields", "line"), GOLDEN)
def test_each_events_console_line_is_as_the_terminal_showed_it(
    event: str, fields: dict[str, Any], line: str, said: Callable[[], list[str]]
) -> None:
    logs.log.info(event, **fields)
    assert said() == line.splitlines()


def test_every_event_has_a_golden_line() -> None:
    assert {event for event, _, _ in GOLDEN} == set(logs.LINES)


def test_an_unknown_event_is_written_as_its_name_and_fields(said: Callable[[], list[str]]) -> None:
    logs.log.info("something.new", count=2, where=["a", 1], obj=Odd())
    assert said() == ["something.new count=2 where=[a, 1] obj=Odd"]


@pytest.mark.parametrize("text", ['He said "café" \\ok', "line\nbreak", "it's\ttabbed", "Hello \ud800 there."])
def test_the_scrub_blanks_the_text_as_written_raw_in_json_and_in_a_repr(text: str) -> None:
    logs.scrub.texts = (text,)
    for written in (text, json.dumps(text), json.dumps(text, ensure_ascii=False), repr(text), repr(KeyError(text))):
        assert logs.scrub(f"before {written} after").startswith("before ")
        assert logs.SCRUBBED in logs.scrub(written), written


def test_the_scrub_blanks_both_texts_the_model_text_and_the_pasted_text() -> None:
    logs.scrub.texts = ("ship the former IM fix", "ship the 400 IM fix")
    line = logs.scrub('model "ship the former IM fix" pasted ship the 400 IM fix.')
    assert line == f'model "{logs.SCRUBBED}" pasted {logs.SCRUBBED}.'
    # One text holds the other, so the longer one is scrubbed whole.
    logs.scrub.texts = ("the read me", "fix the read me now")
    assert logs.scrub("fix the read me now") == logs.SCRUBBED


def test_a_short_text_is_not_scrubbed() -> None:
    logs.scrub.texts = ("ok",)
    assert logs.scrub("looks ok") == "looks ok"


class Closable:
    """Stand in for a microphone whose close logs lines."""

    closed = False

    def close(self) -> None:
        for n in range(LINES_PER_THREAD):
            logs.log.info("closing", n=n)


LINES_PER_THREAD = 300


def test_app_lines_from_four_threads_each_parse_and_name_the_dictation_where_bound(
    capfd: pytest.CaptureFixture[str],
) -> None:
    logs.configure(Mode.APP)
    out = stand_ins(tone(1.0), lambda _s: "")[0]
    main_done = threading.Event()

    def on_main() -> None:
        for n in range(LINES_PER_THREAD):
            logs.log.info("main", n=n)
        main_done.set()

    def one_dictation() -> None:
        with bound_contextvars(dictation="d-1"):
            fired = threading.Event()

            def timer() -> None:
                for n in range(LINES_PER_THREAD):
                    logs.log.info("timer", n=n)
                fired.set()

            with watchdog(0.0, timer):
                closing = dictation.close_behind(Closable(), out, Entry("d-1", ""))  # ty: ignore[invalid-argument-type]
                for n in range(LINES_PER_THREAD):
                    logs.log.info("worker", n=n)
                fired.wait(5.0)
            assert closing.thread is not None
            closing.thread.join()
        logs.log.info("idle")

    threads = [threading.Thread(target=on_main), threading.Thread(target=one_dictation)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lines = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    assert len(lines) == 4 * LINES_PER_THREAD + 1
    assert all({"event", "level", "timestamp"} <= set(line) for line in lines)
    by_event = {line["event"]: line for line in lines}
    assert all(by_event[name]["dictation"] == "d-1" for name in ("worker", "closing", "timer"))
    assert "dictation" not in by_event["main"]
    assert "dictation" not in by_event["idle"]
    assert main_done.is_set()


def test_a_real_hang_line_names_its_dictation(capfd: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    logs.configure(Mode.APP)
    with pytest.MonkeyPatch.context() as mp:
        path = Path_(tmp_path)
        close_hangs(path, mp)
    lines = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    [hang] = [line for line in lines if line["event"] == "hang"]
    [done] = [line for line in lines if line["event"] == "dictation"]
    assert hang["dictation"] == done["dictation"]
    assert hang["what"] == "closing the microphone"


def test_an_error_that_ends_a_thread_is_a_crash_line(said: Callable[[], list[str]]) -> None:
    def fail() -> None:
        raise ZeroDivisionError("division by zero")

    thread = threading.Thread(target=fail, name="worker")
    thread.start()
    thread.join()
    lines = said()
    assert lines[0] == "an uncaught error ended the worker thread"
    assert lines[-1] == "ZeroDivisionError: division by zero"


def test_in_app_mode_a_crash_line_keeps_the_type_and_frames_but_never_the_message(
    capfd: pytest.CaptureFixture[str],
) -> None:
    logs.configure(Mode.APP)

    def look_up() -> None:
        raise KeyError(SENTINEL)

    def fail() -> None:
        try:
            look_up()
        except KeyError as error:
            error.add_note(SENTINEL)
            raise ValueError(SENTINEL) from error

    thread = threading.Thread(target=fail, name="worker")
    thread.start()
    thread.join()
    out = capfd.readouterr().out
    assert SENTINEL not in out
    [line] = [json.loads(text) for text in out.splitlines()]
    assert line["event"] == "crash"
    assert [stack["exc_type"] for stack in line["exception"]] == ["ValueError", "KeyError"]
    assert all(stack["frames"] for stack in line["exception"])


def test_in_app_mode_the_members_of_an_exception_group_lose_their_messages_too(
    capfd: pytest.CaptureFixture[str],
) -> None:
    logs.configure(Mode.APP)
    member = ValueError(SENTINEL)
    member.add_note(SENTINEL)
    inner = ExceptionGroup(SENTINEL, [member, SyntaxError(SENTINEL, ("file.py", 1, 1, SENTINEL))])
    try:
        raise ExceptionGroup(SENTINEL, [inner])
    except ExceptionGroup:
        logs.log.exception("crash", thread="worker")
    out = capfd.readouterr().out
    assert SENTINEL not in out
    [line] = [json.loads(text) for text in out.splitlines()]
    [[nested]] = line["exception"][0]["exceptions"]
    assert nested["exc_type"] == "ExceptionGroup"
    assert [stacks[0]["exc_type"] for stacks in nested["exceptions"]] == ["ValueError", "SyntaxError"]


def test_an_uncaught_error_on_the_main_thread_is_a_crash_line() -> None:
    done = subprocess.run(
        [sys.executable, "-c", "import secretarybird.logs\nraise ValueError('the end')"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1
    assert done.stdout.splitlines()[0] == "an uncaught error ended the main thread"
    assert done.stdout.splitlines()[-1] == "ValueError: the end"
    assert done.stderr == ""


def test_in_app_mode_the_libraries_logging_and_warnings_are_lines_in_the_log(
    capfd: pytest.CaptureFixture[str],
) -> None:
    logs.configure(Mode.APP)
    logging.getLogger("huggingface_hub").warning("no network: %s", "offline")
    logging.getLogger("huggingface_hub").info("below the level")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("a deprecated call", DeprecationWarning, stacklevel=1)
    out, err = capfd.readouterr()
    lines = [json.loads(line) for line in out.splitlines()]
    assert [(line["event"], line["level"], line["logger"]) for line in lines] == [
        ("library.log", "warning", "huggingface_hub"),
        ("library.log", "warning", "py.warnings"),
    ]
    assert lines[0]["message"] == "no network: offline"
    assert "a deprecated call" in lines[1]["message"]
    assert err == ""
    logs.configure(Mode.TERMINAL)
    assert logs.FORWARD not in logging.getLogger().handlers


def test_the_ready_line_carries_the_runs_stamp_in_the_log(capfd: pytest.CaptureFixture[str]) -> None:
    logs.configure(Mode.APP)
    startup.say_ready(Settings(), dictation.clock_ns(), "quit stops it", STAMP)
    [line] = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    assert line["event"] == "run.ready"
    assert line["mode"] == "terminal"
    assert line["version"] == {"commit": "0" * 40, "dirty": False, "app": None}
    assert line["model"] == {"repo": "stand-in/model", "revision": "stand-in"}
    assert line["precision"] == "float32"


def test_a_start_that_stops_names_its_step(tmp_path: Path) -> None:
    settings = tmp_path / "settings.toml"
    settings.write_text("dictation_key = 3\n")
    with capture_logs() as seen:
        assert cli.main(["dictate", "--config", str(settings)]) == startup.EXIT_SETUP
    [stopped] = seen
    assert (stopped["event"], stopped["step"], stopped["log_level"]) == ("setup.stopped", "settings", "error")


def test_the_checks_run_on_stand_ins_logs_no_line_of_its_own(said: Callable[[], list[str]]) -> None:
    entry = standins.dictate_clip(tone(1.0), lambda _s: "Hello.", lambda: None, Settings())
    assert entry.outcome == "pasted"
    assert said() == []  # The check's own `dictation` result line reports it.
