"""Test app mode on stand-ins: the `app` command, the lock, the session, and the app in its own process."""

from __future__ import annotations

import errno
import io
import itertools
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, override

import AppKit
import numpy as np
import pytest

from secretarybird import app, cli, dbkey, dictation, engine, history, logs, sounds, startup, state, store, tomlfile
from secretarybird.engine import REPO, ModelError
from secretarybird.indicator import NoticeKind, NullIndicator, State
from secretarybird.macos import runloop
from secretarybird.macos.auth import Asked
from secretarybird.macos.grants import Grant
from secretarybird.microphone import Microphone
from secretarybird.model_files import Got
from secretarybird.paste import CONCEALED_CLEAR_S, App, Clipboard, Desktop
from secretarybird.requests import Request, RequestKind, Via
from secretarybird.saving import LOCK_FILE
from secretarybird.settings import Live, Settings, SettingsFile, load, parse
from secretarybird.stamp import Mode
from secretarybird.standins import EDITOR, STAMP, ClipMicrophone, FakeClock, MemoryClipboard, ScriptedKeys, stand_ins
from secretarybird.ui import dictionary as dictionary_page
from secretarybird.ui import history as history_page
from secretarybird.ui import home as home_page
from secretarybird.ui import menubar, onboarding, permissions, recovery, shell
from secretarybird.ui import settings as settings_page
from secretarybird.ui.menubar import Phase as Shows
from secretarybird.ui.onboarding import Screen
from secretarybird.ui.permissions import ROWS, Read
from secretarybird.ui.shell import DICTIONARY, HISTORY, HOME, PERMISSIONS, SETTINGS, Banner, Status
from tests import support
from tests.support import FakeKeychain

KEY_ACCOUNT = dbkey.KEY_ACCOUNT

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from secretarybird.keys import KeyEvent


def settings_file(folder: Path, text: str = "") -> str:
    """Write a settings file and return its path, so the test never reads the user's."""
    file = folder / "settings.toml"
    file.write_text(text)
    return str(file)


class StandInApp:
    """Stand in for app.main and keep the settings it read."""

    def __init__(self) -> None:
        self.read: list[object] = []
        self.files: list[Path] = []

    def main(self, settings_file: Path) -> int:
        self.files.append(settings_file)
        try:
            self.read.append(load(settings_file))
        except cli.SettingsError as error:
            self.read.append(error)
        return 0


def test_the_app_command_hands_over_how_to_read_the_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in = StandInApp()
    monkeypatch.setattr(app, "main", stand_in.main)
    assert cli.main(["app", "--config", settings_file(tmp_path, "pill = false\n")]) == 0
    (settings,) = stand_in.read
    assert isinstance(settings, cli.Settings)
    assert settings.pill is False
    assert stand_in.files == [tmp_path / "settings.toml"]  # A choice from the menu is written here.


def test_a_settings_error_is_left_to_the_app_which_stays_up_to_show_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in = StandInApp()
    monkeypatch.setattr(app, "main", stand_in.main)
    assert cli.main(["app", "--config", settings_file(tmp_path, "dictation_key = 3\n")]) == 0
    (error,) = stand_in.read
    assert isinstance(error, cli.SettingsError)
    # Nothing is printed and nothing exits, because the app's window shows the error.
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("first", "second", "line"),
    [
        (Mode.APP, Mode.TERMINAL, "the app is running: quit it first"),
        (Mode.TERMINAL, Mode.APP, "secretarybird is running in a terminal on {folder}: stop it with"),
        (Mode.TERMINAL, Mode.TERMINAL, "another secretarybird is already running on {folder}"),
        (Mode.APP, Mode.APP, "another secretarybird is already running on {folder}"),
    ],
)
def test_a_second_run_is_told_who_holds_the_lock(tmp_path: Path, first: Mode, second: Mode, line: str) -> None:
    held = startup.take_lock(tmp_path, first)
    try:
        with pytest.raises(startup.SetupError) as refused:
            startup.take_lock(tmp_path, second)
        assert refused.value.lines[0].startswith(line.format(folder=tmp_path))
    finally:
        held.close()
    startup.take_lock(tmp_path, second).close()  # The lock is free again once the first holder lets go.


def test_a_lock_file_from_an_older_run_names_no_holder_and_the_new_holder_replaces_it(tmp_path: Path) -> None:
    (tmp_path / LOCK_FILE).write_text("")
    lock = startup.take_lock(tmp_path, Mode.APP)
    assert (tmp_path / LOCK_FILE).read_text() == "app\n"
    lock.close()
    startup.take_lock(tmp_path, Mode.TERMINAL).close()
    assert (tmp_path / LOCK_FILE).read_text() == "terminal\n"


class FullDisk(io.StringIO):
    """A lock file on a full disk, where the holder's name cannot be written."""

    @override
    def flush(self) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")


def test_a_full_disk_still_takes_the_lock_and_the_last_runs_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = FullDisk()
    monkeypatch.setattr(startup, "hold_lock", lambda _folder: held)
    assert startup.take_lock(tmp_path, Mode.APP) is held
    file = tmp_path / "state.json"
    state.change(file, return_page=SETTINGS.name)
    assert app.take_left(file).return_page == SETTINGS.name
    state.change(file, return_page=HOME.name)
    assert app.take_left(file).return_page == HOME.name  # Home is a page that a relaunch can return to.
    state.change(file, return_page=SETTINGS.name)

    def full(*_args: object, **_fields: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(state, "change", full)
    assert app.take_left(file).return_page == SETTINGS.name


@dataclass
class StandInWindow:
    """Stand in for the main window and record each open, as "auto <page>" for one the user did not ask for."""

    opened: list[str] = field(default_factory=list)
    statuses: list[Status] = field(default_factory=lambda: [Status.LOADING])
    detail: str = ""
    banner: Banner | None = None
    remade: list[tuple[str, ...]] = field(default_factory=list)

    def show(self, name: str | None = None, *, activate: bool = True) -> None:
        self.opened.append((name or HOME.name) if activate else f"quiet {name}")

    def show_automatically(self, name: str) -> None:
        assert name != HISTORY.name
        self.opened.append(f"auto {name}")

    @property
    def status(self) -> Status:
        return self.statuses[-1]

    def set_status(self, status: Status, detail: str = "") -> None:
        self.statuses.append(status)
        self.detail = detail

    def show_banner(self, banner: Banner) -> None:
        self.banner = banner

    def hide_banner(self) -> None:
        self.banner = None

    def remake(self, *names: str) -> None:
        self.remade.append(names)

    @property
    def shown_page(self) -> str | None:
        return self.opened[-1].removeprefix("auto ") if self.opened else None


class Display:
    """Stand in for the main thread and the screen."""

    def __init__(self) -> None:
        self.queued: list[Callable[[], None]] = []
        self.window = StandInWindow()
        self.hidden = 0
        self.output: Callable[[], list[str]] = list
        self.relaunched: list[str] = []
        self.exited: list[int] = []
        self.revealed: list[Path] = []
        self.timers: list[tuple[float, Callable[[], None]]] = []

    @property
    def said(self) -> list[str]:
        """Return the session's console lines so far."""
        return self.output()

    def run_main(self) -> None:
        while self.queued:
            self.queued.pop(0)()


class Model:
    def transcribe(self, samples: np.ndarray) -> str:
        return ""

    def warm(self) -> None:
        pass


MODEL = Model()


@dataclass
class Rig:
    """Build a session with stand-in parts."""

    folder: Path
    screen: Display = field(default_factory=Display)
    reads: dict[Grant, Read] = field(default_factory=lambda: dict(ALL_ON))
    onboarded: bool = True  # True means onboarding is done and the key confirmed. False is a first run.
    microphone: bool | None = True
    model_error: Exception | None = None
    tap_fails: bool = False
    relaunch_allowed: bool = True
    quit_asked: list[tuple[Callable[[], bool], Callable[[bool], None]]] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    transcribe: Callable[[np.ndarray], str] = lambda _samples: TEXT
    own_bundle_id: str | None = None
    keys: ScriptedKeys | None = None
    clipboard: MemoryClipboard = field(default_factory=MemoryClipboard)  # The session and the loop both write here.
    close_s: float = 0.0  # How long the stand-in microphone takes to close, in real time.
    mic: ClipMicrophone | None = None
    keychain: FakeKeychain = field(default_factory=lambda: FakeKeychain(items={KEY_ACCOUNT: support.TEST_KEY.hex()}))
    model_present: bool = True
    download_started: bool = False
    downloads: list[tuple[Callable[[int, int], None], Callable[[object], None]]] = field(default_factory=list)
    # Each requested download's progress and end callbacks, for the test to call.

    def load_model(self, _settings: Settings, _on_hang: Callable[[], None]) -> Model:
        if self.model_error is not None:
            raise self.model_error
        return MODEL

    def begin(self, settings: Settings, model: engine.Engine, session: app.Session) -> app.Running:
        assert model is MODEL
        del settings
        if self.tap_fails:
            raise startup.SetupError(
                startup.Step.TAP, "the key tap could not start: check Input Monitoring for Stand-in"
            )
        out, _, keys, mic, _ = stand_ins(tone(5.0), self.transcribe)
        mic.close_s = self.close_s
        self.keys, self.mic = keys, mic
        interrupts = session.interrupts

        def next_key(timeout_s: float) -> KeyEvent | None:
            interrupts.sleep(timeout_s / KEY_SPEEDUP)  # Sleep in real time so the loop does not spin.
            return keys.next(timeout_s)

        out = replace(
            out,
            next_key=next_key,
            shield=interrupts.shield,
            check_stop=interrupts.check,
            desktop=self.desktop(),
        )
        return app.Running(out, lambda: self.closed.append("tap and pill"), lambda: None)

    def desktop(self) -> Desktop:
        """Return a desktop on this clipboard whose concealed clear empties it."""
        clipboard = self.clipboard

        def clear() -> None:
            clipboard.changes += 1
            clipboard.held = ""

        return replace(clipboard.desktop(), own_bundle_id=self.own_bundle_id, clear=clear)

    def parts(self) -> app.Parts:
        screen = self.screen
        if not (self.folder / "settings.toml").exists():
            (self.folder / "settings.toml").write_text("pill = false\n")
        return app.Parts(
            responsible_app=lambda: "Stand-in",
            read_grants=lambda: dict(self.reads),
            microphone=lambda: self.microphone,
            take_lock=lambda: startup.take_lock(self.folder, Mode.APP),
            open_history=lambda: dbkey.start(self.folder, self.keychain, app=True),
            restore=lambda typed: dbkey.restore(self.folder, self.keychain, typed),
            load_model=self.load_model,
            read_stamp=lambda _settings: APP_STAMP,
            begin=self.begin,
            on_main=screen.queued.append,
            hide=lambda: setattr(screen, "hidden", screen.hidden + 1),
            quit_later=lambda finished, cleanup: (self.quit_asked.append((finished, cleanup)), QUIT_LATER)[1],
            relaunch=self.relaunch,
            desktop=self.desktop(),
            after=lambda delay_s, work: screen.timers.append((delay_s, work)),
            exit_now=screen.exited.append,
            folder=self.folder,
            state_file=self.folder / "state.json",
            settings=SettingsFile(self.folder / "settings.toml", support.QueueWriter().submit),
            reveal=self.screen.revealed.append,
            model_present=lambda: self.model_present,
            download_started=lambda: self.download_started,
            download_model=lambda progress, done: self.downloads.append((progress, done)),
        )

    def relaunch(self, *, counted: bool = True) -> str | None:
        if not self.relaunch_allowed:
            return runloop.refuse(
                why="limit", recent=3, limit=runloop.RELAUNCH_LIMIT, window_s=runloop.RELAUNCH_WINDOW_S
            )
        self.screen.relaunched.append("relaunch" if counted else "clicked")
        return None

    def session(self) -> app.Session:
        file = self.folder / "state.json"
        if self.onboarded and not file.exists():
            done = state.Onboarding(done=True)
            state.change(file, confirmed_fingerprint=dbkey.fingerprint(support.TEST_KEY), onboarding=done)
        session = app.Session(self.parts())
        session.window = self.screen.window
        return session

    def start(self) -> app.Session:
        """Run the setup, then the main thread's queued work."""
        session = self.session()
        session.prepare()
        self.screen.run_main()
        return session


APP_STAMP = replace(STAMP, mode=Mode.APP, version=replace(STAMP.version, dirty=None, app="0.1.0"))
KEY_SPEEDUP = 5  # The stand-in keys' waits run at a fifth of real time.
QUIT_LATER = 2  # The value the stand-in quit_later returns (NSTerminateLater).


def bad_key(folder: Path) -> None:
    (folder / "settings.toml").write_text("dictation_key = 'piano'\n")


SETUP_FAILURES = {
    "grant": (
        "Input Monitoring is not granted to Stand-in, so the key cannot be heard.",
        lambda rig: rig.reads.update(NO_INPUT_MONITORING),
    ),
    "settings": (
        "settings: dictation_key: must be one of",
        lambda rig: bad_key(rig.folder),
    ),
    "lock": ("secretarybird is running in a terminal on", lambda rig: startup.take_lock(rig.folder, Mode.TERMINAL)),
    "model": (
        f"the model could not be loaded: {REPO} is not in the local Hugging Face cache",
        lambda rig: setattr(rig, "model_error", ModelError(f"{REPO} is not in the local Hugging Face cache")),
    ),
    "tap": ("the key tap could not start", lambda rig: setattr(rig, "tap_fails", True)),
    "keychain": (
        "The Keychain could not be read or written (errSecUserCanceled)",
        lambda rig: rig.keychain.fail.__setitem__(("read", KEY_ACCOUNT), -128),
    ),
    "leftover wal": (dbkey.LEFTOVER_WAL, lambda rig: leftover_wal(rig.folder)),
}


def leftover_wal(folder: Path) -> None:
    store.wal_path(folder).write_bytes(b"left by a history moved away")


ALL_ON = dict.fromkeys(Grant, Read.ON)
NO_INPUT_MONITORING = {Grant.INPUT_MONITORING: Read.OFF}


@pytest.fixture
def rig(tmp_path: Path, said: Callable[[], list[str]]) -> Rig:
    made = Rig(tmp_path)
    made.screen.output = said
    return made


@pytest.mark.parametrize("failure", SETUP_FAILURES)
def test_each_setup_failure_shows_its_line_in_the_windows_banner_and_the_start_stops_there(
    rig: Rig, failure: str
) -> None:
    line, arrange = SETUP_FAILURES[failure]
    held = arrange(rig)
    session = rig.start()
    window = rig.screen.window
    assert session.phase is app.Phase.STOPPED
    assert window.status is Status.NOT_RUNNING
    assert window.banner is not None
    assert window.banner.cause.startswith(line.format(folder=rig.folder))
    page = PERMISSIONS if failure in {"grant", "tap"} else SETTINGS
    assert window.opened == [f"auto {page.name}"]  # Opens the page that fixes it, without taking focus.
    assert rig.screen.hidden == 0
    assert session.loop is None
    assert rig.screen.said[0] == window.banner.cause
    assert not session.done()  # The app stays up until a quit or a signal.
    session.interrupts.stop()
    assert session.done()
    if held is not None:
        held.close()


def test_an_unexpected_start_up_error_is_shown_and_logged_by_its_type_never_its_message(rig: Rig) -> None:
    logs.configure(Mode.APP)
    session = rig.session()

    def steps() -> None:
        raise RuntimeError("could not read /Users/someone/notes")

    session.guarded(steps)
    rig.screen.run_main()
    assert session.phase is app.Phase.STOPPED
    assert rig.screen.window.banner is not None
    assert rig.screen.window.banner.cause == "the start-up failed: RuntimeError"
    assert not any("someone" in line for line in rig.screen.said)
    assert any("the start-up failed: RuntimeError" in line for line in rig.screen.said)


@pytest.mark.parametrize(
    ("app_path", "writable", "stops"),
    [
        (Path("/private/var/folders/xy/T/AppTranslocation/5A1B/d/Secretarybird.app"), False, True),
        (Path("/Volumes/Secretarybird/Secretarybird.app"), False, True),  # The mounted DMG, which is read-only.
        (Path("/Volumes/Backup/Applications/Secretarybird.app"), True, False),  # An external drive the user chose.
        (Path("/Applications/Secretarybird.app"), True, False),
    ],
)
def test_a_start_from_the_disk_image_says_to_move_the_app_and_stops_before_anything_else(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, app_path: Path, *, writable: bool, stops: bool
) -> None:
    monkeypatch.setattr(startup.os, "access", lambda _path, _mode: writable)
    session = rig.session()
    session.parts = replace(session.parts, app_path=app_path)
    session.prepare()
    rig.screen.run_main()
    window = rig.screen.window
    try:
        if not stops:
            assert session.phase is not app.Phase.STOPPED
            return
        assert session.phase is app.Phase.STOPPED
        assert window.banner is not None
        assert window.banner.cause == "Secretarybird is running from its disk image."
        assert "drag Secretarybird to the Applications folder" in window.banner.remedy
        assert window.banner.button == "Quit"  # A relaunch would open the same copy.
        assert session.lock is None  # It stopped before the lock, the history or a grant.
        assert session.started is None
    finally:
        session.interrupts.stop()
        if session.lock is not None:
            session.lock.close()


def test_with_every_grant_the_app_hides_once_when_ready_and_never_shows_the_window(rig: Rig) -> None:
    session = rig.start()
    try:
        assert session.phase is app.Phase.READY
        assert rig.screen.window.status is Status.READY
        assert (rig.screen.window.opened, rig.screen.hidden) == ([], 1)
        assert rig.screen.said[-1].startswith("ready in ")
    finally:
        stop(session)
    assert rig.screen.hidden == 1


def test_a_missing_grant_that_does_not_stop_the_start_opens_permissions_and_stays_in_view(
    rig: Rig,
) -> None:
    rig.reads.update({Grant.MICROPHONE: Read.OFF, Grant.ACCESSIBILITY: Read.OFF})
    session = rig.start()
    try:
        assert session.phase is app.Phase.READY
        assert rig.screen.said[0] == "Microphone is not granted to Stand-in: each dictation would hear nothing."
        assert rig.screen.said[2].startswith("Accessibility is not granted to Stand-in")
        assert session.off_at_start == {Grant.ACCESSIBILITY, Grant.MICROPHONE}
        assert rig.screen.window.banner is None  # The start goes on, and the Permissions page shows the problem.
        assert (rig.screen.window.opened, rig.screen.hidden) == ([f"auto {PERMISSIONS.name}"], 0)  # Not hidden.
    finally:
        stop(session)


def test_a_dock_click_shows_home_and_closing_the_window_hides_the_app(rig: Rig) -> None:
    session = rig.start()
    try:
        delegate = app.SBAppDelegate.alloc().init()
        delegate.session = session
        assert delegate.applicationShouldHandleReopen_hasVisibleWindows_(None, False) is False  # The ObjC NO.
        assert rig.screen.window.opened == [HOME.name]  # The user's own open shows Home and makes it active.
        session.window_closed()
        assert rig.screen.hidden == 2  # Hidden once when ready and once on the close.
    finally:
        stop(session)


def test_the_about_panel_names_the_running_commit_once_the_stamp_is_read(rig: Rig) -> None:
    session = rig.session()
    assert session.commit() is None  # The panel then shows the bundle's own version line.
    session.stamp = replace(APP_STAMP, version=replace(APP_STAMP.version, commit="0123456789abcdef"))
    assert session.commit() == "0123456"


def test_a_missing_model_offers_a_sized_download_and_the_start_goes_on_once_it_is_done(rig: Rig) -> None:
    rig.model_present = False
    session = rig.start()
    window = rig.screen.window
    assert session.phase is app.Phase.LOADING
    assert window.status is Status.MODEL_NEEDED
    assert window.banner is not None
    assert (window.banner.cause, window.banner.button) == ("The speech model is not on this Mac yet.", "Download")
    assert "(2.5 GB)" in window.banner.remedy
    assert session.opening is not None
    assert session.opening.screens == (Screen.MODEL,)  # Onboarding is done, so only the model's screen shows.
    assert rig.downloads == []  # Nothing is fetched until the user asks.
    assert window.banner.action is not None
    window.banner.action()
    [(progress, done)] = rig.downloads
    assert window.banner is None
    progress(1_234_000_000, session.model.total)
    rig.screen.run_main()
    assert (window.status, window.detail) == (Status.DOWNLOADING, "1.2 of 2.5 GB")
    session.download()  # A second click while it runs starts nothing.
    assert len(rig.downloads) == 1
    done(None)
    wait_for(lambda: (rig.screen.run_main(), session.phase is app.Phase.READY)[1])
    session.interrupts.stop()
    assert session.model.got is Got.DONE


def test_a_download_that_stops_says_why_and_try_again_goes_on(rig: Rig) -> None:
    rig.model_present = False
    session = rig.start()
    window = rig.screen.window
    assert window.banner is not None
    assert window.banner.action is not None
    window.banner.action()
    rig.downloads[0][1](TimeoutError())
    assert window.status is Status.MODEL_NEEDED
    assert window.banner is not None
    assert window.banner.cause == "The speech model's download stopped: no connection to huggingface.co."
    assert window.banner.button == "Try Again"
    assert window.banner.action is not None
    assert session.model.why == "no connection to huggingface.co"
    window.banner.action()
    assert len(rig.downloads) == 2
    session.interrupts.stop()


def test_a_download_the_user_started_at_an_earlier_run_goes_on_by_itself(rig: Rig) -> None:
    rig.model_present, rig.download_started = False, True
    session = rig.start()
    assert len(rig.downloads) == 1
    assert rig.screen.window.status is Status.DOWNLOADING
    session.interrupts.stop()


def test_a_quit_before_the_model_is_ready_ends_at_once_and_lets_go_of_the_lock(rig: Rig) -> None:
    session = rig.session()
    session.lock = startup.take_lock(rig.folder, Mode.APP)
    assert session.should_terminate() == AppKit.NSTerminateNow
    startup.take_lock(rig.folder, Mode.TERMINAL).close()
    assert rig.quit_asked == []


def test_a_quit_while_ready_stops_the_loop_and_cleans_up_only_once_it_has_finished(rig: Rig) -> None:
    session = rig.start()
    assert session.should_terminate() == QUIT_LATER
    assert session.should_terminate() == AppKit.NSTerminateLater  # A second quit waits for the first.
    [(finished, cleanup)] = rig.quit_asked
    assert session.interrupts.stopping.is_set()
    wait_for(finished)
    cleanup(False)  # Called as runloop.quit_later calls it.
    assert rig.closed == ["tap and pill"]
    assert rig.screen.said[-1].startswith("0 dictations")
    startup.take_lock(rig.folder, Mode.TERMINAL).close()


CLOSE_S = 0.5  # Slower than PortAudio's close, so a quit lands during it.


def test_a_quit_while_the_microphone_closes_is_answered_only_once_it_is_closed(rig: Rig) -> None:
    in_model, quit_sent = threading.Event(), threading.Event()

    def waits(_samples: np.ndarray) -> str:
        in_model.set()
        quit_sent.wait(WAIT_S)
        return TEXT

    rig.transcribe, rig.close_s = waits, CLOSE_S
    session = rig.start()
    assert rig.keys is not None
    assert rig.mic is not None
    rig.keys.press(0.0, 1.0)
    assert in_model.wait(WAIT_S)
    assert rig.mic.open_streams == 1  # The microphone closes in the background while the model runs.
    session.should_terminate()
    quit_sent.set()
    [(finished, cleanup)] = rig.quit_asked
    wait_for(finished)
    assert rig.mic.open_streams == 0
    cleanup(False)  # Called as runloop.quit_later calls it.
    [entry] = records(rig.folder)
    assert entry["outcome"] == "failed"
    assert "the app quitting" in str(entry["reason"])
    assert entry["timings_ms"]["mic_close"] >= 1000 * CLOSE_S


def test_a_microphone_close_that_hangs_after_a_quit_exits_without_a_relaunch(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dictation, "MIC_CLOSE_LIMIT_S", CLOSE_S)
    in_model, quit_sent = threading.Event(), threading.Event()

    def waits(_samples: np.ndarray) -> str:
        in_model.set()
        quit_sent.wait(WAIT_S)
        return TEXT

    rig.transcribe, rig.close_s = waits, 3 * CLOSE_S  # This hangs past the limit.
    session = rig.start()
    assert rig.keys is not None
    rig.keys.press(0.0, 1.0)
    assert in_model.wait(WAIT_S)
    session.should_terminate()
    quit_sent.set()
    wait_for(lambda: bool(rig.screen.exited))
    assert (rig.screen.relaunched, rig.screen.exited) == ([], [dictation.EXIT_HUNG])
    [(finished, cleanup)] = rig.quit_asked
    wait_for(finished)
    cleanup(False)


def test_a_dictation_into_the_app_itself_is_copied_and_its_log_line_has_no_text(rig: Rig) -> None:
    logs.configure(Mode.APP)  # As cli.main does for the app.
    rig.own_bundle_id = OURS.bundle_id
    session = rig.start()
    try:
        assert rig.keys is not None
        assert rig.clipboard is not None
        clipboard = rig.clipboard
        clipboard.front = OURS  # The window is frontmost.
        rig.keys.press(0.0, 1.0)
        wait_for(lambda: bool(session.entries))
    finally:
        stop(session)
    [entry] = session.entries
    assert (entry.outcome, clipboard.held) == ("copied", TEXT)
    lines = [json.loads(line) for line in rig.screen.said]
    [copied] = [line for line in lines if line["event"] == "dictation"]
    assert (copied["outcome"], copied["dictation"]) == ("copied", entry.id)
    assert str(copied["reason"]).startswith("Secretarybird itself is frontmost")
    assert all(TEXT not in line for line in rig.screen.said)


def test_the_hang_exit_arranges_a_relaunch_then_exits(rig: Rig) -> None:
    session = rig.session()
    session.hang_exit(dictation.EXIT_HUNG)
    assert (rig.screen.relaunched, rig.screen.exited) == (["relaunch"], [dictation.EXIT_HUNG])
    rig.relaunch_allowed = False  # Over the limit, it still exits, but without a relaunch.
    session.hang_exit(dictation.EXIT_HUNG)
    assert (rig.screen.relaunched, rig.screen.exited) == (["relaunch"], [dictation.EXIT_HUNG] * 2)
    assert rig.screen.said == ["relaunch refused: 3 relaunches in the last 600 s (limit 3)"]


def test_pause_survives_a_hang_relaunch_only_and_only_one_start(rig: Rig) -> None:
    file = rig.folder / "state.json"
    session = rig.session()
    session.hang_exit(dictation.EXIT_HUNG)  # Not paused, so nothing is kept.
    assert not state.load(file).paused
    session.paused = True
    rig.relaunch_allowed = False
    session.hang_exit(dictation.EXIT_HUNG)  # With no relaunch, the user's next start resumes.
    assert not state.load(file).paused
    rig.relaunch_allowed = True
    session.hang_exit(dictation.EXIT_HUNG)
    assert state.load(file).paused
    again = rig.start()
    try:
        assert again.paused
        assert again.menu_status().phase is Shows.PAUSED
        assert rig.screen.window.status is Status.PAUSED
        assert not state.load(file).paused  # Cleared, so a later start by the user resumes.
    finally:
        stop(again)


def test_a_loaded_model_that_hangs_says_so_relaunches_and_exits(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    stacks = rig.folder / "stderr"
    monkeypatch.setattr(sys, "stderr", stacks.open("w"))  # A real file, as the app's log is.
    session = rig.session()
    session.load_hung()
    assert "thread 0x" in stacks.read_text()  # Every thread's stack is written for the log.
    assert rig.screen.said == [f"loading the model did not finish within {startup.LOAD_LIMIT_S:.0f} s; exiting"]
    assert (rig.screen.relaunched, rig.screen.exited) == (["relaunch"], [dictation.EXIT_HUNG])


@dataclass
class Quits:
    """Stand in for NSApp and only note each quit."""

    seen: list[object] = field(default_factory=list)

    def terminate_(self, sender: object) -> None:
        self.seen.append(sender)


def test_a_relaunch_the_user_clicked_reopens_its_page_without_focus_and_only_once(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    quits: list[object] = []
    monkeypatch.setattr(AppKit, "NSApp", lambda: replace(Quits(), seen=quits))
    first = rig.session()
    first.open_window(SETTINGS.name)
    assert first.relaunch() == ""
    assert rig.screen.relaunched == ["clicked"]  # Not counted toward the hang limit.
    assert quits == [None]  # Then the quit, which finishes the writes.
    second = rig.start()
    try:
        assert rig.screen.window.opened == [SETTINGS.name, f"quiet {SETTINGS.name}"]
        assert rig.screen.hidden == 0  # The window is open, so the app is not hidden when ready.
        assert state.load(rig.folder / "state.json").return_page == ""
    finally:
        stop(second)
    assert app.take_left(rig.folder / "state.json").return_page == ""
    state.change(rig.folder / "state.json", return_page="piano")
    assert app.take_left(rig.folder / "state.json").return_page == ""


def test_relaunch_says_why_when_it_is_refused(rig: Rig) -> None:
    rig.relaunch_allowed = False
    assert rig.session().relaunch() == "relaunch refused: 3 relaunches in the last 600 s (limit 3)"
    assert rig.screen.said == ["relaunch refused: 3 relaunches in the last 600 s (limit 3)"]


def test_a_settings_error_reveals_the_file_and_any_other_stop_relaunches_from_the_banner(rig: Rig) -> None:
    bad_key(rig.folder)
    rig.start()
    banner = rig.screen.window.banner
    assert banner is not None
    assert banner.action is not None
    assert banner.button == app.REVEAL_SETTINGS
    banner.action()
    assert rig.screen.revealed == [rig.folder / "settings.toml"]
    other = Rig(rig.folder / "other", relaunch_allowed=False)
    other.reads.update(NO_INPUT_MONITORING)
    other.folder.mkdir()
    other.start()
    first = other.screen.window.banner
    assert first is not None
    assert first.action is not None
    assert first.button == app.RELAUNCH
    first.action()  # Refused, and the banner says why.
    assert other.screen.window.banner is not None
    assert other.screen.window.banner.cause == app.COULD_NOT_RELAUNCH


def test_the_window_says_where_the_start_is_and_remakes_its_pages_once_the_history_opens(rig: Rig) -> None:
    session, window = rig.start(), rig.screen.window
    try:
        assert window.statuses == [Status.LOADING, Status.KEYCHAIN, Status.LOADING, Status.READY]
        assert window.remade == [(HOME.name, HISTORY.name, DICTIONARY.name, SETTINGS.name)]
        session.pause(True)
        session.pause(False)
        assert window.statuses[-2:] == [Status.PAUSED, Status.READY]
    finally:
        stop(session)


def test_the_security_box_reads_the_confirmation_from_memory_not_state_json(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = rig.session()
    session.prepare()
    rig.screen.run_main()
    box = app.security(session)
    assert box is not None
    assert session.started is not None
    assert session.started.key is not None

    def no_read(_path: Path) -> object:
        raise AssertionError("read state.json on a redraw")

    monkeypatch.setattr(state, "load", no_read)
    assert all(box.confirmed() for _ in range(100))  # Confirmed at the start and read only once.
    session.confirmed_fingerprint = ""
    assert not box.confirmed()
    monkeypatch.undo()
    session.confirm_key(dbkey.fingerprint(session.started.key))
    assert box.confirmed()
    assert state.load(session.parts.state_file).confirmed_fingerprint == dbkey.fingerprint(session.started.key)
    stop(session)


def test_the_main_window_makes_each_page_on_the_real_parts_and_waits_for_the_history(rig: Rig) -> None:
    rig.onboarded = False  # A first run, where the key is not confirmed yet.
    session = rig.session()
    writer = tomlfile.Writer(lambda work: work())
    files = app.Files(writer, rig.folder / "dictionary.toml")
    try:
        window = app.main_window(session, files)
        made = {name: make(window) for name, make in window.factories.items()}
        assert all(isinstance(made[slot.name], shell.Placeholder) for slot in (HISTORY, DICTIONARY))
        first_home = made[HOME.name]
        assert isinstance(first_home, home_page.HomePage)
        assert first_home.parts.reader is None  # Waiting for the history shows as loading, not locked.
        assert first_home.model.state is home_page.State.LOADING
        assert made[SETTINGS.name].model.parts.security is None  # ty: ignore[missing-attribute]
        session.prepare()
        rig.screen.run_main()
        made = {name: make(window) for name, make in window.factories.items()}
        assert isinstance(made[HISTORY.name], history_page.HistoryPage)
        assert isinstance(made[HOME.name], home_page.HomePage)
        assert session.dictated == {
            HOME.name: made[HOME.name].dictated,  # ty: ignore[missing-attribute]
            HISTORY.name: made[HISTORY.name].dictated,  # ty: ignore[missing-attribute]
        }
        assert isinstance(made[DICTIONARY.name], dictionary_page.DictionaryPage)
        assert isinstance(made[SETTINGS.name], settings_page.SettingsPage)
        box = made[SETTINGS.name].model.parts.security  # ty: ignore[missing-attribute]
        assert box is not None
        assert not box.confirmed()
        assert isinstance(made[PERMISSIONS.name], permissions.PermissionsPage)
    finally:
        writer.close()
        stop(session)


def test_a_kept_dictation_reaches_history_and_home_on_the_main_thread_and_copy_uses_the_loop(
    rig: Rig,
) -> None:
    session = rig.start()
    shown: list[str] = []
    session.dictated = {
        HISTORY.name: lambda found: shown.append(f"history {found.text}"),
        HOME.name: lambda found: shown.append(f"home {found.words}"),
    }
    try:
        dictate_once(rig, session)
        rig.screen.run_main()
        assert shown == [f"history {TEXT}", f"home {len(TEXT.split())}"]
        assert rig.clipboard is not None
        rig.clipboard.held = "something else"
        session.copy_text("a path")
        wait_for(lambda: rig.clipboard.held == "a path")  # The loop's clipboard owner copied it.
    finally:
        stop(session)
    session.copy_text("a command")  # With no loop, the copy happens at once.
    assert rig.clipboard.held == "a command"


SECRET = "AVYA-T6FT-37F5-KRY3-WV4V-RTJI-5HXU"  # noqa: S105


def test_with_no_loop_the_recovery_copy_is_answered_at_once_and_a_quit_clears_it(rig: Rig) -> None:
    rig.reads.update(NO_INPUT_MONITORING)  # The usual first install, where the start stops before the model.
    session = rig.start()
    answers: list[bool] = []
    session.copy_secret(SECRET, answers.append)
    rig.screen.run_main()
    assert session.loop is None
    assert answers == [True]
    assert rig.clipboard.held == SECRET
    session.wind_down(late=False)  # A relaunch after granting Input Monitoring also clears the copied key.
    assert rig.clipboard.held == ""


def test_a_recovery_copy_while_loading_is_handed_to_the_loop_which_clears_it(rig: Rig) -> None:
    session = rig.session()
    session.prepare()  # Loaded, and `begin` waits on the main queue.
    answers: list[bool] = []
    session.copy_secret(SECRET, answers.append)
    rig.screen.run_main()  # Runs the answer, then `begin`.
    try:
        assert answers == [True]
        assert session.running is not None
        assert session.before_loop.clipboard.pending is None
        assert session.running.out.clipboard.pending is not None  # The loop's poll owns the clear now.
        [(_delay_s, settle)] = rig.screen.timers
        settle()  # The session's timer finds nothing left to do.
        assert rig.clipboard.held == SECRET
    finally:
        stop(session)
    assert rig.clipboard.held == ""  # The loop's `finally` cleared it.


def test_a_late_quit_gives_back_the_clipboard_the_stuck_loop_still_owes_and_still_saves(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = rig.session()
    session.prepare()
    rig.screen.run_main()
    before = rig.clipboard.held
    try:
        assert session.running is not None
        assert session.saver is not None
        assert session.lock is not None
        clipboard = session.running.out.clipboard
        pasted = clipboard.paste("the dictated text", EDITOR, copy_reason="", restore_delay_s=3600.0)
        assert pasted.outcome == "pasted"  # The loop hangs in the model before restoring.
        assert rig.clipboard.held == "the dictated text"
        session.current = dictation.Entry("in-flight", "", text="the next text")
        closed: list[str] = []
        close = session.saver.close
        monkeypatch.setattr(session.saver, "close", lambda: closed.append("saver") or close())
        session.interrupts.stop()  # As should_terminate does.
        session.wind_down(late=True)
        assert rig.clipboard.held == before
        assert clipboard.pending is None
        assert [entry["id"] for entry in records(rig.folder)] == ["in-flight"]
        assert closed == ["saver"]
        assert session.lock.closed
    finally:
        stop(session)


def test_two_recovery_copies_with_no_loop_each_last_their_own_90_s(rig: Rig) -> None:
    rig.reads.update(NO_INPUT_MONITORING)
    session = rig.start()
    clock = FakeClock()
    session.before_loop = startup.PreLoop(Clipboard(rig.desktop(), clock.now, nullcontext))
    session.copy_secret(SECRET, lambda _copied: None)
    clock.sleep(60.0)
    session.copy_secret("ANOTHER-KEY", lambda _copied: None)
    clock.sleep(CONCEALED_CLEAR_S - 60.0 + 1.0)  # The first copy's 90 s.
    for _delay_s, settle in rig.screen.timers[:]:
        settle()
    assert rig.clipboard.held == "ANOTHER-KEY"
    clock.sleep(60.0)  # The second copy's 90 s.
    for _delay_s, settle in rig.screen.timers[:]:
        settle()
    assert rig.clipboard.held == ""


WAIT_S = 5.0  # A stand-in step that has not happened by then never will.


def wait_for(condition: Callable[[], bool]) -> None:
    end = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def stop(session: app.Session) -> None:
    session.interrupts.stop()
    if session.loop is not None:
        wait_for(session.loop.finished)
    session.wind_down(late=False)


def records(folder: Path) -> list[dict[str, object]]:
    return support.records_in(folder)


def tone(seconds: float) -> np.ndarray:
    t = np.arange(round(seconds * 16_000)) / 16_000
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


TEXT = "Hello there."
OURS = App("Secretarybird", "local.secretarybird")


def dictate_once(rig: Rig, session: app.Session) -> dictation.Entry:
    assert rig.keys is not None
    rig.keys.press(0.0, 1.0)
    wait_for(lambda: bool(session.entries) and session.current is None)
    return session.entries[-1]


def ask(session: app.Session, kind: RequestKind) -> None:
    """Queue a request as the hot key makes it."""
    assert session.running is not None
    out = session.running.out
    session.requests.put(Request(kind, EDITOR, out.now() / 1e9, Via.HOTKEY))


def test_paste_last_after_a_restart_pastes_the_last_dictation_read_from_the_history(rig: Rig) -> None:
    logs.configure(Mode.APP)  # As cli.main does for the app.
    first = rig.start()
    try:
        entry = dictate_once(rig, first)
    finally:
        stop(first)
    rig.screen.queued.clear()
    rig.clipboard.pasted.clear()
    second = rig.start()  # The next run reads the history from secretarybird.db.
    try:
        assert rig.clipboard is not None
        assert second.find_recent(None) is not None
        ask(second, RequestKind.PASTE)
        wait_for(lambda: bool(rig.clipboard and rig.clipboard.pasted))
    finally:
        stop(second)
    assert rig.clipboard.pasted == [TEXT]
    lines = [json.loads(line) for line in rig.screen.said]
    [asked] = [line for line in lines if line["event"] == "ui.paste_last"]
    assert (asked["dictation"], asked["outcome"]) == (entry.id, "pasted")
    assert all(TEXT not in line for line in rig.screen.said)


def test_a_hot_key_before_the_loop_runs_is_dropped_with_its_line_not_served_late(rig: Rig) -> None:
    logs.configure(Mode.APP)
    first = rig.start()
    try:
        dictate_once(rig, first)
    finally:
        stop(first)
    rig.screen.queued.clear()
    second = rig.session()
    second.prepare()  # Loaded, and `begin` waits on the main queue.
    second.requests.put(Request(RequestKind.PASTE, EDITOR, 0.0, Via.HOTKEY))  # Ctrl-Opt-V while loading.
    rig.screen.run_main()
    try:
        second.copy_text("after")  # Served after anything queued before it.
        wait_for(lambda: rig.clipboard.held == "after")
    finally:
        stop(second)
    lines = [json.loads(line) for line in rig.screen.said]
    assert [line["outcome"] for line in lines if line["event"] == "ui.paste_last"] == ["dropped"]


def test_copy_last_copies_the_dictation_just_made_without_reading_the_records_again(rig: Rig) -> None:
    session = rig.start()
    try:
        entry = dictate_once(rig, session)
        found = session.find_recent(None)
        assert found is not None
        assert (found.id, found.text) == (entry.id, TEXT)
        assert rig.clipboard is not None
        rig.clipboard.held = "something else"
        ask(session, RequestKind.COPY)
        wait_for(lambda: bool(rig.clipboard and rig.clipboard.held == TEXT))
    finally:
        stop(session)
    assert len(rig.clipboard.pasted) == 1  # Only the dictation's own paste, because a copy posts no Cmd+V.


def test_a_dictation_deleted_in_history_is_never_pasted_or_copied_after_nor_after_a_restart(rig: Rig) -> None:
    logs.configure(Mode.APP)
    writer = tomlfile.Writer(lambda work: work())
    first = rig.start()
    try:
        entry = dictate_once(rig, first)
        window = app.main_window(first, app.Files(writer, rig.folder / "dictionary.toml"))
        page = window.factories[HISTORY.name](window)
        assert isinstance(page, history_page.HistoryPage)
        assert (page.parts.recent, page.parts.saver) == (first.recent, first.saver)
        parts = page.parts
        assert history_page.delete_dictation(parts.reader, parts.saver, parts.recent, entry.id)
        for kind in (RequestKind.PASTE, RequestKind.COPY):
            ask(first, kind)
        first.requests.put(Request(RequestKind.PASTE, EDITOR, 0.0, Via.MENU, dictation_id=entry.id))
        wait_for(lambda: sum('"ui.' in line for line in rig.screen.said) >= 3)
    finally:
        writer.close()
        stop(first)
    assert rig.clipboard is not None
    assert (rig.clipboard.pasted, rig.clipboard.held != TEXT) == ([TEXT], True)  # Only the dictation's own paste.
    lines = [json.loads(line) for line in rig.screen.said]
    asked = [(line["event"], line["outcome"]) for line in lines if line["event"].startswith("ui.")]
    assert asked == [("ui.paste_last", "none"), ("ui.copy_last", "none"), ("ui.recent_paste", "none")]
    second = rig.start()
    try:
        assert second.find_recent(None) is None
        assert support.records_in(second.parts.folder) == []
    finally:
        stop(second)


def test_a_store_that_cannot_be_read_leaves_paste_last_empty_and_the_start_goes_on(rig: Rig) -> None:
    def broken(_folder: Path, _key: dbkey.Key) -> tuple[history.Recent, list[str]]:
        raise OSError

    session = rig.session()
    session.parts = replace(session.parts, last_dictations=broken)
    session.prepare()
    rig.screen.run_main()
    try:
        assert session.phase is app.Phase.READY
        assert session.find_recent(None) is None
        assert "an error in the app (last_dictations); it goes on" in rig.screen.said
        assert session.recent_unread
    finally:
        stop(session)


def test_a_history_read_that_reports_a_problem_marks_the_recent_dictations_unread(rig: Rig) -> None:
    session = rig.session()
    session.read_recent(support.TEST_KEY)  # The folder has no history yet, so the read-only open fails.
    assert (session.recent_unread, session.find_recent(None)) == (True, None)
    support.history_in(rig.folder)
    session.read_recent(support.TEST_KEY)
    assert not session.recent_unread


def test_a_hot_key_while_the_history_cannot_open_does_nothing(rig: Rig) -> None:
    rig.keychain.fail[("read", KEY_ACCOUNT)] = -128  # The history stays shut, so the start stops.
    session = rig.start()
    session.requests.put(Request(RequestKind.PASTE, EDITOR, 0.0, Via.HOTKEY))
    assert (session.phase, session.loop, session.find_recent(None)) == (app.Phase.STOPPED, None, None)
    session.wind_down(late=False)


def test_the_wind_down_unregisters_the_hot_keys_once(rig: Rig) -> None:
    released: list[str] = []
    session = rig.session()
    session.parts = replace(session.parts, close_extras=lambda: released.append("hot keys"))
    session.wind_down(late=False)
    session.wind_down(late=False)
    assert released == ["hot keys"]


def test_an_error_out_of_the_main_loop_still_winds_down(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[str] = []
    session = rig.session()
    session.parts = replace(session.parts, close_extras=lambda: released.append("hot keys"))
    monkeypatch.setattr(session.interrupts, "install", lambda: None)  # No real signal handlers in a test.
    monkeypatch.setattr(session, "start_setup", lambda: None)

    def fails(_done: Callable[[], bool]) -> None:
        raise RuntimeError

    monkeypatch.setattr(runloop, "run_main_loop", fails)
    with pytest.raises(RuntimeError):
        session.run()
    assert released == ["hot keys"]


class Shown(NullIndicator):
    def __init__(self) -> None:
        self.states: list[State] = []

    @override
    def show(self, state: State) -> None:
        self.states.append(state)


def test_the_cues_go_around_the_pill_with_the_bundled_sounds_loaded() -> None:
    pill = Shown()
    cues = app.with_cues(pill, Live(Settings(sounds=False)))
    assert isinstance(cues, sounds.Cues)
    cues.show(State.RECORDING)  # With sounds off, the state is passed on and nothing is queued for the main thread.
    assert pill.states == [State.RECORDING]
    assert not cues.off


def test_sounds_that_do_not_load_leave_the_pill_alone_and_say_so(tmp_path: Path, said: Callable[[], list[str]]) -> None:
    pill = Shown()
    assert app.with_cues(pill, Live(Settings(sounds=True)), sounds.SystemSounds(tmp_path)) is pill
    assert said() == ["the sounds failed and are off for the rest of this run: SoundError"]


@dataclass
class Bar:
    """Stand in for the grant watch's reads and the refreshes."""

    accessibility: bool = True
    secure_input: bool = False
    refreshed: list[Shows] = field(default_factory=list)
    saved: list[str] = field(default_factory=list)


def with_bar(rig: Rig) -> tuple[app.Session, Bar]:
    bar, session = Bar(), rig.session()
    session.parts = replace(
        session.parts,
        refresh_menu=lambda: bar.refreshed.append(session.menu_status().phase),
        accessibility=lambda: bar.accessibility,
        secure_input=lambda: bar.secure_input,
        save_microphone=bar.saved.append,
    )
    return session, bar


def started(rig: Rig) -> tuple[app.Session, Bar]:
    session, bar = with_bar(rig)
    session.prepare()
    rig.screen.run_main()
    return session, bar


def test_the_menu_bar_says_loading_then_ready_with_the_key(rig: Rig) -> None:
    session, bar = with_bar(rig)
    assert session.menu_status() == menubar.Status(Shows.LOADING)
    session.prepare()
    rig.screen.run_main()
    try:
        assert session.menu_status() == menubar.Status(Shows.READY, "right_option")
        assert bar.refreshed == [Shows.READY]
    finally:
        stop(session)


def test_a_stopped_start_shows_not_running(rig: Rig) -> None:
    rig.reads.update(NO_INPUT_MONITORING)
    _session, bar = started(rig)
    assert bar.refreshed == [Shows.NOT_RUNNING]


def test_a_history_that_cannot_open_shows_not_running_with_paste_and_copy_off(rig: Rig) -> None:
    rig.keychain.fail[("read", KEY_ACCOUNT)] = -128
    session, bar = started(rig)
    assert bar.refreshed == [Shows.NOT_RUNNING]
    items = menubar.build(menubar.Snapshot(status=session.menu_status()), menubar.local_now())
    paste, copy = (item for item in items if item.click is not None and item.click.choice in LAST_CHOICES)
    assert not paste.enabled
    assert not copy.enabled


def test_while_the_restore_window_asks_the_menu_bar_says_loading(rig: Rig) -> None:
    support.history_in(rig.folder)
    rig.keychain = FakeKeychain()  # The Keychain lost the key.
    session, _ = with_windows(rig)
    session.prepare()
    rig.screen.run_main()
    assert session.menu_status().phase is Shows.LOADING
    session.interrupts.stop()


def test_while_the_restore_window_asks_home_says_the_history_is_locked_and_brings_it_back(rig: Rig) -> None:
    support.history_in(rig.folder)
    rig.keychain = FakeKeychain()  # The Keychain lost the key.
    session, windows = with_windows(rig)
    session.prepare()
    rig.screen.run_main()
    writer = tomlfile.Writer(lambda work: work())
    try:
        assert rig.screen.window.remade[-1] == (HOME.name,)
        window = app.main_window(session, app.Files(writer))
        page = window.factories[HOME.name](window)
        assert isinstance(page, home_page.HomePage)
        assert page.model.state is home_page.State.LOCKED
        [restore] = windows
        restore.shown = False
        page.parts.enter_key()
        assert restore.shown
    finally:
        writer.close()
        session.interrupts.stop()


def test_the_menus_open_goes_to_home_and_show_all_goes_to_history(rig: Rig) -> None:
    session = rig.session()
    actions = app.menu_actions(session, queue.SimpleQueue())
    actions.open_app()
    actions.open_history()
    actions.open_settings()
    assert rig.screen.window.opened == [HOME.name, HISTORY.name, SETTINGS.name]


def test_pause_carried_by_a_hang_relaunch_shows_loading_with_pause_checked(rig: Rig) -> None:
    session = rig.session()
    session.paused = True  # take_left queues it before the model loads.
    assert session.menu_status() == menubar.Status(Shows.LOADING, paused=True)


LAST_CHOICES = {menubar.Choice.PASTE_LAST, menubar.Choice.COPY_LAST}


def test_a_dictation_in_flight_shows_recording_then_transcribing(rig: Rig) -> None:
    in_model, release = threading.Event(), threading.Event()

    def waits(_samples: np.ndarray) -> str:
        in_model.set()
        release.wait(WAIT_S)
        return TEXT

    rig.transcribe = waits
    session, _bar = started(rig)
    try:
        assert rig.keys is not None
        rig.keys.press(0.0, 1.0)
        wait_for(lambda: session.current is not None)
        assert session.menu_status().phase in {Shows.RECORDING, Shows.TRANSCRIBING}
        assert in_model.wait(WAIT_S)
        assert session.menu_status().phase is Shows.TRANSCRIBING
        session.key_heard(False)  # A lost key tap outranks the dictation, which is still in flight.
        assert session.menu_status() == menubar.Status(Shows.KEY_NOT_HEARD, "right_option", in_flight=True)
        session.key_heard(True)
        release.set()
        wait_for(lambda: session.current is None)
        assert session.menu_status().phase is Shows.READY
    finally:
        release.set()
        stop(session)


def test_pause_refuses_each_key_down_before_the_microphone_opens_until_resume(rig: Rig) -> None:
    session, bar = started(rig)
    try:
        session.pause(True)
        assert bar.refreshed[-1] is Shows.PAUSED
        assert rig.keys is not None
        assert rig.mic is not None
        rig.keys.press(0.0, 1.0)
        wait_for(lambda: "ignored a press while paused: resume from the menu bar" in rig.screen.said)
        assert (session.entries, rig.mic.open_streams) == ([], 0)
        session.pause(False)
        assert bar.refreshed[-1] is Shows.READY
    finally:
        stop(session)


def test_the_grant_watch_shows_accessibility_off_and_secure_input_and_refreshes_only_on_a_change(rig: Rig) -> None:
    session, bar = started(rig)
    try:
        assert session.watch_grants() is False  # A repeating watch is never done.
        assert bar.refreshed == [Shows.READY]
        bar.accessibility = False
        session.watch_grants()
        bar.secure_input = True
        session.watch_grants()
        session.watch_grants()
        assert bar.refreshed[1:] == [Shows.NEEDS_ACCESSIBILITY, Shows.SECURE_INPUT]
    finally:
        stop(session)


class Notices(NullIndicator):
    def __init__(self) -> None:
        self.cards: list[tuple[str, str, NoticeKind]] = []

    @override
    def notice(self, title: str, detail: str, kind: NoticeKind = NoticeKind.TROUBLE) -> None:
        self.cards.append((title, detail, kind))


def test_a_key_tap_that_gave_up_shows_key_not_heard_until_it_is_heard_again(rig: Rig) -> None:
    session, bar = started(rig)
    pill, running = Notices(), session.running
    assert running is not None
    session.running = replace(running, out=replace(running.out, indicator=pill))
    window = rig.screen.window
    try:
        session.key_heard(False)
        assert (bar.refreshed[-1], window.status) == (Shows.KEY_NOT_HEARD, Status.KEY_NOT_HEARD)
        assert pill.cards == [(Status.KEY_NOT_HEARD.value, shell.KEY_NOT_HEARD_LINE, NoticeKind.TROUBLE)]
        session.pause(True)
        session.pause(False)
        assert window.status is Status.KEY_NOT_HEARD
        session.key_heard(True)
        assert (bar.refreshed[-1], window.status, len(pill.cards)) == (Shows.READY, Status.READY, 1)
    finally:
        stop(session)


def test_the_grant_watch_reads_the_microphone_on_one_worker_at_a_time_and_shows_it_off(rig: Rig) -> None:
    session, bar = started(rig)
    jobs: list[tuple[Callable[[], object], Callable[[object], None]]] = []
    session.parts = replace(session.parts, background=lambda job, done: jobs.append((job, done)))
    try:
        session.watch_grants()
        session.read_microphone()
        assert len(jobs) == 1  # A read is under way, so the next starts none.
        rig.microphone = False  # Revoked in System Settings.
        job, done = jobs.pop()
        done(job())
        assert bar.refreshed[-1] is Shows.NEEDS_MICROPHONE
        session.read_microphone()
        _job, done = jobs.pop()
        done(OSError())  # A read that fails counts as on.
        assert bar.refreshed[-1] is Shows.READY
    finally:
        stop(session)


def test_the_grant_watch_reads_the_microphone_every_twelfth_tick_and_when_the_menu_opens(rig: Rig) -> None:
    session, _bar = started(rig)
    jobs: list[Callable[[], object]] = []

    def background(job: Callable[[], object], done: Callable[[object], None]) -> None:
        jobs.append(job)
        done(True)

    session.parts = replace(session.parts, background=background)
    try:
        for _ in range(2 * app.MICROPHONE_EVERY):
            session.watch_grants()
        assert len(jobs) == 2
        app.menu_actions(session, queue.SimpleQueue()).menu_open(True)
        assert (len(jobs), session.menu_shown) == (3, True)
        session.menu_opened(False)
        assert (len(jobs), session.menu_shown) == (3, False)
    finally:
        stop(session)


def test_the_loop_sees_the_menu_open(rig: Rig) -> None:
    session = rig.start()
    try:
        assert session.running is not None
        menu_open = session.running.out.menu_open
        assert menu_open() is False
        session.menu_shown = True
        assert menu_open() is True
    finally:
        stop(session)


def test_a_microphone_chosen_from_the_menu_is_saved(rig: Rig) -> None:
    session, bar = started(rig)
    try:
        assert session.microphone == ("", "")  # settings.toml's value, the system default.
        session.choose_microphone("uid-1", "Desk Mic")
        assert bar.saved == ["uid-1"]
        assert state.load(rig.folder / "state.json").microphone_name == "Desk Mic"  # Never written to settings.toml.
    finally:
        stop(session)


def test_the_menus_microphone_is_the_next_dictations_once_written_even_after_a_queued_settings_read(
    rig: Rig,
) -> None:
    file = rig.folder / "settings.toml"
    file.write_text("pill = true\n")
    on_main: list[Callable[[], None]] = []
    writer = tomlfile.Writer(on_main.append)
    session, store = rig.session(), SettingsFile(file, writer.submit)
    save = app.microphone_saver(store, Microphone(dictation.clock_ns))
    session.parts = replace(session.parts, settings=store, save_microphone=save)
    try:
        read = parse(file.read_text())
        writer.submit(lambda: read, lambda _result: store.live.set(read))  # The Settings page's read, queued first.
        session.choose_microphone("uid-1", "Desk Mic")
    finally:
        writer.close()
    for work in on_main:  # Run the main thread's work in the writer's order.
        work()
    assert session.microphone == ("uid-1", "Desk Mic")


def test_the_saver_writes_settings_toml_and_clears_the_choices_failure(tmp_path: Path) -> None:
    file = tmp_path / "settings.toml"
    file.write_text("# a comment\npill = true\n")
    writer = tomlfile.Writer(lambda work: work())
    microphone = Microphone(dictation.clock_ns, failed={"uid-1"})
    try:
        app.microphone_saver(SettingsFile(file, writer.submit), microphone)("uid-1")
    finally:
        writer.close()
    assert microphone.failed == set()
    assert file.read_text() == '# a comment\npill = true\nmicrophone = "uid-1"\n'


def test_the_grants_seen_on_and_onboarding_are_kept_in_state_json_beside_the_keys_fields(rig: Rig) -> None:
    file = rig.folder / "state.json"
    state.change(file, confirmed_fingerprint="abcd1234")
    session = rig.session()
    session.remember_seen(("accessibility",))
    session.change_onboarding(skipped=(onboarding.SKIPPED_ACCESSIBILITY,))
    session.change_onboarding(done=True)
    now = state.load(file)
    assert (now.onboarding.seen_on, now.confirmed_fingerprint) == (("accessibility",), "abcd1234")
    assert (now.onboarding.done, now.onboarding.skipped) == (True, ("accessibility",))


def test_grants_seen_on_from_two_windows_are_merged_never_replaced(rig: Rig) -> None:
    session = rig.session()
    session.remember_seen(("accessibility",))
    session.remember_seen(("microphone",))
    assert state.load(rig.folder / "state.json").onboarding.seen_on == ("accessibility", "microphone")
    session.remember_seen(("accessibility", "microphone"))
    assert state.load(rig.folder / "state.json").onboarding.seen_on == ("accessibility", "microphone")


def test_a_state_write_on_the_file_writer_that_fails_is_reported_by_type(
    tmp_path: Path, said: Callable[[], list[str]]
) -> None:
    def fails() -> None:
        raise OSError("a message")

    writer = tomlfile.Writer(lambda work: work())
    try:
        app.state_writer(writer)(fails)
    finally:
        writer.close()
    assert said() == ["an error in a window (app.state_write: OSError); it goes on"]
    assert not list(tmp_path.iterdir())


def test_a_saver_that_cannot_write_says_so_by_type_only(tmp_path: Path, said: Callable[[], list[str]]) -> None:
    file = tmp_path / "settings.toml"
    file.write_text("dictation_key = 3\n")  # A file that does not load is never changed.
    writer = tomlfile.Writer(lambda work: work())
    try:
        app.microphone_saver(SettingsFile(file, writer.submit), Microphone(dictation.clock_ns))("uid-1")
    finally:
        writer.close()
    assert file.read_text() == "dictation_key = 3\n"
    assert said() == ["an error in a window (menu.microphone_write: TomlFileError); it goes on"]


PROGRAM = """
import sys, time
from dataclasses import replace
from pathlib import Path
import AppKit
import numpy as np
from secretarybird import app, cli, dbkey, model_files, startup, state
from secretarybird.macos import runloop
from secretarybird.macos.grants import Grant
from secretarybird.ui.permissions import Read
from tests import support
from tests.support import FakeKeychain
from secretarybird.settings import SettingsFile
from secretarybird.stamp import Mode
from secretarybird.standins import STAMP, MemoryClipboard, stand_ins

folder, case = Path(sys.argv[1]), sys.argv[2]
KEYCHAIN = FakeKeychain(folder / "keychain.json", items={dbkey.KEY_ACCOUNT: support.TEST_KEY.hex()})
model_files.folder = lambda: folder / "no model"  # never the real Application Support
runloop.QUIT_LIMIT_S = float(sys.argv[3])
QUIT_AFTER = {"quit": "recording", "quit-stuck": "transcribing"}  # the line after which the app is quit
seen = set()

def say(line):
    seen.add(line)
    print(line, flush=True)

def transcribe(_samples):
    say("transcribing")
    if case == "quit-stuck":
        time.sleep(30)  # stuck in C code: the stop cannot reach it
    return "Hello there."

def begin(settings, model, session):
    out, _, keys, mic, _ = stand_ins(np.full(16_000 * 120, 0.1, dtype=np.float32), transcribe)

    def next_key(timeout_s):  # the stand-in keys, at a fifth of real time
        session.interrupts.sleep(timeout_s / 5)
        return keys.next(timeout_s)

    def open_mic(indicator):
        recording = mic.open(indicator)
        say("recording")
        return recording

    shield, check = session.interrupts.shield, session.interrupts.check
    out = replace(out, next_key=next_key, open_mic=open_mic, shield=shield, check_stop=check)
    keys.press(0.5, 60.0 if case == "quit" else 1.0)
    return app.Running(out, lambda: say("tap and pill closed"), lambda: None)

def quit_when_seen(timer):
    if QUIT_AFTER.get(case) in seen:
        timer.invalidate()
        AppKit.NSApp().terminate_(None)  # as Cmd-Q, the Dock or the menu bar's Quit

class Window:
    status = banner = None

    def show(self, name=None, *, activate=True):
        say(f"window {name}")

    def show_automatically(self, name):
        say(f"window {name}: {self.status}: {self.banner.cause}")

    def set_status(self, status, detail=""):
        self.status = status

    def hide_banner(self):
        self.banner = None

    def show_banner(self, banner):
        self.banner = banner

    def remake(self, *names):
        pass

reads = {grant: Read.ON for grant in Grant}
if case == "grant":
    reads[Grant.INPUT_MONITORING] = Read.OFF
done = state.Onboarding(done=True)  # the user's Mac: onboarding done, the key confirmed
state.change(folder / "state.json", confirmed_fingerprint=dbkey.fingerprint(support.TEST_KEY), onboarding=done)
if not (folder / "settings.toml").exists():
    (folder / "settings.toml").write_text("pill = false\\n")
session = None
parts = app.Parts(
    responsible_app=lambda: "Stand-in",
    read_grants=lambda: dict(reads),
    microphone=lambda: True,
    take_lock=lambda: startup.take_lock(folder, Mode.APP),
    open_history=lambda: dbkey.start(folder, KEYCHAIN, app=True),
    restore=lambda typed: dbkey.restore(folder, KEYCHAIN, typed),
    folder=folder,
    state_file=folder / "state.json",
    load_model=startup.load_model if case == "model" else lambda _s, _hang: "the model",
    read_stamp=lambda _s: STAMP,
    begin=begin,
    on_main=runloop.on_main_queue,
    hide=lambda: say("hidden"),
    quit_later=runloop.quit_later,
    relaunch=lambda: "relaunch refused: a test",
    desktop=MemoryClipboard().desktop(),
    settings=SettingsFile(folder / "settings.toml", support.QueueWriter().submit),
)
session = app.Session(parts)
session.window = Window()
AppKit.NSApplication.sharedApplication().setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)  # a test
AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.05, True, quit_when_seen)
say("start")
say(f"exit {app.run_app(session)}")  # a signal's stop; a quit ends inside the loop, with no line
"""

STAY_UP_S = 1.0  # A failed start is still running this long after its window line.
START_LIMIT_S = 20.0  # Importing MLX for the model case takes a few seconds. This long means it hung.


def launch(folder: Path, case: str, quit_limit_s: float = runloop.QUIT_LIMIT_S) -> subprocess.Popen[str]:
    child = subprocess.Popen(
        [sys.executable, "-c", PROGRAM, str(folder), case, str(quit_limit_s)],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "HF_HUB_CACHE": str(folder / "empty-cache"), "HF_HUB_OFFLINE": "1"},
    )
    CHILDREN.append(child)
    assert child.stdout is not None
    assert child.stdout.readline() == "start\n"
    return child


def read_until(child: subprocess.Popen[str], prefix: str) -> list[str]:
    assert child.stdout is not None
    seen = []
    while not (line := child.stdout.readline()).startswith(prefix):
        assert line, f"the app ended before a line starting {prefix!r}: {seen}"
        seen.append(line)
    return [*seen, line]


CHILDREN: list[subprocess.Popen[str]] = []


@pytest.fixture(autouse=True)
def end_children() -> Iterator[None]:
    yield
    while CHILDREN:
        child = CHILDREN.pop()
        if child.poll() is None:
            child.kill()
            child.wait()


@pytest.mark.parametrize(
    ("case", "line"),
    [
        ("grant", "Input Monitoring is not granted to Stand-in, so the key cannot be heard."),
        ("settings", "settings: "),
        ("lock", "secretarybird is running in a terminal on "),
        ("model", "the model could not be loaded: mlx-community/parakeet-tdt-0.6b-v2 at revision 8ae1553 is not on"),
    ],
)
def test_a_failed_start_shows_its_line_in_the_window_and_stays_up_until_a_signal(
    tmp_path: Path, case: str, line: str
) -> None:
    if case == "settings":
        (tmp_path / "settings.toml").write_text("dictation_key = 'piano'\n")
    held = startup.take_lock(tmp_path, Mode.TERMINAL) if case == "lock" else None
    page = PERMISSIONS if case == "grant" else SETTINGS
    try:
        child = launch(tmp_path, case)
        shown = read_until(child, "window ")[-1]
        assert shown.startswith(f"window {page.name}: {Status.NOT_RUNNING}: {line}")
        time.sleep(STAY_UP_S)
        assert child.poll() is None
        child.send_signal(signal.SIGTERM)
        rest = child.communicate(timeout=WAIT_S)[0]
    finally:
        if held is not None:
            held.close()
    assert rest.splitlines()[-1] == "exit 0"
    assert "hidden" not in rest
    assert child.returncode == 0


def test_a_quit_mid_dictation_saves_the_record_and_ends_within_the_limit(tmp_path: Path) -> None:
    child = launch(tmp_path, "quit")
    started = time.monotonic()
    said = read_until(child, "recording")
    assert "hidden\n" in said  # With every grant, the app is hidden once, when ready.
    rest = child.communicate(timeout=runloop.QUIT_LIMIT_S + WAIT_S)[0].splitlines()
    assert time.monotonic() - started < runloop.QUIT_LIMIT_S
    assert child.returncode == 0  # AppKit exits after the reply.
    assert rest[0].startswith("failed: stopped by Ctrl-C, the terminal closing or the app quitting  [")
    assert rest[1] == "tap and pill closed"
    assert rest[2].startswith("0 dictations; ")  # As in the terminal, a stopped dictation is logged but not counted.
    assert len(rest) == 3  # There is no "exit" line, because the quit ended the process inside the run loop.
    [entry] = records(tmp_path)
    assert support.audio_in(tmp_path, str(entry["id"])) is not None


def test_a_quit_whose_stop_cannot_finish_is_cut_off_at_the_limit_with_the_dictation_logged(tmp_path: Path) -> None:
    limit_s = 1.0
    child = launch(tmp_path, "quit-stuck", limit_s)
    read_until(child, "transcribing")
    started = time.monotonic()
    rest = child.communicate(timeout=limit_s + WAIT_S)[0].splitlines()
    assert limit_s <= time.monotonic() - started + QUIT_SLACK_S < limit_s + WAIT_S
    assert child.returncode == 0
    assert rest[0] == "tap and pill closed"
    assert rest[1].startswith("0 dictations; ")
    assert len(rest) == 2
    [entry] = records(tmp_path)
    assert entry["outcome"] == "failed"
    assert entry["reason"] == f"the app quit before this dictation finished, after {limit_s:.0f} s"
    assert (entry["mode"], entry["version"]) == ("terminal", {"commit": "0" * 40, "dirty": False, "app": None})
    assert support.audio_in(tmp_path, str(entry["id"])) is not None  # Its FLAC was kept before the model ran.


QUIT_SLACK_S = 0.1  # The quit timer's first tick may come a poll after the line is read.


@dataclass
class Window:
    model: object
    shown: bool = True
    closed: Callable[[], None] = lambda: None

    def show(self) -> None:
        self.shown = True

    def close(self) -> None:
        self.shown = False
        self.closed()


def with_windows(rig: Rig, **parts: object) -> tuple[app.Session, list[Window]]:
    windows: list[Window] = []

    def window(model: object, closed: Callable[[], None] = lambda: None) -> Window:
        windows.append(Window(model, closed=closed))
        return windows[-1]

    session = rig.session()
    session.parts = replace(session.parts, recovery_window=window, restore_window=window, **parts)
    return session, windows


def test_a_first_run_shows_the_recovery_window_and_presses_wait_until_it_closes(rig: Rig) -> None:
    rig.onboarded = False
    session, windows = with_windows(rig)
    session.prepare()
    rig.screen.run_main()
    try:
        [window] = windows
        assert isinstance(window.model, recovery.RecoveryModel)
        assert window.model.key == support.TEST_KEY
        assert session.started is not None
        assert session.started.outcome is dbkey.Outcome.FIRST_RUN
        assert not session.recent_unread  # The new history is empty, which is not a failed read.
        assert session.gated()
        window.close()
        assert not session.gated()
        window.model.actions.confirmed(dbkey.fingerprint(support.TEST_KEY))
        assert state.load(rig.folder / "state.json").confirmed_fingerprint == dbkey.fingerprint(support.TEST_KEY)
    finally:
        session.interrupts.stop()


def test_a_confirmed_key_shows_no_window_and_a_later_start_never_gates(rig: Rig) -> None:
    state.change(rig.folder / "state.json", confirmed_fingerprint=dbkey.fingerprint(support.TEST_KEY))
    session, windows = with_windows(rig)
    session.prepare()
    rig.screen.run_main()
    session.interrupts.stop()
    assert windows == []
    assert not session.gated()


def test_no_working_key_asks_for_the_recovery_key_and_the_start_goes_on_once_given(rig: Rig) -> None:
    support.history_in(rig.folder)
    rig.keychain = FakeKeychain()  # The Keychain lost the key.
    session, windows = with_windows(rig)
    session.prepare()
    rig.screen.run_main()
    [window] = windows
    assert isinstance(window.model, recovery.RestoreModel)
    assert rig.screen.window.status is Status.RECOVERY
    assert session.loop is None
    window.model.submit(support.TEST_KEY.recovery())
    assert rig.keychain.value(KEY_ACCOUNT) == support.TEST_KEY.hex()
    assert not window.shown
    wait_for(lambda: bool(rig.screen.queued))
    wait_for(lambda: (rig.screen.run_main(), session.phase is app.Phase.READY)[1])
    session.interrupts.stop()
    assert state.load(rig.folder / "state.json").confirmed_fingerprint == dbkey.fingerprint(support.TEST_KEY)
    assert session.started is not None
    # Settings' "in use since" is set, because the restore wrote the key just now.
    assert session.started.since is not None


@pytest.mark.parametrize("confirmed", [False, True])
def test_start_over_with_no_recovery_key_sets_the_history_aside_and_starts_empty(rig: Rig, *, confirmed: bool) -> None:
    support.history_in(rig.folder)
    rig.keychain = FakeKeychain()  # The Keychain lost the key, and so did the user.
    session, windows = with_windows(rig, confirm=lambda _alert: confirmed)
    session.prepare()
    rig.screen.run_main()
    [window] = windows
    assert isinstance(window.model, recovery.RestoreModel)
    assert window.model.actions.start_over() == ""
    if not confirmed:
        assert window.shown
        assert store.db_path(rig.folder).exists()
        session.interrupts.stop()
        return
    assert not window.shown
    [aside] = rig.folder.glob("set aside *")
    store.probe(aside, support.TEST_KEY)  # The old history is whole and opens with its own key.
    wait_for(lambda: (rig.screen.run_main(), session.phase is app.Phase.READY)[1])
    session.interrupts.stop()
    assert session.started is not None
    assert session.started.outcome is dbkey.Outcome.FIRST_RUN
    assert session.started.key is not None
    assert session.started.key != support.TEST_KEY
    assert store.db_path(rig.folder).exists()


def test_show_recovery_key_asks_first_and_shows_the_key_only_when_the_user_passed(rig: Rig) -> None:
    answers = [Asked.DENIED, Asked.PASSED, Asked.UNAVAILABLE]
    session, windows = with_windows(
        rig, authenticate=lambda _reason, answer: answer(answers.pop(0)), confirm=lambda _alert: True
    )
    session.started = dbkey.Started(dbkey.Outcome.OPEN, support.TEST_KEY)
    logged = support.Logged()
    session.show_recovery_key()
    assert windows == []
    session.show_recovery_key()
    assert len(windows) == 1
    windows[0].close()
    session.show_recovery_key()  # With no Touch ID and no password, a plain alert shows.
    assert len(windows) == 2
    assert [f["result"] for _l, e, f in logged.lines if e == "dbkey.shown"] == ["denied", "passed", "passed"]


@dataclass
class OnboardingShown:
    """Stand in for the onboarding window. `close` is Later."""

    flow: onboarding.Flow
    closed: Callable[[], None]
    redraws: int = 0
    fronts: int = 0

    def redraw(self) -> None:
        self.redraws += 1

    def front(self) -> None:
        self.fronts += 1

    def close(self) -> None:
        self.flow.later()
        self.closed()


def with_onboarding(rig: Rig) -> tuple[app.Session, list[Window], list[OnboardingShown]]:
    shown: list[OnboardingShown] = []

    def onboarding_window(flow: onboarding.Flow, closed: Callable[[], None]) -> OnboardingShown:
        shown.append(OnboardingShown(flow, closed))
        return shown[-1]

    session, windows = with_windows(rig, onboarding_window=onboarding_window)
    return session, windows, shown


ALL_OFF = dict.fromkeys(Grant, Read.OFF)


def test_a_first_run_shows_the_recovery_key_then_each_missing_grant_and_stops_before_the_model(
    rig: Rig,
) -> None:
    rig.onboarded, rig.reads = False, dict(ALL_OFF)
    session, windows, shown = with_onboarding(rig)
    session.prepare()
    rig.screen.run_main()
    window = rig.screen.window
    assert session.phase is app.Phase.STOPPED
    assert window.banner is not None
    assert window.banner.cause == "Input Monitoring is not granted to Stand-in, so the key cannot be heard."
    assert window.opened == []  # Onboarding shows that grant, so the main window stays shut.
    assert (session.loop, rig.screen.hidden) == (None, 0)
    assert session.off_at_start == set(ROWS)
    [key_window] = windows
    assert isinstance(key_window.model, recovery.RecoveryModel)
    assert key_window.model.progress == "1 of 6"
    assert session.gated()
    assert shown == []  # The grants wait for the recovery key.
    key_window.close()  # Later, or confirmed.
    [first] = shown
    assert first.flow.screens == (
        Screen.RECOVERY,
        Screen.MICROPHONE,
        Screen.ACCESSIBILITY,
        Screen.INPUT_MONITORING,
        Screen.RELAUNCH,
        Screen.TRY_IT,
    )
    assert first.flow.screen is Screen.MICROPHONE
    assert first.flow.grants.off_at_start == frozenset(ROWS)
    first.close()  # Later.
    session.reopen()  # A Dock click brings the screen back, not History.
    assert len(shown) == 2
    assert (shown[1].flow, shown[1].flow.screen, window.opened) == (first.flow, Screen.MICROPHONE, [])
    session.set_up(Grant.INPUT_MONITORING)  # Set Up while the window shows brings it to the front.
    assert (len(shown), shown[1].fronts) == (2, 1)
    session.interrupts.stop()


def test_try_it_completes_on_a_pasted_dictation_and_keeps_it_done(rig: Rig) -> None:
    rig.onboarded = False
    session, windows, shown = with_onboarding(rig)
    session.prepare()
    rig.screen.run_main()
    try:
        [key_window] = windows
        key_window.close()
        [practice] = shown
        assert practice.flow.screens == (Screen.RECOVERY, Screen.TRY_IT)
        assert practice.flow.ready()  # The loop runs.
        dictate_once(rig, session)
        rig.screen.run_main()
        assert practice.flow.pasted
        assert practice.redraws >= 2  # The recording, then the outcome.
        assert state.load(rig.folder / "state.json").onboarding.done
    finally:
        stop(session)


def test_after_a_skip_a_missing_grant_opens_nothing_by_itself(rig: Rig) -> None:
    state.change(
        rig.folder / "state.json",
        confirmed_fingerprint=dbkey.fingerprint(support.TEST_KEY),
        onboarding=state.Onboarding(done=True, skipped=(onboarding.SKIPPED_ACCESSIBILITY,)),
    )
    rig.reads[Grant.ACCESSIBILITY] = Read.OFF
    session = rig.start()
    try:
        assert session.opening == onboarding.Opening(onboarding.Opens.NOTHING)
        assert (rig.screen.window.opened, rig.screen.hidden) == ([], 1)
    finally:
        stop(session)


def test_permissions_set_up_runs_that_grants_screen_then_the_relaunch_for_input_monitoring(rig: Rig) -> None:
    session, _windows, shown = with_onboarding(rig)
    session.reads = dict(ALL_OFF)
    session.set_up(Grant.ACCESSIBILITY)
    session.onboarding = None
    session.off_at_start.add(Grant.INPUT_MONITORING)
    session.set_up(Grant.INPUT_MONITORING)
    assert [s.flow.screens for s in shown] == [
        (Screen.ACCESSIBILITY,),
        (Screen.INPUT_MONITORING, Screen.RELAUNCH),
    ]


@pytest.mark.parametrize("onboarded", [True, False])
@pytest.mark.parametrize(
    "reads",
    [dict(zip(ROWS, on, strict=True)) for on in itertools.product((Read.ON, Read.OFF), repeat=3)],
    ids=lambda reads: "-".join(f"{g.name.lower()}={r}" for g, r in reads.items()),
)
def test_the_session_opens_what_the_start_rule_says(rig: Rig, reads: dict[Grant, Read], *, onboarded: bool) -> None:
    rig.onboarded, rig.reads = onboarded, dict(reads)
    session, windows, shown = with_onboarding(rig)
    session.prepare()
    rig.screen.run_main()
    try:
        opening = session.opening
        assert opening is not None
        window = rig.screen.window
        assert (session.phase is app.Phase.STOPPED) is opening.stops
        if opening.opens is onboarding.Opens.ONBOARDING:
            assert window.opened == []
            assert bool(windows) is (opening.screens[0] is Screen.RECOVERY)
            assert bool(shown) is (opening.screens[0] is not Screen.RECOVERY)
            assert rig.screen.hidden == 0
        elif opening.opens is onboarding.Opens.PERMISSIONS:
            assert window.opened == [f"auto {PERMISSIONS.name}"]
            assert (windows, shown, rig.screen.hidden) == ([], [], 0)
        else:
            assert opening.opens is onboarding.Opens.NOTHING
            assert (window.opened, windows, shown, rig.screen.hidden) == ([], [], [], 1)
    finally:
        stop(session)


def test_an_older_state_file_that_asked_for_a_new_key_opens_with_the_same_key_every_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    support.history_in(tmp_path)
    stand_in = FakeKeychain(items={KEY_ACCOUNT: support.TEST_KEY.hex()})
    file = tmp_path / "state.json"
    file.write_text(json.dumps({"rotate_key": True, "paused": True}))
    monkeypatch.setattr(state, "DEFAULT_FILE", file)
    monkeypatch.setattr(store, "DATA_FOLDER", tmp_path)
    monkeypatch.setattr(app, "keychain", stand_in)
    assert state.load(file) == state.State(paused=True)  # The unknown key is ignored.
    for _ in range(2):
        started = app.open_history()
        assert (started.outcome, started.key, started.changed) == (dbkey.Outcome.OPEN, support.TEST_KEY, False)
    assert stand_in.writes == 0
    assert stand_in.value(KEY_ACCOUNT) == support.TEST_KEY.hex()


def test_the_terminal_takes_the_lock_before_it_reads_the_keychain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand_in = FakeKeychain(items={KEY_ACCOUNT: support.TEST_KEY.hex()})
    monkeypatch.setattr(store, "DATA_FOLDER", tmp_path)
    monkeypatch.setattr(cli, "keychain", stand_in)
    held = startup.take_lock(tmp_path, Mode.APP)
    try:
        assert cli.dictate_command(Settings(pill=False)) == startup.EXIT_SETUP
    finally:
        held.close()
    assert stand_in.calls == []


def test_the_terminal_without_the_model_says_so_and_lets_the_lock_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    support.history_in(tmp_path).close()
    monkeypatch.setattr(store, "DATA_FOLDER", tmp_path)
    monkeypatch.setattr(state, "DEFAULT_FILE", tmp_path / "state.json")
    monkeypatch.setattr(cli, "keychain", FakeKeychain(items={KEY_ACCOUNT: support.TEST_KEY.hex()}))
    monkeypatch.setattr(startup, "check_grants", lambda _app: [])

    def no_model(_settings: Settings, _on_hang: Callable[[], None]) -> engine.Engine:
        raise ModelError("get it with hf download")

    monkeypatch.setattr(startup, "load_model", no_model)
    logged = support.Logged()
    assert cli.dictate_command(Settings(pill=False)) == startup.EXIT_SETUP
    stops = [f for _l, e, f in logged.lines if e == "setup.stopped"]
    assert stops == [{"step": startup.Step.MODEL, "lines": ["get it with hf download"]}]
    startup.take_lock(tmp_path, Mode.TERMINAL).close()  # The lock was released.


def test_the_terminal_opens_the_history_read_only_and_names_an_unsaved_recovery_key(tmp_path: Path) -> None:
    keychain = FakeKeychain(items={KEY_ACCOUNT: support.TEST_KEY.hex()})
    with pytest.raises(startup.SetupError) as raised:
        startup.open_history(tmp_path, keychain, tmp_path / "state.json")
    assert raised.value.step is startup.Step.STORE
    assert raised.value.lines == (dbkey.OPEN_THE_APP_ONCE,)
    support.history_in(tmp_path)
    logged = support.Logged()
    saver = startup.open_history(tmp_path, keychain, tmp_path / "state.json")
    assert saver.key == support.TEST_KEY
    assert ("warning", "dbkey.unconfirmed", {}) in logged.lines
    assert keychain.writes == 0


def test_a_late_quit_whose_save_cannot_get_its_turn_logs_it_and_still_quits(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "SAVE_WAIT_S", 0.05)
    session = rig.session()
    session.saver = store.Saver(rig.folder, support.TEST_KEY)
    session.current = dictation.Entry("late", "", text="the late text")
    session.saver._lock.acquire()
    logged = support.Logged()
    started = time.monotonic()
    try:
        session.wind_down(late=True)
    finally:
        session.saver._lock.release()
    assert time.monotonic() - started < 1.0
    failed = [f for _l, e, f in logged.lines if e == "history.write_failed"]
    assert failed == [{"dictation": "late", "error_type": "TimeoutError", "error_name": "TimeoutError"}]
    assert "the late text" not in repr(logged.lines)


MAIN = """
import os, signal, sys, threading
from pathlib import Path
from secretarybird import app, dbkey, settings, state, store
from secretarybird.macos.grants import Grant
from secretarybird.ui import menubar
from secretarybird.ui.permissions import Read
from tests import support
from tests.support import FakeKeychain

folder = Path(sys.argv[1])
store.DATA_FOLDER, state.DEFAULT_FILE = folder, folder / "state.json"  # the window's Permissions page reads it
settings.DEFAULT_FILE = folder / "settings.toml"  # may be missing, as on a first run
reads = {Grant.MICROPHONE: Read.ON, Grant.ACCESSIBILITY: Read.ON, Grant.INPUT_MONITORING: Read.OFF}
app.read_grants = lambda: dict(reads)  # the start stops at Input Monitoring: no model, no tap
keychain = FakeKeychain(items={dbkey.KEY_ACCOUNT: support.TEST_KEY.hex()})  # never the login Keychain
app.open_history = lambda: dbkey.start(folder, keychain, app=True)
done = state.Onboarding(done=True)  # onboarding done and the key confirmed: only the main window
state.change(state.DEFAULT_FILE, confirmed_fingerprint=dbkey.fingerprint(support.TEST_KEY), onboarding=done)
shown = menubar.MenuBar.refresh

def refresh(self):
    shown(self)
    self.menu.rebuild()  # as when the user opens it
    print("menu |", " | ".join(item.title for item in self.menu.items if not item.separator), flush=True)

menubar.MenuBar.refresh = refresh
threading.Timer(2.0, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
print("exit", app.main(settings.DEFAULT_FILE), flush=True)
"""


@support.screen
def test_the_real_app_puts_its_menu_bar_up_registers_its_hot_keys_and_winds_them_down(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-c", MAIN, str(tmp_path)], capture_output=True, text=True, timeout=30, check=True
    )
    lines = done.stdout.splitlines()
    menu = [line for line in lines if line.startswith("menu |")]
    choices = " | Paste Last Dictation | Copy Last Dictation | Recent Dictations | Microphone | Pause Dictation"
    choices += " | Open Secretarybird | Settings… | Quit Secretarybird"
    assert menu[0] == "menu | Loading the speech model…" + choices  # Made at launch, before the setup thread.
    assert menu[-1] == "menu | Not running. Open Secretarybird to see why." + choices
    assert lines[-1] == "exit 0"
    assert not [line for line in lines if line.startswith(("an error", "an uncaught"))]
    assert not (tmp_path / "settings.toml").exists()  # Nothing was chosen, so nothing was written.


def test_a_missing_system_audio_grant_is_noted_only_while_pausing_media_is_on(rig: Rig) -> None:
    rig.reads[Grant.SYSTEM_AUDIO] = Read.OFF
    session = rig.start()
    try:
        assert Grant.SYSTEM_AUDIO not in session.off_at_start
    finally:
        stop(session)


def test_a_missing_system_audio_grant_is_noted_when_pausing_media_is_on(rig: Rig) -> None:
    (rig.folder / "settings.toml").write_text('pill = false\npause_media = "fade"\n')
    rig.reads[Grant.SYSTEM_AUDIO] = Read.OFF
    session = rig.start()
    try:
        assert session.off_at_start == {Grant.SYSTEM_AUDIO}
    finally:
        stop(session)
