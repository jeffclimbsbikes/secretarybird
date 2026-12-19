from __future__ import annotations

import ctypes
import os
import stat
import subprocess
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import AppKit
import objc
import pytest
import Quartz

from secretarybird import keys
from secretarybird.keys import FLAGS_CHANGED, KEY_DOWN
from secretarybird.macos import desktop, grants, memory, runloop
from tests import support

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class Quit:
    """Stand in for what `quit_later` uses: a clock, a timer ticked by hand, and the reply. Record what happened."""

    def __init__(self) -> None:
        self.now = 0.0
        self.done = False
        self.ticks: list[Callable[[], bool]] = []
        self.intervals: list[float] = []
        self.happened: list[str] = []

    def repeat(self, interval_s: float, tick: Callable[[], bool]) -> None:
        self.intervals.append(interval_s)
        self.ticks.append(tick)

    def cleanup(self, late: bool) -> None:
        self.happened.append(f"cleanup late={late}")

    def reply(self) -> None:
        self.happened.append("reply")

    def start(self, cleanup: Callable[[bool], None] | None = None) -> int:
        return runloop.quit_later(
            lambda: self.done, cleanup or self.cleanup, clock=lambda: self.now, repeat=self.repeat, reply=self.reply
        )

    def tick(self) -> bool:
        (tick,) = self.ticks
        return tick()


def test_the_quit_waits_for_the_stop_then_cleans_up_and_only_then_replies() -> None:
    quit_ = Quit()
    assert quit_.start() == AppKit.NSTerminateLater
    assert quit_.intervals == [runloop.QUIT_POLL_S]
    assert quit_.tick() is False  # The stop has not finished.
    quit_.now = runloop.QUIT_LIMIT_S / 2
    assert quit_.tick() is False
    assert quit_.happened == []
    quit_.done = True
    assert quit_.tick() is True
    assert quit_.happened == ["cleanup late=False", "reply"]


def test_a_stop_that_does_not_finish_is_cut_off_at_the_limit() -> None:
    quit_ = Quit()
    quit_.start()
    quit_.now = runloop.QUIT_LIMIT_S - 0.01
    assert quit_.tick() is False
    quit_.now = runloop.QUIT_LIMIT_S
    assert quit_.tick() is True
    assert quit_.happened == ["cleanup late=True", "reply"]


def test_a_cleanup_that_raises_is_logged_and_the_reply_still_comes(capsys: pytest.CaptureFixture[str]) -> None:
    quit_ = Quit()

    def broken(_late: bool) -> None:
        quit_.happened.append("cleanup")
        raise RuntimeError("the summary failed")

    quit_.start(broken)
    quit_.done = True
    assert quit_.tick() is True
    assert quit_.happened == ["cleanup", "reply"]
    out = capsys.readouterr().out
    # The line never includes the error's message.
    assert out == "the clean-up before the quit failed (RuntimeError); the app quits anyway\n"


def test_the_reply_comes_once_even_if_the_timer_fires_again() -> None:
    quit_ = Quit()
    quit_.start()
    quit_.done = True
    assert quit_.tick() is True
    assert quit_.tick() is True
    assert quit_.happened == ["cleanup late=False", "reply"]


PROMPT = "AXTrustedCheckOptionPrompt"


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Replace the grant calls and URL opening with stand-ins that record each call."""
    made: list[tuple[str, Any]] = []

    def record(name: str, answer: object) -> Any:
        return lambda *args: (made.append((name, args)), answer)[1]

    workspace = SimpleNamespace(openURL_=record("openURL_", True))
    monkeypatch.setattr(
        grants,
        "AppKit",
        SimpleNamespace(
            NSURL=SimpleNamespace(URLWithString_=lambda url: f"NSURL {url}"),
            NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace),
        ),
    )
    monkeypatch.setattr(
        grants,
        "ApplicationServices",
        SimpleNamespace(
            kAXTrustedCheckOptionPrompt=PROMPT, AXIsProcessTrustedWithOptions=record("AXIsProcessTrustedWithOptions", 0)
        ),
    )
    monkeypatch.setattr(
        grants, "Quartz", SimpleNamespace(CGRequestListenEventAccess=record("CGRequestListenEventAccess", 1))
    )
    return made


def test_each_grant_opens_its_own_privacy_pane(calls: list[tuple[str, Any]]) -> None:
    for grant in grants.Grant:
        assert grants.open_settings(grant) is True
    base = "NSURL x-apple.systempreferences:com.apple.preference.security?Privacy_"
    assert calls == [
        ("openURL_", (base + "Microphone",)),
        ("openURL_", (base + "Accessibility",)),
        ("openURL_", (base + "ListenEvent",)),
    ]


def test_accessibility_is_asked_for_with_the_prompt_option_and_its_pane_opens_while_it_is_off(
    calls: list[tuple[str, Any]],
) -> None:
    assert grants.request_accessibility() is False  # Not trusted until the user turns the switch on.
    assert calls == [
        ("AXIsProcessTrustedWithOptions", ({PROMPT: True},)),
        ("openURL_", (f"NSURL {grants.settings_url(grants.Grant.ACCESSIBILITY)}",)),
    ]


def test_input_monitoring_is_asked_for_with_the_listen_request(calls: list[tuple[str, Any]]) -> None:
    assert grants.request_input_monitoring() is True  # Granted, so no pane opens.
    assert calls == [("CGRequestListenEventAccess", ())]


def test_input_monitoring_refused_opens_its_pane(calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grants.Quartz, "CGRequestListenEventAccess", lambda: (calls.append(("listen", ())), 0)[1])
    assert grants.request_input_monitoring() is False
    assert calls == [("listen", ()), ("openURL_", (f"NSURL {grants.settings_url(grants.Grant.INPUT_MONITORING)}",))]


def test_accessibility_already_trusted_opens_nothing(
    calls: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grants.ApplicationServices, "AXIsProcessTrustedWithOptions", lambda _options: 1)
    assert grants.request_accessibility() is True
    assert calls == []


class Device:
    """A stand-in AVCaptureDevice that keeps the completion handler."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.handler: Callable[[bool], None] | None = None

    def requestAccessForMediaType_completionHandler_(self, media: str, handler: Callable[[bool], None]) -> None:
        self.asked.append(media)
        self.handler = handler


class MicRequest:
    """Stand in for what `request_microphone` uses."""

    def __init__(self, access: Access | None) -> None:
        self.access = access
        self.device: Device | None = Device()
        self.queued: list[Callable[[], None]] = []
        self.answers: list[bool] = []
        self.panes: list[grants.Grant] = []

    def request(self) -> bool:
        return grants.request_microphone(
            access=lambda: self.access,
            device=lambda: self.device,
            on_main=self.queued.append,
            answered=self.answers.append,
            settings=self.panes.append,
        )


Access = grants.MicrophoneAccess


def test_the_microphone_not_asked_yet_is_requested_and_the_answer_reaches_the_main_thread() -> None:
    mic = MicRequest(Access.NOT_ASKED)
    assert mic.request() is False  # The answer comes later, to the handler.
    assert mic.device is not None
    assert mic.device.asked == [grants.AUDIO_MEDIA]
    assert mic.panes == []
    handler = mic.device.handler
    assert handler is not None
    handler(True)  # Pass AVFoundation's BOOL, as AVFoundation would on a thread of its own.
    assert mic.answers == []  # Nothing runs on the handler's thread.
    (work,) = mic.queued
    work()  # Run it as the main queue would.
    assert mic.answers == [True]


def test_a_microphone_status_that_cannot_be_read_is_requested_too() -> None:
    mic = MicRequest(None)
    assert mic.request() is False
    assert mic.device is not None
    assert mic.device.asked == [grants.AUDIO_MEDIA]


def test_the_microphone_granted_already_asks_nothing() -> None:
    mic = MicRequest(Access.GRANTED)
    assert mic.request() is True
    assert mic.device is not None
    assert mic.device.asked == []
    assert mic.panes == []


@pytest.mark.parametrize("access", [Access.DENIED, Access.RESTRICTED])
def test_the_microphone_decided_already_opens_its_pane_instead(access: Access) -> None:
    mic = MicRequest(access)
    assert mic.request() is False
    assert mic.device is not None
    assert mic.device.asked == []
    assert mic.panes == [grants.Grant.MICROPHONE]


def test_the_microphone_with_no_avfoundation_opens_its_pane() -> None:
    mic = MicRequest(Access.NOT_ASKED)
    mic.device = None
    assert mic.request() is False
    assert mic.panes == [grants.Grant.MICROPHONE]


def test_a_request_that_raises_opens_the_pane(capsys: pytest.CaptureFixture[str]) -> None:
    def refuse(media: str, handler: Callable[[bool], None]) -> None:
        del media, handler
        raise RuntimeError("no such selector")

    mic = MicRequest(Access.NOT_ASKED)
    assert mic.device is not None
    mic.device.requestAccessForMediaType_completionHandler_ = refuse
    assert mic.request() is False
    assert mic.panes == [grants.Grant.MICROPHONE]
    out = capsys.readouterr().out
    assert "an error in the app (microphone_request)" in out
    assert "no such selector" not in out  # The log gives the type only, never the message.


def test_the_microphone_answer_is_logged(capsys: pytest.CaptureFixture[str]) -> None:
    grants.say_microphone_answer(True)
    grants.say_microphone_answer(False)
    assert capsys.readouterr().out.splitlines() == [
        "microphone: allowed",
        "microphone: not allowed; System Settings > Privacy & Security > Microphone turns it on",
    ]


def test_the_request_selector_resolves_with_its_block_shape_and_is_not_called() -> None:
    device = grants.capture_device()
    assert device is not None
    assert device.respondsToSelector_(grants.REQUEST_ACCESS)
    method = device.pyobjc_classMethods.requestAccessForMediaType_completionHandler_
    block = method.__metadata__()["arguments"][3]  # Only look it up, because calling it would prompt.
    assert block["type"] == b"@?"
    assert block["callable"]["retval"]["type"] == b"v"
    assert [argument["type"] for argument in block["callable"]["arguments"]] == [b"^v", b"Z"]


@pytest.mark.parametrize(
    ("here", "fresh", "answer", "fresh_read"),
    [
        (Access.GRANTED, Access.DENIED, Access.GRANTED, False),  # Granted here is taken as it is.
        # Core Audio's prompt granted access, so the answer here is stale.
        (Access.NOT_ASKED, Access.GRANTED, Access.GRANTED, True),
        (Access.DENIED, Access.NOT_ASKED, Access.NOT_ASKED, True),  # The fresh answer wins.
        (Access.NOT_ASKED, None, Access.NOT_ASKED, True),  # The fresh read failed, so the answer here stands.
        (None, Access.DENIED, Access.DENIED, True),
        (None, None, None, True),
    ],
)
def test_the_microphone_is_read_again_in_a_new_process_unless_it_is_granted_here(
    here: Access | None,
    fresh: Access | None,
    answer: Access | None,
    fresh_read: bool,
) -> None:
    reads: list[str] = []
    found = grants.microphone_access(
        here=lambda: (reads.append("here"), here)[1], fresh=lambda: (reads.append("fresh"), fresh)[1]
    )
    assert found is answer
    assert reads == (["here", "fresh"] if fresh_read else ["here"])


def finished(stdout: str = "", returncode: int = 0) -> Callable[..., subprocess.CompletedProcess[str]]:
    def run(argv: tuple[str, ...], **options: object) -> subprocess.CompletedProcess[str]:
        assert argv == grants.FRESH_READ
        assert options == {"capture_output": True, "text": True, "timeout": grants.FRESH_READ_LIMIT_S, "check": False}
        return subprocess.CompletedProcess(argv, returncode, stdout, "")

    return run


def raises(error: Exception) -> Callable[..., subprocess.CompletedProcess[str]]:
    def run(*_args: object, **_options: object) -> subprocess.CompletedProcess[str]:
        raise error

    return run


def test_the_fresh_read_takes_the_status_the_new_process_prints() -> None:
    assert grants.microphone_access_fresh(finished("3\n")) is Access.GRANTED
    assert grants.microphone_access_fresh(finished("0\n")) is Access.NOT_ASKED


@pytest.mark.parametrize(
    "run",
    [
        finished("", returncode=1),  # osascript failed.
        finished("execution error\n"),
        finished("7\n"),  # A status this module does not know.
        raises(subprocess.TimeoutExpired(grants.FRESH_READ, grants.FRESH_READ_LIMIT_S)),
        raises(FileNotFoundError("/usr/bin/osascript")),
    ],
)
def test_a_fresh_read_that_fails_is_unread(run: Callable[..., subprocess.CompletedProcess[str]]) -> None:
    assert grants.microphone_access_fresh(run) is None


def test_the_microphone_status_is_read_here_and_afresh_without_asking() -> None:
    here = grants.microphone_access_here()  # Read AVCaptureDevice's status only. Nothing is requested.
    assert here in {*Access, None}
    # From a terminal, macOS answers for the terminal app both times.
    assert grants.microphone_access_fresh() in {here, None}


def test_an_unbundled_process_has_no_bundle_id() -> None:
    assert runloop.own_bundle_id() is None  # pytest runs from the environment's bin folder, not from an app.


class Relaunch:
    """Stand in for what `relaunch` uses: a clock, the spawner and a counter in a temporary folder."""

    def __init__(self, folder: Path) -> None:
        self.now = 1_000_000.0
        self.counter = folder / "Secretarybird" / "relaunches"  # Its folder does not exist yet.
        # The name has a space and a quote, which must be quoted for the shell.
        self.app = folder / "Secretary bird's.app"
        self.spawned: list[list[str]] = []

    def __call__(self, app: Path | None = None, *, counted: bool = True) -> str | None:
        app = app or self.app
        clock = lambda: self.now
        return runloop.relaunch(app=app, counter=self.counter, spawn=self.spawned.append, clock=clock, counted=counted)

    def recorded(self) -> list[float]:
        return [float(line) for line in self.counter.read_text().splitlines()]


def test_three_relaunches_in_the_window_are_made_and_a_fourth_is_refused(
    tmp_path: Path, said: Callable[[], list[str]]
) -> None:
    relaunch = Relaunch(tmp_path)
    for n in range(runloop.RELAUNCH_LIMIT):
        relaunch.now += 1.0
        assert relaunch() is None, n
    assert len(relaunch.spawned) == runloop.RELAUNCH_LIMIT
    made = relaunch.recorded()
    assert made == [1_000_001.0, 1_000_002.0, 1_000_003.0]
    relaunch.now += 1.0
    refused = "relaunch refused: 3 relaunches in the last 600 s (limit 3)"
    assert relaunch() == refused  # The hub shows this as its note.
    assert len(relaunch.spawned) == runloop.RELAUNCH_LIMIT  # No waiter was spawned.
    assert relaunch.recorded() == made  # A refused relaunch is not counted.
    assert said()[0] == "relaunching Secretary bird's.app once this process exits (1 of 3 in 600 s)"
    assert said()[-1] == refused


def test_the_top_window_is_the_apps_first_normal_window_front_to_back(monkeypatch: pytest.MonkeyPatch) -> None:
    pid, number, owner, layer = 41, Quartz.kCGWindowNumber, Quartz.kCGWindowOwnerPID, Quartz.kCGWindowLayer
    listed = [
        {owner: 7, layer: 0, number: 1},  # Another app's window is in front.
        {owner: pid, layer: 25, number: 2},  # The app's menu, above its windows.
        {owner: pid, layer: 0, number: 3},
        {owner: pid, layer: 0, number: 4},
    ]
    monkeypatch.setattr(Quartz, "CGWindowListCopyWindowInfo", lambda _options, _relative: listed)
    assert desktop.top_window(pid)[number] == 3
    assert desktop.top_window(99) is None


class Taps:
    """Stand in for Quartz's tap calls and the workspace's notification center. No tap is made."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.refuse = False
        self.made: list[object] = []
        self.invalidated: list[object] = []
        self.masks: list[int] = []
        self.watched: dict[str, Callable[[object], None]] = {}
        self.removed: list[str] = []
        self.callbacks: list[Callable[..., object]] = []
        self.enabled: list[object] = []
        quartz = SimpleNamespace(
            **{name: getattr(Quartz, name) for name in dir(Quartz) if name.startswith("k")},
            CGEventMaskBit=Quartz.CGEventMaskBit,
            CGEventTapCreate=self.create,
            CFMachPortCreateRunLoopSource=lambda _alloc, tap, _order: ("source", tap),
            CFRunLoopGetMain=lambda: "main",
            CFRunLoopAddSource=lambda *_args: None,
            CFRunLoopRemoveSource=lambda *_args: None,
            CGEventTapEnable=self.enable,
            CFMachPortInvalidate=self.invalidate,
            CGEventGetIntegerValueField=Quartz.CGEventGetIntegerValueField,
            CGEventGetFlags=Quartz.CGEventGetFlags,
        )
        center = SimpleNamespace(
            addObserverForName_object_queue_usingBlock_=self.watch, removeObserver_=self.removed.append
        )
        workspace = SimpleNamespace(notificationCenter=lambda: center)
        appkit = SimpleNamespace(
            NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace),
            NSOperationQueue=SimpleNamespace(mainQueue=lambda: "main queue"),
        )
        monkeypatch.setattr(desktop, "Quartz", quartz)
        monkeypatch.setattr(desktop, "AppKit", appkit)

    def create(
        self, _where: int, _place: int, option: int, mask: int, callback: Callable[..., object], _refcon: object
    ) -> object:
        assert option == Quartz.kCGEventTapOptionListenOnly
        self.masks.append(mask)
        self.callbacks.append(callback)
        if self.refuse:
            return None
        self.made.append(tap := f"tap {len(self.made)}")
        return tap

    def alive(self, tap: object) -> None:
        assert tap is not None and tap not in self.invalidated

    def enable(self, tap: object, on: bool) -> None:
        self.alive(tap)
        self.enabled.append((tap, on))

    def invalidate(self, tap: object) -> None:
        self.alive(tap)
        self.invalidated.append(tap)

    def watch(self, name: str, _object: object, queue: str, block: Callable[[object], None]) -> str:
        assert queue == "main queue"
        self.watched[name] = block
        return name


def test_the_tap_is_made_again_after_a_wake_and_a_user_switch_and_stops_once(monkeypatch: pytest.MonkeyPatch) -> None:
    taps = Taps(monkeypatch)
    tap = desktop.KeyTap(lambda *_event: None, Retries())
    assert tap.start()
    assert taps.masks == [Quartz.CGEventMaskBit(KEY_DOWN) | Quartz.CGEventMaskBit(FLAGS_CHANGED)]
    assert set(taps.watched) == {
        AppKit.NSWorkspaceDidWakeNotification,
        AppKit.NSWorkspaceSessionDidBecomeActiveNotification,
    }
    for rebuild in taps.watched.values():
        rebuild(None)
    assert taps.made == ["tap 0", "tap 1", "tap 2"]
    assert taps.invalidated == ["tap 0", "tap 1"]
    tap.stop()
    tap.stop()
    assert taps.invalidated == ["tap 0", "tap 1", "tap 2"]
    assert sorted(taps.removed) == sorted(taps.watched)


class Retries:
    """Fake `timers.after`. The test fires each retry by hand."""

    def __init__(self) -> None:
        self.waits: list[float] = []
        self.pending: list[Callable[[], None]] = []
        self.cancelled = 0

    def __call__(self, delay_s: float, work: Callable[[], None]) -> object:
        self.waits.append(delay_s)
        self.pending.append(work)
        return SimpleNamespace(cancel=self.cancel)

    def cancel(self) -> None:
        self.cancelled += 1
        self.pending.clear()

    def fire(self) -> None:
        self.pending.pop()()


def refused_tap(monkeypatch: pytest.MonkeyPatch) -> tuple[Taps, desktop.KeyTap, Retries, list[bool]]:
    taps, retries = Taps(monkeypatch), Retries()
    heard: list[bool] = []
    tap = desktop.KeyTap(lambda *_event: None, retries, heard.append)
    assert tap.start()
    taps.refuse = True
    taps.watched[AppKit.NSWorkspaceDidWakeNotification](None)
    return taps, tap, retries, heard


def test_a_tap_refused_after_a_wake_is_tried_again_a_few_times_then_says_the_key_is_not_heard(
    monkeypatch: pytest.MonkeyPatch, said: Callable[[], list[str]]
) -> None:
    taps, tap, retries, heard = refused_tap(monkeypatch)
    while retries.pending:
        assert heard == []
        retries.fire()
    assert retries.waits == list(desktop.RETRY_S)
    assert sum(desktop.RETRY_S) <= 90
    assert heard == [False]
    assert not tap.listening
    lines = said()
    assert lines[0] == "the key tap did not start again after a wake or a user switch; trying again in 2 s"
    assert lines[-1].startswith("the key tap did not start after 5 tries: the key is not heard until the next wake")
    tap.stop()
    assert taps.invalidated == ["tap 0"]


def test_a_retry_that_works_makes_the_tap_again_and_shows_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    taps, tap, retries, heard = refused_tap(monkeypatch)
    taps.refuse = False
    retries.fire()
    assert (tap.listening, taps.made, retries.pending, heard) == (True, ["tap 0", "tap 1"], [], [])


def test_a_wake_after_the_retries_gave_up_makes_the_tap_and_says_the_key_is_heard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    taps, tap, retries, heard = refused_tap(monkeypatch)
    while retries.pending:
        retries.fire()
    taps.refuse = False
    taps.watched[AppKit.NSWorkspaceSessionDidBecomeActiveNotification](None)
    assert (tap.listening, heard) == (True, [False, True])


def test_a_wake_or_a_stop_cancels_a_retry_still_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    taps, tap, retries, _heard = refused_tap(monkeypatch)
    taps.watched[AppKit.NSWorkspaceDidWakeNotification](None)
    assert (retries.cancelled, retries.waits) == (1, [desktop.RETRY_S[0]] * 2)
    tap.stop()
    assert (retries.cancelled, retries.pending) == (2, [])


@pytest.mark.parametrize("disabled", desktop.TAP_DISABLED)
def test_a_tap_macos_disabled_is_enabled_again_and_its_event_is_not_handled(
    disabled: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    taps = Taps(monkeypatch)
    heard: list[object] = []
    assert desktop.KeyTap(lambda *event: heard.append(event), Retries()).start()
    taps.enabled.clear()
    assert taps.callbacks[0](None, disabled, "the event", None) == "the event"
    assert taps.enabled == [("tap 0", True)]
    assert heard == []


def posted_paste(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Return the events `post_paste` makes, without posting them."""
    events: list[Any] = []
    monkeypatch.setattr(Quartz, "CGEventPost", lambda _tap, event: events.append(event))
    monkeypatch.setattr(desktop, "KEY_EVENT_GAP_S", 0.0)
    desktop.post_paste()
    return events


def heard_by_the_tap(monkeypatch: pytest.MonkeyPatch, events: list[tuple[int, Any]]) -> list[tuple[int, int, int, int]]:
    """Return what the tap's handler gets for each real (event type, event)."""
    taps = Taps(monkeypatch)
    heard: list[tuple[int, int, int, int]] = []
    assert desktop.KeyTap(lambda *event: heard.append(event), Retries()).start()
    for event_type, event in events:
        assert taps.callbacks[0](None, event_type, event, None) is event
    return heard


def test_the_tap_reads_a_real_key_event_from_the_keyboard_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    key = keys.DICTATION_KEYS["right_option"]
    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    event = Quartz.CGEventCreateKeyboardEvent(source, key.keycode, True)
    Quartz.CGEventSetType(event, FLAGS_CHANGED)
    Quartz.CGEventSetFlags(event, keys.OPTION | key.mask)
    heard = heard_by_the_tap(monkeypatch, [(FLAGS_CHANGED, event)])
    assert heard == [(FLAGS_CHANGED, key.keycode, keys.OPTION | key.mask, keys.HID_SYSTEM_STATE)]
    assert keys.classify(*heard[0], key) is keys.KeyKind.DOWN


def test_the_tap_hears_the_apps_own_paste_from_another_source_so_it_is_no_chord(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = keys.DICTATION_KEYS["right_option"]
    monkeypatch.setattr(desktop, "PASTE_KEY", desktop.PasteKey(lambda: {}))
    posted = posted_paste(monkeypatch)
    heard = heard_by_the_tap(monkeypatch, [(int(Quartz.CGEventGetType(event)), event) for event in posted])
    command = int(Quartz.kCGEventFlagMaskCommand)
    assert [(kind, code, flags & command) for kind, code, flags, _ in heard] == [
        (FLAGS_CHANGED, desktop.COMMAND_KEY, command),
        (KEY_DOWN, desktop.V_KEY, command),
        (keys.KEY_UP, desktop.V_KEY, command),
        (FLAGS_CHANGED, desktop.COMMAND_KEY, 0),
    ]
    # macOS gives a private source an arbitrary id, so only the keyboard driver's id can be told apart.
    assert all(source != keys.HID_SYSTEM_STATE for *_, source in heard)
    assert [keys.classify(*event, key) for event in heard] == [None] * 4


DVORAK = {0x09: "k", 0x0B: "x", 0x2F: "v"}  # On Dvorak the US V key types K, and the US full stop key types V.


@pytest.mark.parametrize(
    ("typed", "code"),
    [
        ({0x09: "v", 0x0B: "b"}, 0x09),
        (DVORAK, 0x2F),
        ({0x02: "v", 0x09: "V", 0x2F: "v"}, 0x09),  # The US position wins when several keys type V.
        ({0x2F: "v", 0x0B: "V"}, 0x0B),  # Otherwise the lowest key code wins, so the choice is the same every time.
        ({0x09: "м"}, desktop.V_KEY),  # No key types V, so the paste keeps the US position.
        ({}, desktop.V_KEY),
    ],
)
def test_the_paste_key_is_the_one_that_types_v_in_the_layout(typed: dict[int, str], code: int) -> None:
    assert desktop.paste_key(lambda: typed) == code


def test_a_layout_that_cannot_be_read_pastes_with_the_us_key_and_logs_only_the_error_type() -> None:
    logged = support.Logged()

    def unreadable() -> dict[int, str]:
        raise OSError("secret words")

    assert desktop.paste_key(unreadable) == desktop.V_KEY
    assert logged.lines == [("warning", "paste.layout_unread", {"error_type": "OSError"})]


def layout_name() -> str:
    """Return the id of this Mac's current keyboard layout, such as com.apple.keylayout.US."""
    carbon, core = desktop._layout_libraries()
    source = carbon.TISCopyCurrentKeyboardLayoutInputSource()
    try:
        key = ctypes.c_void_p.in_dll(carbon, "kTISPropertyInputSourceID")
        return str(objc.objc_object(c_void_p=carbon.TISGetInputSourceProperty(source, key)))
    finally:
        core.CFRelease(source)


def test_this_macs_layout_is_read_and_its_paste_key_types_v() -> None:
    typed = desktop.layout_letters()
    assert set(typed) <= set(desktop.LAYOUT_KEYS)
    assert sum(len(text) == 1 for text in typed.values()) >= 26
    code = desktop.paste_key()
    if any(text.lower() == "v" for text in typed.values()):
        assert typed[code].lower() == "v"
    else:
        assert code == desktop.V_KEY
    if layout_name() in ("com.apple.keylayout.US", "com.apple.keylayout.ABC"):
        # With Command held these layouts type plain lower-case letters. Shift or Option would give others.
        assert (typed[0x09], typed[0x07], code) == ("v", "x", 0x09)
        assert set("abcdefghijklmnopqrstuvwxyz") <= set(typed.values())


def test_a_desktop_made_off_the_main_thread_leaves_the_layout_to_the_main_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_on: list[bool] = []

    def read() -> dict[int, str]:
        read_on.append(bool(AppKit.NSThread.isMainThread()))
        return DVORAK

    paste_key = desktop.PasteKey(read)
    queued: list[Any] = []
    monkeypatch.setattr(desktop, "PASTE_KEY", paste_key)
    monkeypatch.setattr(desktop.runloop, "on_main_queue", queued.append)
    monkeypatch.setattr(Quartz, "CFNotificationCenterAddObserver", lambda *_args: None)
    thread = threading.Thread(target=desktop.desktop)
    thread.start()
    thread.join()
    assert (read_on, paste_key.code, len(queued)) == ([], desktop.V_KEY, 1)
    queued[0]()
    assert (read_on, paste_key.code) == ([True], 0x2F)


def test_the_paste_presses_the_layouts_v_key(monkeypatch: pytest.MonkeyPatch) -> None:
    paste_key = desktop.PasteKey(lambda: DVORAK)
    paste_key.refresh()
    monkeypatch.setattr(desktop, "PASTE_KEY", paste_key)
    codes = [
        int(Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode))
        for event in posted_paste(monkeypatch)
    ]
    assert codes == [desktop.COMMAND_KEY, 0x2F, 0x2F, desktop.COMMAND_KEY]


def test_the_paste_key_is_looked_up_with_the_desktop_and_again_when_the_layout_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = {0x09: "v"}
    paste_key = desktop.PasteKey(lambda: layout)
    watched: list[tuple[Any, ...]] = []
    monkeypatch.setattr(desktop, "PASTE_KEY", paste_key)
    monkeypatch.setattr(Quartz, "CFNotificationCenterAddObserver", lambda *args: watched.append(args))
    desktop.desktop()
    assert paste_key.code == 0x09
    layout = DVORAK
    desktop.desktop()  # A second desktop adds no second observer.
    (_center, _observer, callback, name, _object, behaviour) = watched[0]
    assert len(watched) == 1
    assert (name, behaviour) == (desktop.LAYOUT_CHANGED, Quartz.CFNotificationSuspensionBehaviorDeliverImmediately)
    paste_key.code = desktop.V_KEY
    callback(None, None, desktop.LAYOUT_CHANGED, None, None)
    assert paste_key.code == 0x2F


def test_a_refused_tap_watches_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    taps = Taps(monkeypatch)
    taps.refuse = True
    assert not desktop.KeyTap(lambda *_event: None, Retries()).start()
    assert taps.watched == {}


def test_show_log_reveals_the_log_or_says_why_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_file, revealed = tmp_path / "secretarybird.log", []
    monkeypatch.setattr(runloop, "log_path", lambda: log_file)
    monkeypatch.setattr(runloop, "reveal", lambda path: revealed.append(path) or path.exists())
    assert runloop.show_log() == f"no log yet at {log_file}"
    log_file.touch()
    assert runloop.show_log() == ""
    assert revealed == [log_file, log_file]
    monkeypatch.setattr(runloop, "log_path", lambda: None)
    assert runloop.show_log().startswith("no log: not running as the app")


def test_the_relaunch_counter_and_its_folder_are_owner_only(tmp_path: Path) -> None:
    relaunch = Relaunch(tmp_path)
    assert relaunch() is None
    assert stat.S_IMODE(relaunch.counter.stat().st_mode) == 0o600
    assert stat.S_IMODE(relaunch.counter.parent.stat().st_mode) == 0o700
    assert [p.name for p in relaunch.counter.parent.iterdir()] == ["relaunches"]


def test_relaunches_the_user_clicked_leave_a_hangs_relaunch_arranged(tmp_path: Path) -> None:
    relaunch = Relaunch(tmp_path)
    for n in range(runloop.RELAUNCH_LIMIT + 1):
        relaunch.now += 1.0
        # A click is not a hang loop, so it is never limited and never counted.
        assert relaunch(counted=False) is None, n
    assert not relaunch.counter.exists()
    relaunch.now += 1.0
    assert relaunch() is None  # The relaunch after a hang.
    assert relaunch.recorded() == [relaunch.now]
    assert len(relaunch.spawned) == runloop.RELAUNCH_LIMIT + 2


def test_a_relaunch_older_than_the_window_no_longer_counts(tmp_path: Path) -> None:
    relaunch = Relaunch(tmp_path)
    for _ in range(runloop.RELAUNCH_LIMIT):
        relaunch.now += 1.0
        relaunch()
    relaunch.now = 1_000_001.0 + runloop.RELAUNCH_WINDOW_S  # The first relaunch has just left the window.
    assert relaunch() is None
    assert relaunch.recorded() == [1_000_002.0, 1_000_003.0, relaunch.now]  # Only the last RELAUNCH_LIMIT are kept.


def test_a_damaged_counter_is_read_for_what_it_holds(tmp_path: Path) -> None:
    relaunch = Relaunch(tmp_path)
    relaunch.counter.parent.mkdir(parents=True)
    later = relaunch.now + 5.0  # A time after now, from a clock that went back, does not count.
    relaunch.counter.write_text(f"garbage\n{relaunch.now - 1.0}\n{later}\n")
    assert runloop.recent_relaunches(relaunch.counter, lambda: relaunch.now) == [relaunch.now - 1.0]


def test_the_waiter_waits_for_this_process_and_then_opens_the_app_quoted(tmp_path: Path) -> None:
    relaunch = Relaunch(tmp_path)
    relaunch()
    ((shell, flag, script),) = relaunch.spawned
    assert (shell, flag) == ("/bin/sh", "-c")
    assert f"kill -0 {os.getpid()}" in script
    assert script.endswith(f"exec /usr/bin/open -g '{tmp_path}/Secretary bird'\"'\"'s.app'")


def test_an_unbundled_process_is_never_relaunched(tmp_path: Path, said: Callable[[], list[str]]) -> None:
    relaunch = Relaunch(tmp_path)
    assert runloop.own_app_path() is None  # pytest is not an app.
    refused = runloop.relaunch(counter=relaunch.counter, spawn=relaunch.spawned.append)
    assert refused == "relaunch refused: not running as an app"
    assert relaunch.spawned == []
    assert not relaunch.counter.exists()
    assert said() == [refused]


WAIT_S = 0.5  # The stand-in process that the real waiter waits for lives this long.
WAITER_LIMIT_S = 5.0  # The waiter acts within a few polls of the exit, so this long means it did not.


def test_a_real_detached_waiter_acts_only_after_the_process_exits(tmp_path: Path) -> None:
    marker = tmp_path / "opened"
    process = subprocess.Popen(["/bin/sleep", str(WAIT_S)])
    shell, flag, script = runloop.waiter(process.pid, marker)
    runloop.spawn_detached([shell, flag, script.replace(f"exec {runloop.OPEN} -g", "exec /usr/bin/touch")])
    time.sleep(WAIT_S / 2)
    assert not marker.exists()  # The process is still running.
    process.wait()  # Reap it, because a zombie would still answer kill -0.
    end = time.monotonic() + WAITER_LIMIT_S
    while not marker.exists() and time.monotonic() < end:
        time.sleep(runloop.RELAUNCH_POLL_S)
    assert marker.exists()


def test_the_clipboard_calls_round_trip_on_a_private_pasteboard_for_this_mac_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use a pasteboard of its own, so that no test touches the user's clipboard."""
    board = AppKit.NSPasteboard.pasteboardWithUniqueName()
    prepared: list[int] = []
    prepare = desktop._prepare

    def watched(on: Any) -> None:
        prepared.append(1)
        prepare(on)

    monkeypatch.setattr(desktop, "_board", lambda: board)
    monkeypatch.setattr(desktop, "_prepare", watched)
    try:
        board.clearContents()
        item = AppKit.NSPasteboardItem.alloc().init()
        item.setString_forType_("a password", AppKit.NSPasteboardTypeString)
        item.setData_forType_(AppKit.NSData.data(), desktop.CONCEALED)
        board.writeObjects_([item])
        saved = desktop.clipboard_save()
        assert desktop.clipboard_concealed(saved)
        ours = desktop.clipboard_write("the text", transient=False)
        assert ours == desktop.clipboard_count()
        assert not desktop.clipboard_concealed(desktop.clipboard_save())  # An ordinary copy carries no marker.
        desktop.clipboard_restore(saved)
        assert str(board.stringForType_(AppKit.NSPasteboardTypeString)) == "a password"
        assert prepared == [1, 1]  # The write and the restore were both cleared for this Mac only.
        desktop.clipboard_clear()
        assert board.stringForType_(AppKit.NSPasteboardTypeString) is None
        assert desktop.clipboard_access() in {0, 1, 2, 3}
    finally:
        board.releaseGlobally()


def test_no_test_reaches_the_general_clipboard() -> None:
    with pytest.raises(AssertionError, match="general clipboard"):
        desktop.clipboard_count()


def test_a_background_job_runs_on_a_named_daemon_and_hands_its_result_or_error_to_main() -> None:
    handed: list[Callable[[], None]] = []
    got: list[object] = []
    seen: list[tuple[str, bool]] = []

    def work() -> int:
        thread = threading.current_thread()
        seen.append((thread.name, thread.daemon))
        return 7

    def fail() -> int:
        raise OSError("SENTINEL")

    run = runloop.background("a-read", handed.append)
    for count, job in enumerate((work, fail), 1):
        run(job, got.append)
        deadline = time.monotonic() + 2.0
        while len(handed) < count and time.monotonic() < deadline:
            time.sleep(0.01)
    for hop in handed:
        hop()
    assert seen == [("a-read", True)]
    assert got[0] == 7
    assert isinstance(got[1], OSError)


def test_an_error_on_the_main_queue_is_logged_by_its_type_and_never_its_message() -> None:
    log = support.Logged()
    sentinel = "the dictated text, which a message may quote"

    def fails() -> None:
        raise ValueError(sentinel)

    runloop.on_main_queue(fails)
    support.wait_until(lambda: log.lines, 2.0)
    assert log.lines == [("error", "app.error", {"where": "main_queue", "error_type": "ValueError"})]
    assert sentinel not in repr(log.lines)


def test_the_memory_footprint_of_this_process_is_a_positive_number_of_bytes() -> None:
    size = memory.footprint_bytes()
    assert size is not None
    assert size > 1_000_000


def test_a_footprint_that_cannot_be_read_is_none_and_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> int:
        raise OSError("refused")

    monkeypatch.setattr(memory, "_read", refuse)
    assert memory.footprint_bytes() is None
    monkeypatch.setattr(memory, "_read", lambda: 0)
    assert memory.footprint_bytes() is None
