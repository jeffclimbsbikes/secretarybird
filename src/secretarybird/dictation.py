"""Run one dictation per key press for loop.py: record while the key is held, keep the audio, transcribe, paste, log."""

from __future__ import annotations

import contextvars
import faulthandler
import logging
import os
import secrets
import threading
import time
import unicodedata
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from structlog.contextvars import bound_contextvars

from secretarybird import dictionary, store
from secretarybird.dictionary import EMPTY, Applied, Change, Dictionary
from secretarybird.indicator import DrawSlot, Indicator, Mark, NoticeKind, NullIndicator, State
from secretarybird.interrupts import watchdog
from secretarybird.keys import ANOTHER_KEY, KeyEvent, KeyKind, StrayKeys
from secretarybird.logs import WRITER, log, scrub
from secretarybird.microphone import NS_PER_S, Levels, MicrophoneError, Recording, levels
from secretarybird.paste import App, Clipboard, Desktop, Outcome, for_the_clipboard
from secretarybird.pause_media import NO_MEDIA, Media, PauseMedia, PauseWhen, Pausing
from secretarybird.saving import SAMPLE_RATE, flac_in_memory, to_16k
from secretarybird.stamp import Mode

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    import numpy as np

    from secretarybird.history import RecentEntry
    from secretarybird.requests import Request
    from secretarybird.settings import Settings
    from secretarybird.stamp import ModelStamp, Stamp, Version

HOLD_POLL_S = 0.1
KEY_UP_GRACE_S = 0.3  # If the key-up event was missed, the key reading up for this long ends the recording.
SHORTEST_PRESS_S = 0.3  # A shorter press is a tap, not a dictation.
SLEEP_GAP_S = 1.0  # If the clock that counts sleep gets this far ahead of the one that does not, the Mac slept.
LIMIT_WHY = "stopped at the"
UNHEARD_WHY = "the microphone gave no audio before the release"
LATE_TEXT_S = 10.0  # Text that is ready later than this after the release tail is copied, never pasted.
MIC_OPEN_LIMIT_S = 10.0
MIC_CLOSE_LIMIT_S = 5.0
CLOSE_THREAD = "microphone close"
WARM_THREAD = "model warm-up"
# macOS can page the model out after 10 to 20 s idle, which makes the next call 250-600 ms slower.
WARM_REPEAT_S = 5.0
MODEL_LIMIT_S = 30.0  # The limit grows by MODEL_LIMIT_PER_AUDIO_S for each second of audio.
MODEL_LIMIT_PER_AUDIO_S = 0.2
EXIT_HUNG = 3
SPAN_DIGITS = 1
# Join a dictation that starts this soon after the last one. The window is short because clicks are not seen.
JOIN_WINDOW_S = 10.0
QUIET_EMPTY_S = 1.0  # An empty hold shorter than this rests instead of showing Nothing heard.
NO_VOICE_NOTICE_S = 5.0
# Map each span to the name of its timing.
TIMINGS_OF_SPANS = {
    "busy_wait": "busy_wait",
    "first_frame": "down_to_first_frame",
    "warm": "warm_up",
    "captured": "release_to_captured",
    "encode": "encode",
    "warm_wait": "warm_wait",
    "transcription": "transcription",
    "dictionary": "dictionary",
    "pause": "pause_media",
    "resume": "resume_media",
    "mic_close": "mic_close",
    "text": "release_to_text",
    "paste": "release_to_paste",
    "down_drawn": "down_to_drawn",
    "release_drawn": "release_to_drawn",
}


# Each card says what went wrong, then what to do about it.
NO_MICROPHONE = ("The microphone did not open", "Check the input in Sound settings.")
CUT_SHORT = ("The recording was cut short", "Hold the key and speak again.")
SILENT_MICROPHONE = ("The microphone heard nothing", "Allow it in Privacy & Security.")
NOT_SAVED = ("The audio could not be kept", "Hold the key and speak again.")
NOT_COPIED = ("The text could not be copied", "The terminal shows it.")
UNEXPECTED = ("Something went wrong", "The terminal says what.")
NOTHING_HEARD = ("Nothing was heard", "Check the microphone.")
CANCELLED_WHY = "Esc was pressed during the hold"
STRAY_WHY = "another key was pressed during the hold"
CANCELLED_CARD = ("Cancelled", "Saved in History.")
WAITED_WHY = "the key was let go while the media was pausing, before the microphone opened"
WAITING_FOR_AUDIO = ("Waiting for audio to stop…", "Recording starts when it is quiet.")
MEDIA_TOO_LATE = ("The media was still pausing", "Hold the key until the pill shows Recording.")
MIC_TOO_LATE = ("The microphone started too late", "Hold the key until the pill shows Recording.")
# The app has no terminal, so its cards point somewhere else.
APP_CARDS = {
    NOT_COPIED: (NOT_COPIED[0], "Open History to copy it."),
    UNEXPECTED: (UNEXPECTED[0], "Help > Open Log says what."),
}
DICTIONARY_REFUSED = ("The dictionary file did not load", "The last good one is in use; the log says why.")


def not_saved_card(error_name: str) -> tuple[str, str]:
    if error_name == store.DISK_FULL:
        return ("Recent dictations were not saved to History", "Check that the disk has space.")
    return ("Recent dictations were not saved to History", "Quit and reopen Secretarybird; the log names the error.")


def limit_card(limit_s: float) -> tuple[str, str]:
    return (f"Stopped at the {limit_s:g} s limit", "Hold the key again to go on.")


def for_mode(card: tuple[str, str], mode: Mode | None) -> tuple[str, str]:
    return APP_CARDS.get(card, card) if mode is Mode.APP else card


def nothing_heard_card(device: str, mode: Mode | None) -> tuple[str, str]:
    if mode is not Mode.APP or not device:
        return NOTHING_HEARD
    return (f"Nothing heard from {device}", "Choose another microphone in the menu bar.")


def quiet_card(device: str) -> tuple[str, str]:
    """Return the card for a hold with no voice. The card shows the device name, which is never logged."""
    return (f"Not hearing you on {device}", "Check the microphone, or speak closer to it.")


def clock_ns() -> int:
    """Return nanoseconds on a clock that counts sleep."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class Presses:
    """Track key-downs that arrive while the loop is busy.

    Such a key-down shows Starting at once, and the loop decides what to do with it when it is free.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._busy = False
        self._waiting = False
        self._indicator: Indicator = NullIndicator()

    def attach(self, indicator: Indicator) -> None:
        with self._lock:
            self._indicator = indicator

    def down(self) -> None:
        with self._lock:
            if self._busy:
                self._waiting = True
                self._indicator.show(State.STARTING)

    def busy(self, *, on: bool) -> None:
        with self._lock:
            self._busy = on
            if not on:
                self._waiting = False

    def settle(self, state: State = State.REST) -> None:
        """Show a dictation's last state unless a key-down is waiting for the loop."""
        with self._lock:
            if not self._waiting:
                self._indicator.show(state)


@dataclass
class KeyPoll:
    """Read the dictation key by polling. The poll is trusted only once it has read the key down."""

    read: Callable[[], bool]
    trusted: bool = False

    def up(self) -> bool:
        """Return whether a trusted poll reads the key up. A poll that has never read the key down never does."""
        down = self.read()
        self.trusted = self.trusted or down
        return self.trusted and not down


@dataclass(frozen=True)
class Outside:
    """Hold everything a dictation touches outside the process, as plain functions. Tests pass stand-ins."""

    next_key: Callable[[float], KeyEvent | None]
    dictation_key: KeyPoll
    open_mic: Callable[[Indicator], Recording]
    transcribe: Callable[[np.ndarray], str]
    desktop: Desktop
    shield: Callable[[], AbstractContextManager[object]]  # Holds off Ctrl-C for the length of a step.
    now: Callable[[], int] = clock_ns
    awake: Callable[[], int] = time.monotonic_ns  # This clock stops while the Mac sleeps.
    sleep: Callable[[float], None] = time.sleep
    wait: Callable[[float], None] = time.sleep  # A stop does not cut this wait short.
    check_stop: Callable[[], None] = lambda: None
    indicator: Indicator = field(default_factory=NullIndicator)
    exit_now: Callable[[int], object] = os._exit
    track: Callable[[Entry | None], None] = lambda _entry: None  # The entry under way, then None once logged.
    warm: Callable[[], None] = lambda: None
    free_cache: Callable[[], None] = lambda: None  # Called once the model is idle.
    stamp: Stamp | None = None
    tells: bool = True  # Whether `finish` logs the dictation's lines.
    presses: Presses = field(default_factory=Presses)
    paused: Callable[[], bool] = lambda: False
    gated: Callable[[], bool] = lambda: False  # True while a first run's recovery window is open.
    settings_shown: Callable[[], bool] = lambda: False  # True while Settings is shown, where a key-down is ignored.
    next_request: Callable[[], Request | None] = lambda: None
    recent: Callable[[str | None], RecentEntry | None] = lambda _dictation_id: None
    recorded: Callable[[dict[str, Any]], None] = lambda _record: None
    save: Callable[[dict[str, Any], bytes | None], BaseException | None] = lambda _record, _flac: None
    menu_open: Callable[[], bool] = lambda: False  # True while a menu is open, when a paste would go nowhere.
    modifiers_down: Callable[[], bool] = lambda: False
    wall: Callable[[], float] = time.time
    drawn: DrawSlot = field(default_factory=DrawSlot)
    refresh_mic: Callable[[], float | None] = lambda: None
    dictionary: Callable[[], tuple[Dictionary, str | None]] = lambda: (EMPTY, None)
    media: Media = NO_MEDIA
    # The saved pause settings, read at each key-down. Without it the settings this run started with are used.
    pause_choice: Callable[[], tuple[PauseMedia, PauseWhen]] | None = None
    # The saved `stray_keys`, read at each key-down in the same way.
    stray_choice: Callable[[], StrayKeys] | None = None
    clipboard: Clipboard = field(init=False, repr=False, compare=False)  # The only owner of the clipboard.
    pausing: Pausing = field(init=False, repr=False, compare=False)  # The only owner of the paused media.

    def __post_init__(self) -> None:
        # The dataclass is frozen, so the fields are set through object.__setattr__.
        object.__setattr__(self, "clipboard", Clipboard(self.desktop, self.now, self.shield))
        waiting = lambda: self.indicator.notice(*WAITING_FOR_AUDIO, NoticeKind.WAITING)
        object.__setattr__(self, "pausing", Pausing(self.media, self.now, waiting))


@dataclass
class Entry:
    """Hold one dictation's history record, its FLAC, and fields that only the loop uses."""

    id: str
    time: str
    mode: Mode | None = None
    version: Version | None = None
    model: ModelStamp | None = None
    precision: str | None = None
    app: App | None = None
    outcome: str = ""
    reason: str = ""
    text: str = field(default="", repr=False)  # Kept out of the repr so no error or log line carries it.
    pasted: str = field(default="", repr=False)
    changes: tuple[Change, ...] = field(default=(), repr=False)
    joined: bool = False  # True when the text was pasted after one leading space.
    words: int = 0
    device: str = ""
    device_rate_hz: int = 0
    duration_ms: float = 0.0  # The length of the audio.
    levels: Levels | None = None
    overflows: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    spans_ms: dict[str, list[float]] = field(default_factory=dict)  # Milliseconds from the key-down.
    is_dictation: bool = True  # False for a press that was not a dictation.
    notice: tuple[str, str] = UNEXPECTED
    down_ns: int = 0
    held_ns: int = 0
    limited: bool = False  # True when max_recording_s ended the recording.
    strays: int = 0  # Other key-downs that the hold recorded through.
    stray_keys: StrayKeys = "paste"  # The setting as it was at the key-down.
    unread: bool = False  # The paste left the clipboard unread, so it is not restored.
    posted_ns: int | None = None
    flac: bytes | None = field(default=None, repr=False)  # The audio the model heard.
    not_saved: str = ""  # The name of the store error when saving failed.
    unheard: Unheard | None = None  # The key was held, but no audio was recorded before the release, and why.
    stopped: bool = False  # Quit or Ctrl-C interrupted it. It is logged but not counted.

    def fail(self, reason: str, notice: tuple[str, str] = UNEXPECTED) -> None:
        if not self.outcome:
            self.outcome, self.reason, self.notice = Outcome.FAILED, reason, notice

    def span(self, name: str, start: int | None, end: int | None) -> None:
        """Record a stage's two ends and its timing, if both ends happened and in order."""
        if start is None or end is None or start > end:  # The first frame can come after the release.
            return
        began, ended = (round((t - self.down_ns) / 1e6, SPAN_DIGITS) for t in (start, end))
        self.spans_ms[name] = [began, ended]
        if name in TIMINGS_OF_SPANS:
            self.timings_ms[TIMINGS_OF_SPANS[name]] = round(ended - began, SPAN_DIGITS)


class Unheard(StrEnum):
    """Why a real hold recorded nothing. Each has its card in TOO_LATE."""

    MIC = "mic"  # The microphone produced no audio before the release.
    MEDIA = "media"  # The key was let go while the media was still pausing.


TOO_LATE = {Unheard.MIC: MIC_TOO_LATE, Unheard.MEDIA: MEDIA_TOO_LATE}


class End(StrEnum):
    """How a hold ended."""

    RELEASED = "released"
    IGNORED = "ignored"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class Join:
    """Remember the last pasted dictation so the next one can join it with a space. No key code or text is kept."""

    bundle_id: str
    posted_ns: int
    ends_in_word: bool
    typed: bool = False  # Another key was pressed since the paste, so the cursor may have moved.
    window: int | None = None  # The window pasted into. A click into another window is never seen as a key.

    @classmethod
    def after(cls, entry: Entry) -> Join | None:
        if entry.outcome != Outcome.PASTED or entry.app is None or entry.posted_ns is None or not entry.pasted:
            return None
        last = entry.pasted.rstrip()[-1:]
        word = bool(last) and (last.isalpha() or unicodedata.category(last).startswith("P"))
        return cls(entry.app.bundle_id, entry.posted_ns, word, window=entry.app.window)

    def saw(self, event: KeyEvent) -> None:
        if event.kind in ANOTHER_KEY and event.t >= self.posted_ns:
            self.typed = True

    def space(self, app: App | None, down_ns: int, text: str) -> str:
        """Return JOIN_SPACE when the new text continues this one, otherwise an empty string."""
        soon = (down_ns - self.posted_ns) / NS_PER_S < JOIN_WINDOW_S
        same = app is not None and app.bundle_id == self.bundle_id and app.window == self.window
        fits = self.ends_in_word and text[:1].isalnum()
        return JOIN_SPACE if soon and same and fits and not self.typed else ""


JOIN_SPACE = " "


def dictate(
    down: KeyEvent,
    out: Outside,
    settings: Settings,
    *,
    alone: bool = True,
    free_at: int | None = None,
    join: Join | None = None,
    strays: int = 0,
    begun: Callable[[Entry], None] = lambda _entry: None,
) -> Entry:
    """Run one dictation from its key-down to its log line without losing its audio.

    When `alone` is true, the clipboard is restored at the end. `begun` receives the entry before anything else
    runs, so the caller still has it if the shield holds off a stop and `finish` raises it. `strays` counts the other
    key-downs of this hold that the caller already read.
    """
    out.presses.attach(out.indicator)
    entry = new_entry(out)
    begun(entry)
    entry.down_ns = down.t
    entry.stray_keys = stray_keys_now(out, settings)
    entry.strays = strays
    entry.span("busy_wait", down.t if free_at is not None else None, free_at)
    with bound_contextvars(dictation=entry.id):
        steps(entry, down, out, settings, started=free_at or down.t, join=join)
    if alone:
        out.sleep(out.clipboard.due_in() or 0.0)
        out.clipboard.restore_now()
    return entry


def steps(entry: Entry, down: KeyEvent, out: Outside, settings: Settings, *, started: int, join: Join | None) -> None:
    """Run the dictation's steps in order, and run `finish` however they end."""
    awake_at_down = out.awake() - (out.now() - down.t)
    recording: Recording | None = None
    closing: Closing | None = None
    warming: Warming | None = None
    try:
        # Open the microphone, warm the model up in the background, and note the frontmost app.
        out.drawn.arm(Mark.DOWN)
        out.indicator.show(State.STARTING)
        if pause_media(entry, down, out, settings):
            return
        with out.shield(), watchdog(MIC_OPEN_LIMIT_S, hung(out, "opening the microphone", MIC_OPEN_LIMIT_S)):
            recording = out.open_mic(out.indicator)  # This never leaves a half-open stream.
        out.indicator.microphone(recording.device)
        warming = warm_behind(out)
        entry.app = out.desktop.frontmost()
        terms = look_up(out)
        # Record until the release, then record the tail, then close the stream in the background.
        end, ended_at, why = hold(entry, down, recording, out, settings, awake_at_down)
        entry.held_ns, entry.limited = max(0, ended_at - started), why.startswith(LIMIT_WHY)
        if entry.strays:
            if entry.stray_keys == "paste":  # A copy gives its own reason at the paste.
                stray = f"kept recording through other key-downs ({entry.strays})"
                why = "; ".join(note for note in (why, stray) if note)
            join = None  # The stray key may have typed or moved the cursor, so the text is not joined.
        # Warm up once more during the tail, because a call a second or more after the last is 15-25 ms slower.
        warming.stop(last=True)
        tail_end = let_go(end, ended_at, recording, out, settings)
        closing = close_behind(recording, out, entry)
        entry.span("captured", ended_at, out.now())
        entry.span("tail", ended_at, tail_end)
        describe(entry, recording, ended_at)
        captured = bool(recording.blocks) and (recording.first_frame_ns or 0) <= ended_at
        if end is End.IGNORED or (end in {End.RELEASED, End.CANCELLED} and not captured):
            entry.is_dictation, entry.outcome, entry.reason = False, End.IGNORED, why
            if end is End.RELEASED:  # The hold was real, but the mic was slow to start.
                entry.unheard, entry.reason = Unheard.MIC, "; ".join(note for note in (UNHEARD_WHY, why) if note)
            return
        # Keep the audio before doing anything else with it.
        audio = None
        if recording.blocks:
            with out.shield():
                audio = encode_audio(entry, recording, out)
        if end is End.FAILED or audio is None:
            entry.fail(why or "no audio was captured", CUT_SHORT)
            return
        if entry.levels is None or not entry.levels.peak:
            entry.fail("every sample was zero: is Microphone access granted?", SILENT_MICROPHONE)
            return
        # Transcribe, then apply the dictionary.
        transcribe(entry, audio, warming, out)
        out.check_stop()  # Check for a stop before pasting.
        why = "; ".join(note for note in (why, apply_dictionary(entry, terms, out)) if note)
        ready = out.now()
        entry.span("text", ended_at, ready)
        if end is End.CANCELLED:  # The text is kept, and neither pasted nor copied.
            entry.outcome, entry.reason = Outcome.CANCELLED, why
            out.pausing.resume()
            return
        # Paste into the app that was frontmost at the key-down, or copy the text.
        paste_text(entry, out, settings, ended_at, ready, tail_end=tail_end, why=why, join=join)
        out.pausing.resume()  # The paste is posted or the text copied, so the outcome is known.
    except KeyboardInterrupt:
        entry.stopped = True
        entry.fail("stopped by Ctrl-C, the terminal closing or the app quitting")
        raise
    except MicrophoneError as error:
        # The text of a MicrophoneError is written by `microphone` and names the cause by its type only.
        entry.fail(f"the microphone could not be opened ({error})", NO_MICROPHONE)
    except Exception as error:
        entry.fail(f"unexpected error: {described(error)}")
    finally:
        finish(entry, recording, closing, settings, out, warming=warming)


def pause_media(entry: Entry, down: KeyEvent, out: Outside, settings: Settings) -> bool:
    """Pause the media before the microphone opens, so that the microphone never records it.

    Return True when the key was let go, or a chord or Esc pressed, while it waited: the microphone then never opens,
    and the dictation is ignored like any press that ends before the microphone is live.
    """
    mode, when = out.pause_choice() if out.pause_choice else (settings.pause_media, settings.pause_media_when)
    out.pausing.begin(mode, when)
    if out.pausing.pause_span is None:
        return False
    entry.span("pause", *out.pausing.pause_span)
    while (event := out.next_key(0.0)) is not None and event.kind is not KeyKind.DOWN:
        if event.kind in ANOTHER_KEY and not is_chord(down, event) and not cancels(event.kind, entry.stray_keys):
            entry.strays += 1  # A key brushed during the wait must not drop the hold.
            continue
        entry.is_dictation, entry.outcome, entry.reason = False, End.IGNORED, WAITED_WHY
        # A hold, not a tap or a chord, gets a card, like a hold that ends before the microphone's first frame.
        if event.kind is KeyKind.UP and (event.t - down.t) / NS_PER_S >= SHORTEST_PRESS_S:
            entry.unheard = Unheard.MEDIA
        return True
    return False


def paste_text(
    entry: Entry,
    out: Outside,
    settings: Settings,
    released: int,
    ready: int,
    *,
    tail_end: int,
    why: str,
    join: Join | None,
) -> None:
    """Paste the text, or copy it if it is late, then read the pill's draw stamps."""
    # The tail is a wait the user chose, so it does not count as lateness.
    late = (ready - tail_end) / NS_PER_S > LATE_TEXT_S
    copies = (
        f"the text was ready more than {LATE_TEXT_S:g} s after the release" if late else "",
        STRAY_WHY if entry.strays and entry.stray_keys == "copy" else "",
    )
    pasted = out.clipboard.paste(
        entry.pasted,
        entry.app,
        copy_reason="; ".join(note for note in copies if note),
        restore_delay_s=settings.restore_delay_s,
        on_posted=out.presses.settle,
        dictation=entry.id,
        lead=join.space(entry.app, entry.down_ns, entry.pasted) if join is not None else "",
    )
    entry.unread, entry.joined, entry.posted_ns = pasted.unread, pasted.joined, pasted.posted_ns
    entry.outcome, entry.reason = pasted.outcome, "; ".join(note for note in (why, pasted.reason) if note)
    entry.notice = NOT_COPIED  # A paste fails only when the clipboard could not be written.
    entry.span("paste", released, pasted.posted_ns)
    entry.span("down_drawn", entry.down_ns, out.drawn.take(Mark.DOWN))
    entry.span("release_drawn", released, out.drawn.take(Mark.RELEASE))


def described(error: Exception) -> str:
    """Describe an error as a reason by its type only, since its message may quote the text."""
    if isinstance(error, UnicodeEncodeError | UnicodeDecodeError):
        return f"{type(error).__name__} ({error.encoding}, positions {error.start} to {error.end}: {error.reason})"
    return type(error).__name__


def new_entry(out: Outside) -> Entry:
    entry = Entry(
        f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}",
        datetime.now().astimezone().isoformat(timespec="seconds"),
    )
    if (stamp := out.stamp) is not None:
        entry.mode, entry.version, entry.model = stamp.mode, stamp.version, stamp.model
        entry.precision = stamp.precision
    out.track(entry)
    return entry


def is_chord(down: KeyEvent, other: KeyEvent) -> bool:
    """Return whether another key came early enough in the hold to make a chord, not a dictation."""
    return (other.t - down.t) / NS_PER_S < SHORTEST_PRESS_S


def stray_keys_now(out: Outside, settings: Settings) -> StrayKeys:
    return out.stray_choice() if out.stray_choice else settings.stray_keys


def cancels(kind: KeyKind, stray_keys: StrayKeys) -> bool:
    """Return whether another key that came too late for a chord ends the hold without a paste."""
    return kind is KeyKind.ESCAPE or stray_keys == "cancel"


def hold(
    entry: Entry, down: KeyEvent, recording: Recording, out: Outside, settings: Settings, awake_at_down: int
) -> tuple[End, int, str]:
    """Wait for the release while watching the stream, the key and the clock. Return how, when and why it ended."""
    up_since: int | None = None
    out.dictation_key.trusted = False  # Each hold decides again whether to trust the poll.
    quiet_told = False
    while True:
        out.check_stop()
        event = out.next_key(HOLD_POLL_S)
        now = out.now()
        if event is not None and event.kind is KeyKind.UP:
            short = (event.t - down.t) / NS_PER_S < SHORTEST_PRESS_S
            return (End.IGNORED, event.t, "too short to be a dictation") if short else (End.RELEASED, event.t, "")
        if event is not None and event.kind in ANOTHER_KEY:
            if is_chord(down, event):
                return End.IGNORED, event.t, "another key was pressed with it: a chord, not a dictation"
            if cancels(event.kind, entry.stray_keys):
                return End.CANCELLED, event.t, CANCELLED_WHY if event.kind is KeyKind.ESCAPE else STRAY_WHY
            entry.strays += 1  # A key brushed mid-sentence must not throw the recording away.
        out.clipboard.poll()
        if problem := recording.problem(now):
            return End.FAILED, now, problem
        if (now - down.t) - (out.awake() - awake_at_down) > SLEEP_GAP_S * NS_PER_S:
            return End.FAILED, now, "the Mac slept during the recording"
        if (now - down.t) / NS_PER_S >= settings.max_recording_s:
            return End.RELEASED, now, f"{LIMIT_WHY} {settings.max_recording_s:g} s limit"
        quiet_since = recording.quiet_since()
        if not quiet_told and quiet_since is not None and (now - quiet_since) / NS_PER_S >= NO_VOICE_NOTICE_S:
            quiet_told = True
            out.indicator.notice(*quiet_card(recording.device), NoticeKind.INFO)
        up_since = (up_since or now) if out.dictation_key.up() else None
        if up_since is not None and (now - up_since) / NS_PER_S >= KEY_UP_GRACE_S:
            return End.RELEASED, up_since, "the key-up was missed; the key reads as up"


def let_go(end: End, ended_at: int, recording: Recording, out: Outside, settings: Settings) -> int:
    """End the hold. After a release or a cancel, show Transcribing. After a release, also record the tail.

    Return when the tail ended.
    """

    def transcribing() -> None:
        out.drawn.arm(Mark.RELEASE)
        out.indicator.show(State.TRANSCRIBING)

    recording.release(transcribing if end in {End.RELEASED, End.CANCELLED} else None)
    if end is End.RELEASED:
        out.sleep(max(0.0, settings.release_tail_s - (out.now() - ended_at) / NS_PER_S))
    recording.stop_taking()
    return out.now()


@dataclass
class Closing:
    """Record one close of the stream: when it started, when it returned, and its error."""

    started_ns: int | None = None
    ended_ns: int | None = None
    error: Exception | None = None
    thread: threading.Thread | None = None

    def run(self, recording: Recording, out: Outside, entry: Entry) -> None:
        self.started_ns = out.now()
        try:
            close(recording, out, entry)
        except Exception as error:
            self.error = error
        finally:
            self.ended_ns = out.now()


def close_behind(recording: Recording, out: Outside, entry: Entry) -> Closing:
    """Close the stream on its own thread, because PortAudio's close sleeps for at least 100 ms."""
    closing = Closing()
    closing.thread = threading.Thread(  # The copied context makes its log lines name the dictation.
        target=contextvars.copy_context().run,
        args=(closing.run, recording, out, entry),
        name=CLOSE_THREAD,
        daemon=True,
    )
    closing.thread.start()
    return closing


@dataclass
class Warming:
    """Warm the model up while the key is held, once every WARM_REPEAT_S until `stop`. `last` adds one more."""

    first: tuple[int, int] | None = None
    error: Exception | None = None  # A warm-up that raised is not repeated.
    thread: threading.Thread | None = None
    stopped: threading.Event = field(default_factory=threading.Event)
    last: bool = False

    def run(self, out: Outside) -> None:
        while True:
            self.once(out)
            if self.error is not None or self.stopped.is_set():  # A stop during this warm-up makes it the last.
                return
            if self.stopped.wait(WARM_REPEAT_S):
                if self.last:
                    self.once(out)
                return

    def once(self, out: Outside) -> None:
        # Measure the length on the real clock, because a stand-in `now` skips waits.
        started, began = out.now(), clock_ns()
        try:
            out.warm()
        except Exception as error:
            self.error = error
        finally:
            if self.first is None:
                self.first = (started, started + clock_ns() - began)

    def stop(self, *, last: bool = False) -> None:
        self.last = self.last or last
        self.stopped.set()

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def wait(self) -> None:
        self.stop()
        if self.thread is not None:
            self.thread.join()


def warm_behind(out: Outside) -> Warming:
    """Start the warm-ups on their own thread. The model call waits for them, so the model never runs twice at once."""
    warming = Warming()
    warming.thread = threading.Thread(
        target=contextvars.copy_context().run, args=(warming.run, out), name=WARM_THREAD, daemon=True
    )
    warming.thread.start()
    return warming


def transcribe(entry: Entry, heard: np.ndarray, warming: Warming, out: Outside) -> int:
    """Wait for the warm-up, then call the model, both under one time limit. Return when the text came back."""
    limit = MODEL_LIMIT_S + MODEL_LIMIT_PER_AUDIO_S * len(heard) / SAMPLE_RATE
    with watchdog(limit, hung(out, "the model call", limit, entry)):
        waited = out.now()
        warming.wait()
        started = out.now()
        entry.text = out.transcribe(heard)
        done = out.now()
    entry.pasted = entry.text
    entry.words = len(entry.text.split())
    scrub.texts = (entry.text,)  # From here to the end of `finish`, every log line written blanks the text.
    entry.span("warm_wait", waited, started)
    entry.span("transcription", started, done)
    return done


def look_up(out: Outside) -> Dictionary:
    """Return the dictionary for this dictation, and report once if the file did not load."""
    terms, problem = out.dictionary()
    if problem is not None:
        log.warning("dictionary.refused", why=problem)
        out.indicator.notice(*DICTIONARY_REFUSED, NoticeKind.INFO)
    return terms


def apply_dictionary(entry: Entry, terms: Dictionary, out: Outside) -> str:
    """Apply the dictionary to the model's text. Return a note if it raised, otherwise an empty string."""
    started, problem = out.now(), ""
    try:
        applied = dictionary.apply(terms, entry.text)
    except Exception as error:  # Paste the model's text as it was before the dictionary.
        applied, problem = Applied(entry.text, ()), f"the dictionary failed ({type(error).__name__})"
        log.error("dictionary.failed", error_type=type(error).__name__)
    entry.pasted, entry.changes = applied.text, applied.changes
    entry.words = len(entry.pasted.split())
    scrub.texts = (entry.text, entry.pasted)
    entry.span("dictionary", started, out.now())
    return problem


def ensure_warmed(entry: Entry, warming: Warming, out: Outside) -> None:
    """Wait for the warm-up so that the next dictation never runs the model alongside it."""
    if warming.running():
        with watchdog(MODEL_LIMIT_S, hung(out, "the model warm-up", MODEL_LIMIT_S, entry)):
            warming.wait()
    if warming.first is not None:
        entry.span("warm", *warming.first)
    if warming.error is not None:
        problem = f"the model warm-up failed ({described(warming.error)})"
        entry.reason = "; ".join(note for note in (entry.reason, problem) if note)


def ensure_closed(entry: Entry, recording: Recording, closing: Closing | None, out: Outside) -> None:
    """Wait for the background close to finish, or close the stream here if none was started."""
    if closing is None or closing.thread is None:
        closing = Closing()
        closing.run(recording, out, entry)
    else:
        closing.thread.join()  # The close's watchdog bounds this wait.
    entry.span("mic_close", closing.started_ns, closing.ended_ns)
    if closing.error is not None:
        problem = f"the microphone did not close cleanly ({type(closing.error).__name__})"
        if entry.outcome:
            entry.reason = "; ".join(note for note in (entry.reason, problem) if note)
        else:
            entry.fail(problem)


def close(recording: Recording, out: Outside, entry: Entry) -> None:
    """Close the stream. If closing hangs, keep the dictation and its audio in the history, then exit."""

    def keep_and_exit() -> None:
        if entry.is_dictation and entry.flac is None and recording.blocks:
            with suppress(Exception):  # The exit below must happen whatever fails here.
                encode_audio(entry, recording, out)
        hung(out, "closing the microphone", MIC_CLOSE_LIMIT_S, entry if entry.is_dictation else None)()

    if not recording.closed:
        with watchdog(MIC_CLOSE_LIMIT_S, keep_and_exit):
            recording.close()


def describe(entry: Entry, recording: Recording, ended_at: int) -> None:
    """Copy what the recording measured into the entry."""
    samples = recording.samples()
    entry.device, entry.device_rate_hz, entry.overflows = recording.device, recording.rate, recording.overflows
    entry.levels = levels(samples)
    entry.duration_ms = round(1000 * len(samples) / max(recording.rate, 1), 1)
    entry.span("first_frame", entry.down_ns, recording.first_frame_ns)
    entry.span("recording", recording.first_frame_ns, ended_at)


def encode_audio(entry: Entry, recording: Recording, out: Outside) -> np.ndarray | None:
    """Encode the capture as 16 kHz FLAC in memory.

    Return the samples read back from the FLAC, so the model hears exactly what is kept.
    """
    started = out.now()
    try:
        entry.flac, heard = flac_in_memory(to_16k(recording.samples(), recording.rate))
    except Exception as error:
        entry.fail(f"the audio could not be encoded ({described(error)})", NOT_SAVED)
        return None
    entry.span("encode", started, out.now())
    return heard


def finish(
    entry: Entry,
    recording: Recording | None,
    closing: Closing | None,
    settings: Settings,
    out: Outside,
    *,
    warming: Warming | None,
) -> None:
    """Wrap up the dictation however it ended.

    Wait for the warm-up, close the stream, keep the audio, save the entry and log the dictation.
    """
    out.pausing.resume()  # Every other ending resumes here, before the waits below.
    if warming is not None:
        ensure_warmed(entry, warming, out)
        with suppress(Exception):
            out.free_cache()  # Free it after the paste, since the cache holds up to 0.5 GB while idle.
    try:
        with out.shield():
            if recording is not None:
                ensure_closed(entry, recording, closing, out)
                if entry.is_dictation and entry.flac is None and recording.blocks:
                    encode_audio(entry, recording, out)
            out.pausing.wait()
            if out.pausing.resume_span is not None:
                entry.span("resume", *out.pausing.resume_span)
            if entry.is_dictation:
                kept = record(entry)
                if (error := out.save(kept, entry.flac)) is not None:
                    entry.not_saved = store.error_name(error)
                    log.error("history.write_failed", error_type=type(error).__name__, error_name=entry.not_saved)
                with suppress(Exception):  # A failed menu update must not fail the dictation.
                    out.recorded(kept)
            out.track(None)
    except KeyboardInterrupt:  # Quit arrived during a shielded step, so still log the dictation.
        told(entry, settings, out)
        raise
    told(entry, settings, out)


def told(entry: Entry, settings: Settings, out: Outside) -> None:
    """Log the dictation, then stop scrubbing its text. If logging raises, the text stays scrubbed."""
    if out.tells:
        tell(entry, settings)
    scrub.texts = ()


# Fields that only the loop uses, so the history record leaves them out.
NOT_KEPT = frozenset(
    {
        "pasted",
        "is_dictation",
        "notice",
        "down_ns",
        "held_ns",
        "limited",
        "strays",
        "stray_keys",
        "unread",
        "posted_ns",
        "flac",
        "not_saved",
        "unheard",
        "stopped",
    }
)


def record(entry: Entry) -> dict[str, Any]:
    """Return the entry as its history record, with spans in the order they started."""
    kept = {name: value for name, value in asdict(entry).items() if name not in NOT_KEPT}
    kept["text"] = for_the_clipboard(entry.text or "")[0]  # Replace lone surrogates with U+FFFD.
    # The U+FFFD replacement is one-for-one, so the change offsets still hold.
    kept["changes"] = [asdict(change) for change in entry.changes]
    kept["spans_ms"] = dict(sorted(entry.spans_ms.items(), key=lambda span: span[1]))
    if entry.app is not None:  # Keep the app's name and bundle ID, but not its window number.
        kept["app"] = {"name": entry.app.name, "bundle_id": entry.app.bundle_id}
    return kept


def report(entry: Entry, out: Outside, settings: Settings) -> None:
    """Update the indicator once a dictation is finished. A paste has already shown Rest."""
    indicator, settle = out.indicator, out.presses.settle
    if entry.outcome == Outcome.COPIED:
        settle(State.COPIED)
    elif entry.outcome == Outcome.FAILED:
        settle(State.TROUBLE)
        indicator.notice(*for_mode(entry.notice, entry.mode), NoticeKind.TROUBLE)
    elif entry.unheard is not None:
        settle(State.TROUBLE)
        indicator.notice(*TOO_LATE[entry.unheard], NoticeKind.TROUBLE)
    elif entry.outcome == Outcome.EMPTY and entry.held_ns / NS_PER_S >= QUIET_EMPTY_S:
        settle(State.TROUBLE)
        indicator.notice(*nothing_heard_card(entry.device, entry.mode), NoticeKind.NOTHING_HEARD)
    elif entry.outcome == Outcome.CANCELLED:
        settle(State.REST)
        if not entry.not_saved:  # The card must not say it was saved when it was not.
            indicator.notice(*CANCELLED_CARD, NoticeKind.INFO)
    elif entry.outcome != Outcome.PASTED:
        settle(State.REST)
    if entry.limited and entry.outcome in {Outcome.PASTED, Outcome.COPIED}:
        indicator.notice(*limit_card(settings.max_recording_s), NoticeKind.INFO)


def tell(entry: Entry, settings: Settings) -> None:
    """Log one dictation's outcome and timings. The text never goes in an event."""
    unheard = entry.unheard is not None
    level = logging.ERROR if entry.outcome == Outcome.FAILED else logging.WARNING if unheard else logging.INFO
    log.log(
        level,
        "dictation",
        outcome=str(entry.outcome),
        reason=entry.reason,
        duration_ms=entry.duration_ms,
        timings_ms=entry.timings_ms,
    )
    if not entry.is_dictation:
        return
    first = entry.timings_ms.get("down_to_first_frame")
    if first is not None:  # The wait for the media to pause is not the microphone's.
        first = round(first - entry.timings_ms.get("pause_media", 0.0), SPAN_DIGITS)
    warning_ms = 1000 * settings.mic_start_warning_s
    if first is not None and first > warning_ms:
        log.warning("microphone.slow_start", down_to_first_frame_ms=first, warning_ms=warning_ms)
    if entry.pasted and entry.outcome != Outcome.PASTED:
        WRITER.show_text(entry.pasted)  # This shows the text in the terminal only.


def summary(entries: list[Entry]) -> dict[str, float | int | None]:
    """Return the `run.summary` fields, which are the count and the p50 and p90 latencies."""
    kept = [e for e in entries if e.is_dictation]

    def spread(name: str) -> tuple[float | None, float | None]:
        values = sorted(e.timings_ms[name] for e in kept if name in e.timings_ms)
        if not values:
            return None, None
        return values[(len(values) - 1) // 2], values[max(0, -(-9 * len(values) // 10) - 1)]  # Nearest rank.

    (text_p50, text_p90), (paste_p50, paste_p90) = spread("release_to_text"), spread("release_to_paste")
    return {
        "dictations": len(kept),
        "text_p50_ms": text_p50,
        "text_p90_ms": text_p90,
        "paste_p50_ms": paste_p50,
        "paste_p90_ms": paste_p90,
    }


def hung(out: Outside, what: str, limit_s: float, entry: Entry | None = None) -> Callable[[], None]:
    """Return what a watchdog does when `what` hangs: restore the clipboard, save the entry, log, and exit."""

    def act() -> None:
        try:
            # Do this first, because the exit skips every finally block. The loop's shield is skipped, because
            # after a stop it would raise KeyboardInterrupt on this thread and skip the save below.
            out.clipboard.restore_now(shielded=False)
            if entry is not None:
                entry.fail(f"{what} did not return within {limit_s:.0f} s")
                with suppress(Exception):
                    out.save(record(entry), entry.flac)
            log.error("hang", what=what, limit_s=limit_s)
            with suppress(Exception):
                faulthandler.dump_traceback(all_threads=True)  # Show where each thread waits, as files and lines only.
        finally:
            out.exit_now(EXIT_HUNG)

    return act
