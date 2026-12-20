"""Provide stand-ins for everything outside the process, for the tests and the check. Nothing here calls macOS."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from secretarybird.dictation import Entry, KeyPoll, Outside, clock_ns, dictate
from secretarybird.keys import KeyEvent, KeyKind
from secretarybird.microphone import BLOCK_FRAMES, NS_PER_S, Recording
from secretarybird.paste import App, Desktop
from secretarybird.pause_media import Media, PauseWhen
from secretarybird.saving import SAMPLE_RATE
from secretarybird.stamp import Mode, ModelStamp, Stamp, Version

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from secretarybird.indicator import Indicator
    from secretarybird.settings import Settings


@dataclass
class FakeClock:
    """Keep real time while work runs, but skip every wait."""

    skipped: int = 0
    asleep: int = 0  # How far `now` runs ahead of `awake`.
    listeners: list[Callable[[int], None]] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)  # The fades sleep on their own threads.

    def now(self) -> int:
        return clock_ns() + self.skipped

    def awake(self) -> int:
        return self.now() - self.asleep

    def sleep(self, seconds: float) -> None:
        with self.lock:
            self.skipped += round(seconds * NS_PER_S)
            for listener in list(self.listeners):
                listener(self.now())


@dataclass
class ScriptedKeys:
    """Deliver key events at set times on a `FakeClock`."""

    clock: FakeClock
    events: list[KeyEvent] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)
    stop_at: int | None = None  # Raise KeyboardInterrupt, as Ctrl-C would, at this time after the last event.

    def press(self, at_s: float, for_s: float, *, deliver_up: bool = True) -> KeyEvent:
        down = KeyEvent(KeyKind.DOWN, self.clock.now() + round(at_s * NS_PER_S))
        up = down.t + round(for_s * NS_PER_S)
        self.events += [down, KeyEvent(KeyKind.UP, up)] if deliver_up else [down]
        self.events.sort(key=lambda e: e.t)
        self.spans.append((down.t, up))
        return down

    def next(self, timeout_s: float) -> KeyEvent | None:
        now = self.clock.now()
        if self.events and self.events[0].t <= now + timeout_s * NS_PER_S:
            event = self.events.pop(0)
            self.clock.sleep(max(0, event.t - now) / NS_PER_S)
            return event
        if self.stop_at is not None and not self.events and now >= self.stop_at:
            raise KeyboardInterrupt
        self.clock.sleep(timeout_s)
        return None

    def is_down(self) -> bool:
        now = self.clock.now()
        return any(down <= now < up for down, up in self.spans)


@dataclass
class ClipMicrophone:
    """Act as a microphone that plays `samples` in time with a `FakeClock`, then silence until its close returns."""

    clock: FakeClock
    samples: np.ndarray
    rate: int = 16_000
    start_delay_s: float = 0.08
    close_s: float = 0.0  # How long closing takes, in real time.
    name: str = "stand-in microphone"
    recordings: list[Recording] = field(default_factory=list)
    open_streams: int = 0
    offered: int = 0  # Blocks delivered, whether or not the recording kept them.
    closes: list[int] = field(default_factory=list)

    def open(self, indicator: Indicator) -> Recording:
        start = self.clock.now()
        first = start + round(self.start_delay_s * NS_PER_S)
        sent = 0
        stopped = False

        def feed(now: int) -> None:
            nonlocal sent
            while not stopped and first + (sent + BLOCK_FRAMES) * NS_PER_S // self.rate <= now:
                block = np.zeros(BLOCK_FRAMES, dtype=np.float32)
                chunk = self.samples[sent : sent + BLOCK_FRAMES]
                block[: len(chunk)] = chunk
                self.offered += 1
                recording.feed(block, first + sent * NS_PER_S // self.rate, overflow=False)
                sent += BLOCK_FRAMES

        def close() -> None:
            nonlocal stopped
            time.sleep(self.close_s)
            stopped = True
            self.clock.listeners.remove(feed)
            self.open_streams -= 1
            self.closes.append(self.clock.now())

        recording = Recording(self.name, self.rate, start, lambda: True, close, indicator=indicator)
        self.clock.listeners.append(feed)
        self.recordings.append(recording)
        self.open_streams += 1
        return recording


EDITOR = App("Stand-in editor", "test.stand-in.editor")
STAMP = Stamp(Mode.TERMINAL, Version("0" * 40, dirty=False), ModelStamp("stand-in/model", "stand-in"), "float32")


@dataclass
class MemoryClipboard:
    """Keep the clipboard, the frontmost app and the paste in memory."""

    held: object = "what was on the clipboard before"
    front: App | None = EDITOR
    accessible: bool = True
    own_bundle_id: str | None = None
    changes: int = 0
    pasted: list[object] = field(default_factory=list)

    def write(self, text: str, transient: bool) -> int:
        del transient
        text.encode("utf-8")  # Raise on text that cannot be encoded, as NSPasteboard does.
        self.changes += 1
        self.held = text
        return self.changes

    def restore(self, saved: object) -> None:
        self.changes += 1
        self.held = saved

    def desktop(self) -> Desktop:
        return Desktop(
            frontmost=lambda: self.front,
            accessibility=lambda: self.accessible,
            save=lambda: self.held,
            write=self.write,
            count=lambda: self.changes,
            restore=self.restore,
            post=lambda: self.pasted.append(self.held),
            own_bundle_id=self.own_bundle_id,
        )


@dataclass
class FakeMedia:
    """Act as the Mac's output: its device, what is playing, its volume and the play/pause key.

    Every change is appended to `events`, so a test can check its order against other steps. Pressing the key
    toggles `playing`, as a real press does, so a press that should not happen shows.
    """

    speakers: bool = True  # False when the output is headphones, a Bluetooth device or the like.
    playing: bool = True
    level: float | None = 0.8  # None when the volume cannot be set.
    can_press: bool = True
    events: list[str] = field(default_factory=list)
    broken: set[str] = field(default_factory=set)  # Names of the methods that raise OSError.
    presses: int = 0
    script: list[bool | float | tuple[bool, bool]] = field(
        default_factory=list
    )  # The first listens, then the last repeats.
    lag: int = 0  # Listens after a key press that still hear sound.
    stays_open: bool = False  # True for an app that keeps its output open, silent, after it pauses.
    deaf: bool = False  # True when the sound cannot be heard at all, as without System Audio Recording.
    wrong: str | None = None  # The bundle ID of another app that the key reaches instead of the player.
    other: bool = False  # Whether that other app is playing.
    bundle: str = "com.google.Chrome.helper"
    sleep: Callable[[float], None] = lambda _seconds: None  # A listen takes the time it listens for.
    listens: int = 0
    pressed: bool = False

    def _check(self, name: str) -> None:
        if name in self.broken:
            raise OSError(name)

    def qualifies(self, when: PauseWhen) -> bool:
        self._check("qualifies")
        return when == "always" or self.speakers

    def heard(self) -> bool | float | tuple[bool, bool]:
        self.listens += 1
        if self.script:
            return self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if self.pressed:
            self.events.append("poll")
            if self.lag > 0:
                self.lag -= 1
                return True
        return self.playing or self.other

    @contextmanager
    def hear(self) -> Generator[Callable[[float], list[float]] | None]:
        self._check("hear")
        yield None if self.deaf else self.listen

    def listen(self, seconds: float) -> list[float]:
        self._check("listen")
        self.sleep(seconds)
        heard = self.heard()
        count = max(2, round(seconds / 0.02))
        if isinstance(heard, float):
            return [heard] * count  # A level, in the same units as the tap's samples.
        first, second = heard if isinstance(heard, tuple) else (heard, heard)
        return [0.1 if first else 0.0] * (count // 2) + [0.1 if second else 0.0] * (count - count // 2)

    def players(self) -> frozenset[str]:
        self._check("players")
        return frozenset(
            ([self.bundle] if self.playing or self.stays_open else [])
            + ([self.wrong] if self.other and self.wrong is not None else [])
        )

    def volume(self) -> float | None:
        self._check("volume")
        return self.level

    def set_volume(self, level: float) -> None:
        self._check("set_volume")
        self.level = level
        self.events.append(f"volume {level:.2f}")

    def play_pause(self) -> None:
        self._check("play_pause")
        self.presses += 1
        self.pressed = True
        if self.wrong is not None:
            self.other = not self.other
        else:
            self.playing = not self.playing
        self.events.append("key")

    def media(self) -> Media:
        return Media(
            can_press=lambda: self.can_press,
            qualifies=self.qualifies,
            hear=self.hear,
            players=self.players,
            volume=self.volume,
            set_volume=self.set_volume,
            play_pause=self.play_pause,
        )


def stand_ins(
    samples: np.ndarray, transcribe: Callable[[np.ndarray], str], warm: Callable[[], None] = lambda: None
) -> tuple[Outside, FakeClock, ScriptedKeys, ClipMicrophone, MemoryClipboard]:
    """Return an `Outside` made of stand-ins that plays `samples`, along with each stand-in."""
    clock = FakeClock()
    keys, mic, clipboard = ScriptedKeys(clock), ClipMicrophone(clock, samples), MemoryClipboard()
    out = Outside(
        next_key=keys.next,
        dictation_key=KeyPoll(keys.is_down),
        open_mic=mic.open,
        transcribe=transcribe,
        warm=warm,
        desktop=clipboard.desktop(),
        shield=nullcontext,
        now=clock.now,
        awake=clock.awake,
        sleep=clock.sleep,
        wait=clock.sleep,
        stamp=STAMP,
    )
    return out, clock, keys, mic, clipboard


def dictate_clip(
    samples: np.ndarray, transcribe: Callable[[np.ndarray], str], warm: Callable[[], None], settings: Settings
) -> Entry:
    """Run one dictation of `samples` through `dictation.dictate` without saving anything."""
    out, _, keys, _, clipboard = stand_ins(samples, transcribe, warm)
    out = replace(out, tells=False)
    down = keys.press(0.0, len(samples) / SAMPLE_RATE + 0.1)
    keys.next(0)
    entry = dictate(down, out, settings)
    if clipboard.pasted != [entry.pasted] or clipboard.held != MemoryClipboard().held:
        entry.outcome, entry.reason = "wrong", f"pasted {clipboard.pasted!r}, clipboard left {clipboard.held!r}"
    return entry
