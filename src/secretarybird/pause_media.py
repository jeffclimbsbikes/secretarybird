"""Pause the music or video that is playing while the dictation key is held, and resume it afterwards."""

from __future__ import annotations

import contextvars
import math
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, get_args

from secretarybird.logs import log

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    Listen = Callable[[float], list[float]]  # Measure the sound of the next seconds: the peak of each slice of it.

PauseMedia = Literal["off", "pause", "fade"]
PAUSE_MEDIA = get_args(PauseMedia)
PauseWhen = Literal["speakers", "always"]
PAUSE_WHEN = get_args(PauseWhen)

FADE_S = 0.12
FADE_STEPS = 8
LISTEN_S = (
    0.04  # Each measure of the sound is this long. It must be heard in two, one after the other, or it was a blip.
)
# -50 dBFS: far above an idle stream's noise, below the quietest passages that anyone would call playing.
LOUD = 10 ** (-50 / 20)
VERIFY_S = 3.0  # After the key, wait at most this long for the sound to stop, because a paused app's can decay slowly.
SETTLE_POLL_S = 0.04  # Each look at the sound while waiting for it to stop.
FALLING_DB = 10  # At the cap, a sound this far below its loudest since the key is dying away, not going on.
WAITING_NOTICE_S = 1.0  # After this long a wait for the sound to stop is shown in the pill.
PAUSE_LIMIT_S = 3.5  # The microphone opens after this even if the pause has not returned. It exceeds VERIFY_S.
RESUME_LIMIT_S = 2.0
LOCK_WAIT_S = 1.0  # How long `restore_now`, called from another thread, waits for a volume change in progress.
NS_PER_S = 1_000_000_000
PAUSE_THREAD = "media pause"
RESUME_THREAD = "media resume"


@dataclass(frozen=True)
class Media:
    """Hold everything that pausing touches outside the process, as plain functions."""

    can_press: Callable[[], bool]  # Whether a media key can be posted at all.
    qualifies: Callable[[PauseWhen], bool]  # Whether the default output is one that `when` allows.
    hear: Callable[[], AbstractContextManager[Listen | None]]  # Open a tap on other processes' sound, if it can be.
    players: Callable[[], frozenset[str]]  # The bundle IDs of the processes that have their output open.
    volume: Callable[[], float | None]  # The default output's volume from 0 to 1, or None when it cannot be set.
    set_volume: Callable[[float], None]
    play_pause: Callable[[], None]


NO_MEDIA = Media(
    can_press=lambda: False,
    qualifies=lambda _when: False,
    hear=lambda: nullcontext(None),
    players=frozenset,
    volume=lambda: None,
    set_volume=lambda _level: None,
    play_pause=lambda: None,
)


def loud(levels: list[float]) -> bool:
    return any(level >= LOUD for level in levels)


def heard(listen: Listen) -> Literal["silent", "blip", "playing"]:
    """Return whether sound is playing. A media key toggles, so it is never posted unless sound is heard.

    An app that keeps its output open while paused is silent, so it is not taken for playing. The sound is measured
    twice, so that a short sound such as an alert is not taken for playback, and only a positive first measure pays
    for the second.
    """
    if not loud(listen(LISTEN_S)):
        return "silent"
    return "playing" if loud(listen(LISTEN_S)) else "blip"


def decibels(levels: list[float]) -> int:
    """Return the loudest of `levels` in dBFS, rounded, with digital silence at -120."""
    return round(20 * math.log10(max(max(levels, default=0.0), 1e-6)))


@dataclass
class Peaks:
    """The measures of one stretch of time, kept as their count, loudest and last, so that a long wait stays small."""

    count: int = 0
    loudest: int = -120
    last: int = -120

    def add(self, db: int) -> None:
        self.loudest = db if self.count == 0 else max(self.loudest, db)
        self.last = db
        self.count += 1

    def text(self) -> str:
        return f"n={self.count}, loudest {self.loudest}, last {self.last}" if self.count else "none"


@dataclass
class Decision:
    """What one key-down decided and why, for the `media.decided` line."""

    outcome: str = "error"  # Replaced as soon as it is known. An exception leaves it.
    bundles: frozenset[str] = frozenset()
    before_key: Peaks = field(default_factory=Peaks)
    after_key: Peaks = field(default_factory=Peaks)
    steps_ms: dict[str, float] = field(default_factory=dict)
    capped: bool = False  # The wait after the key ended at its limit, not at silence.
    _into: Peaks | None = None

    def measuring(self, listen: Listen) -> Listen:
        """Return `listen` that also records the peak of each measure."""

        def measure(seconds: float) -> list[float]:
            levels = listen(seconds)
            (self._into or self.before_key).add(decibels(levels))
            return levels

        return measure

    def key_pressed(self) -> None:
        """Count the measures from here on as after the key."""
        self._into = self.after_key


def fade_levels(start: float, end: float, steps: int = FADE_STEPS) -> list[float]:
    """Return the volumes of a fade, in order. The last one is exactly `end`."""
    return [start + (end - start) * n / steps for n in range(1, steps)] + [end]


class Laps:
    """Time the steps of one pause, each in milliseconds since the one before."""

    def __init__(self, now: Callable[[], int]) -> None:
        self._now, self._last = now, now()

    def lap(self) -> float:
        now, last = self._now(), self._last
        self._last = now
        return round((now - last) / 1e6, 1)


class Pausing:
    """Pause the media at a key-down and resume what was paused once the dictation's outcome is known.

    The pause runs on a helper thread because a Core Audio call on a device that is going away can block. The loop
    waits for at most PAUSE_LIMIT_S, and only until the media is silent: after a fade that is when the volume reaches
    zero, and the helper then posts the key, listens for up to VERIFY_S and puts the volume back while the
    microphone opens. Without a fade the loop waits until the sound has stopped, or its verdict is in.
    The resume runs on a helper thread that the loop does not wait for until `wait`, so a fade-in never delays the
    paste.
    """

    def __init__(
        self,
        media: Media,
        sleep: Callable[[float], None],
        now: Callable[[], int],
        waiting: Callable[[], object] = lambda: None,
    ) -> None:
        self._media, self._sleep, self._now, self._waiting = media, sleep, now, waiting  # `waiting`: tell the user
        self._lock = threading.Lock()  # Held for each volume change.
        self._state = threading.Lock()  # Held to decide whether a pause is still wanted, and to press the key.
        self._epoch = 0  # Each `begin` and each `resume` starts a new one, which makes an older pause helper stale.
        self._saved: float | None = None  # The volume to put back while a fade has lowered it.
        self._retired = False  # Set by `restore_now`: no volume changes until the next `begin`.
        self._paused = False  # True while this dictation has paused the media and not yet resumed it.
        self._faded = False
        self._unavailable_said = False
        self._pausing: threading.Thread | None = None
        self._resuming: threading.Thread | None = None
        self.pause_span: tuple[int, int] | None = None
        self.resume_span: tuple[int, int] | None = None

    def begin(self, mode: PauseMedia, when: PauseWhen) -> None:
        """Pause the media if it is playing. Return once it is silent or the limit has passed."""
        with self._state:
            self._epoch += 1
            epoch = self._epoch
        self._retired, self._paused, self._faded = False, False, False
        self.pause_span = self.resume_span = None
        if mode == "off":
            return
        started = self._now()
        try:
            silent = threading.Event()
            thread = threading.Thread(
                target=contextvars.copy_context().run,
                args=(self._pause, mode, when, epoch, silent),
                name=PAUSE_THREAD,
                daemon=True,
            )
            self._pausing = thread
            thread.start()
            heard = silent.wait(WAITING_NOTICE_S)
            if not heard:
                self._waiting()  # The wait is long, so the pill says what it is waiting for.
                heard = silent.wait(PAUSE_LIMIT_S - WAITING_NOTICE_S)
        except Exception as error:
            log.warning("media.failed", what="pause", error_type=type(error).__name__)
            return
        if not heard:
            log.warning("media.slow", what="pause", limit_s=PAUSE_LIMIT_S)
        self.pause_span = (started, self._now())

    def resume(self) -> None:
        """Resume what `begin` paused, if anything, and return at once. Calling it again does nothing."""
        if self._pausing is not None:
            self._pausing.join(PAUSE_LIMIT_S)
        with self._state:  # A pause helper that is still blocked finds its epoch gone and presses nothing.
            paused, self._paused = self._paused, False
            self._epoch += 1
        if not paused:
            return
        try:
            thread = threading.Thread(
                target=contextvars.copy_context().run, args=(self._resume, self._faded), name=RESUME_THREAD, daemon=True
            )
            self._resuming = thread
            thread.start()
        except Exception as error:
            log.warning("media.failed", what="resume", error_type=type(error).__name__)

    def wait(self) -> None:
        """Wait for the resume to finish, for at most RESUME_LIMIT_S."""
        thread, self._resuming = self._resuming, None
        if thread is None:
            return
        thread.join(RESUME_LIMIT_S)
        if thread.is_alive():
            log.warning("media.slow", what="resume", limit_s=RESUME_LIMIT_S)

    def restore_now(self) -> None:
        """Put the volume back if a fade has lowered it, and stop any fade still running.

        A quit or a hang calls this, from any thread.
        """
        self._retired = True
        if not self._lock.acquire(timeout=LOCK_WAIT_S):
            log.warning("media.busy", waited_s=LOCK_WAIT_S)
            return
        try:
            level, self._saved = self._saved, None
            if level is not None:
                self._set(level)
        finally:
            self._lock.release()

    def _pause(self, mode: PauseMedia, when: PauseWhen, epoch: int, silent: threading.Event) -> None:
        laps = Laps(self._now)
        decision = Decision()
        try:
            if not self._media.can_press():
                decision.outcome = "no_accessibility"
                return
            if not self._media.qualifies(when):
                decision.outcome = "output_not_qualifying"
                return
            decision.bundles = self._players()
            with self._media.hear() as listen:
                if listen is None:
                    decision.outcome = "unavailable"
                    self._say_unavailable()
                    return
                measure = decision.measuring(listen)
                found = heard(measure)
                if found != "playing":
                    decision.outcome = found if decision.bundles or found == "blip" else "nothing_outputting"
                    return
                decision.steps_ms["check"] = laps.lap()
                self._press_and_verify(mode, epoch, silent, measure, laps, decision)
        except Exception as error:
            log.warning("media.failed", what="pause", error_type=type(error).__name__)
        finally:
            silent.set()
            self._put_back()
            log.info(
                "media.decided",
                outcome=decision.outcome,
                bundles=",".join(sorted(decision.bundles)),
                before_key=decision.before_key.text(),
                after_key=decision.after_key.text(),
                steps_ms=decision.steps_ms,
                capped=decision.capped,
            )

    def _press_and_verify(
        self,
        mode: PauseMedia,
        epoch: int,
        silent: threading.Event,
        listen: Listen,
        laps: Laps,
        decision: Decision,
    ) -> None:
        before = decision.bundles
        level = self._fade_level(mode == "fade")
        fade = level is not None
        if level is not None:
            self._lower(level)
        if fade:
            decision.steps_ms["fade_down"] = laps.lap()
            silent.set()  # The speakers are silent, so the microphone cannot record the media.
        with self._state:
            # A quit put the volume back, or the dictation moved on while this helper was blocked.
            if self._retired or epoch != self._epoch:
                decision.outcome = "cancelled"
                return
            self._media.play_pause()
            self._paused, self._faded = True, fade
        decision.steps_ms["key"] = laps.lap()
        decision.key_pressed()
        verdict = self._verify(listen, before, silent.set, self._now() + round(VERIFY_S * NS_PER_S))
        silent.set()  # Whatever the verdict, the microphone can open now.
        decision.capped = verdict in {"continues", "falling"}
        decision.steps_ms["settle"] = laps.lap()
        if verdict in {"wrong_target", "continues"}:
            self._undo(before, epoch)
            decision.outcome = "wrong_target"
        else:
            decision.outcome = "paused"
        self._put_back()
        if fade:
            decision.steps_ms["restore"] = laps.lap()

    def _fade_level(self, wanted: bool) -> float | None:
        """Return the volume to fade from, or None, with a log line, when a fade was wanted and cannot be done."""
        level = self._media.volume() if wanted else None
        if wanted and level is None:
            log.info("media.fade_unavailable")
        return level

    def _players(self) -> frozenset[str]:
        try:
            return self._media.players()
        except Exception:
            return frozenset()  # Only the log line names them.

    def _say_unavailable(self) -> None:
        """Say once that nothing can be heard, so that no key is ever posted, instead of saying it at every key-down."""
        if not self._unavailable_said:
            self._unavailable_said = True
            log.warning("media.unavailable")

    def _resume(self, faded: bool) -> None:
        began = self._now()
        try:
            level = self._fade_level(faded)
            if level is not None:
                self._silence(level)
                self._media.play_pause()
                self._ramp(0.0, level)
            else:
                self._media.play_pause()
            log.info("media.resumed", mode="fade" if level is not None else "pause")
        except Exception as error:
            log.warning("media.failed", what="resume", error_type=type(error).__name__)
        finally:
            self._put_back()
            self.resume_span = (began, self._now())

    def _verify(
        self, listen: Listen, before: frozenset[str], open_microphone: Callable[[], object], deadline: int
    ) -> Literal["silent", "falling", "continues", "wrong_target"] | None:
        """Listen after the key and say whether it paused what was playing. None means it could not be measured.

        The microphone opens at the first window of silence, or at any other verdict. A process that was not
        outputting before the key and is audible in two windows in a row means the key reached another app. At
        the deadline, which is VERIFY_S after the key, a sound that is dying away is the paused app's, and a sound that
        goes on at about its level is not. The deadline is in time, not in windows, because a measure can take longer
        than its window.
        """
        loudest, latest = -120, -120
        strange = False
        try:
            for _ in range(math.ceil(VERIFY_S / SETTLE_POLL_S)):
                if self._now() >= deadline:
                    break
                levels = listen(SETTLE_POLL_S)
                if not loud(levels):
                    open_microphone()
                    return "silent"
                if self._players() - before:
                    if strange:
                        return "wrong_target"
                    strange = True
                else:
                    strange = False
                latest = decibels(levels)
                loudest = max(loudest, latest)
        except Exception as error:
            log.warning("media.failed", what="verify", error_type=type(error).__name__)
            return None
        return "falling" if latest <= loudest - FALLING_DB else "continues"

    def _undo(self, before: frozenset[str], epoch: int) -> None:
        """Press the key again, because the sound goes on: the first press reached some other app, or none."""
        after = self._players()
        with self._state:
            if epoch == self._epoch:  # Otherwise the resume has taken over this key.
                if not self._retired:
                    self._media.play_pause()
                self._paused = False
        log.warning("media.wrong_target", bundles=",".join(sorted(after - before or after)))

    def _lower(self, level: float) -> None:
        """Remember `level` as the volume to put back, then fade down to zero."""
        with self._lock:
            self._saved = level
        self._ramp(level, 0.0)

    def _silence(self, level: float) -> None:
        """Remember `level` as the volume to put back, then mute at once, so the resumed media starts silent."""
        with self._lock:
            self._saved = level
            if not self._retired:
                self._media.set_volume(0.0)

    def _ramp(self, start: float, end: float) -> None:
        for step in fade_levels(start, end):
            with self._lock:
                if self._retired:
                    return
                self._media.set_volume(step)
            self._sleep(FADE_S / FADE_STEPS)

    def _put_back(self) -> None:
        with self._lock:
            level, self._saved = self._saved, None
            if level is not None:
                self._set(level)

    def _set(self, level: float) -> None:
        """Set the volume, never raising, because this runs where the volume must be put back whatever happens."""
        try:
            self._media.set_volume(level)
        except Exception as error:
            log.warning("media.failed", what="volume restore", error_type=type(error).__name__)
