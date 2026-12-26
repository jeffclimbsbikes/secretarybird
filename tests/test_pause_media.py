"""Test that media is paused before the microphone opens and resumed once the outcome is known, on stand-ins."""

from __future__ import annotations

import math
import os
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, override

import numpy as np
import pytest

from secretarybird import dictation, pause_media
from secretarybird.dictation import Entry, Outside
from secretarybird.indicator import State
from secretarybird.keys import KeyEvent, KeyKind
from secretarybird.macos import media as mac
from secretarybird.paste import Outcome
from secretarybird.pause_media import Pausing
from secretarybird.settings import Settings
from secretarybird.standins import FakeClock, FakeMedia, MemoryClipboard, ScriptedKeys, stand_ins

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from secretarybird.microphone import Recording

TEXT = "Hello there."
PAUSING = Settings(pause_media="pause")


def tone(seconds: float) -> np.ndarray:
    t = np.arange(round(seconds * 16_000)) / 16_000
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class Shown:
    """Record the pill's states in the same list as the media's events."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def show(self, state: State) -> None:
        self.events.append(f"pill {state}")

    def level(self, value: float) -> None:
        pass

    def notice(self, title: str, detail: str, kind: object = None) -> None:
        pass

    def microphone(self, name: str) -> None:
        pass


@dataclass
class Rig:
    out: Outside
    clock: FakeClock
    keys: ScriptedKeys
    fake: FakeMedia
    events: list[str]
    settings: Settings
    clipboard: MemoryClipboard

    def once(self, hold_s: float = 1.0) -> Entry:
        down = self.keys.press(0.0, hold_s)
        self.keys.next(0)
        return dictation.dictate(down, self.out, self.settings)


def rig(
    settings: Settings = PAUSING, transcribe: Callable[[np.ndarray], str] = lambda _s: TEXT, **media: object
) -> Rig:
    events: list[str] = []
    fake = FakeMedia(events=events, **media)  # ty: ignore[invalid-argument-type]
    out, clock, keys, mic, clipboard = stand_ins(tone(5.0), transcribe)
    fake.sleep = clock.sleep

    def open_mic(indicator: object) -> Recording:
        events.append("mic")
        return mic.open(indicator)  # ty: ignore[invalid-argument-type]

    def post() -> None:
        events.append("paste")
        clipboard.pasted.append(clipboard.held)

    desktop = replace(out.desktop, post=post)
    out = replace(out, media=fake.media(), open_mic=open_mic, desktop=desktop, tells=False, indicator=Shown(events))
    return Rig(out, clock, keys, fake, events, settings, clipboard)


def listening(listen: Callable[[float], list[float]] | None) -> Callable[[], AbstractContextManager[object]]:
    """Return a `Media.hear` that yields `listen`."""
    return lambda: nullcontext(listen)


def keys_of(events: list[str]) -> list[str]:
    return [e for e in events if not e.startswith(("pill", "poll"))]


def test_the_media_is_paused_before_the_microphone_opens_and_resumed_after_the_paste() -> None:
    r = rig()
    entry = r.once()
    assert entry.outcome == Outcome.PASTED
    assert keys_of(r.events) == ["key", "mic", "paste", "key"]
    assert r.fake.playing  # Paused once and resumed once: playing again.


def test_a_pause_setting_saved_between_two_dictations_applies_to_the_next_one() -> None:
    r = rig(settings=Settings())  # Off when the run started.
    choice: list[tuple[str, str]] = [("off", "speakers")]
    r.out = replace(r.out, pause_choice=lambda: choice[0])
    r.once()
    assert r.fake.presses == 0
    choice[0] = ("pause", "speakers")  # Saved in Settings, with no relaunch.
    r.once()
    assert r.fake.presses == 2
    assert r.fake.playing


def test_the_pill_shows_starting_while_the_media_pauses() -> None:
    r = rig()
    r.once()
    assert r.events.index("pill starting") < r.events.index("key") < r.events.index("mic")


def test_a_resume_that_comes_while_the_pause_is_still_settling_takes_over_the_key_and_presses_once(
    said: Callable[[], list[str]],
) -> None:
    release, reached = threading.Event(), threading.Event()
    events: list[str] = []
    fake = FakeMedia(events=events)

    def listen(seconds: float) -> list[float]:
        if fake.pressed:  # The first listen after the key: hold the helper here.
            reached.set()
            release.wait(5.0)
        return fake.listen(seconds)

    pausing = Pausing(replace(fake.media(), hear=listening(listen)), lambda: 0)
    pausing.begin("pause", "speakers")  # Returns at the limit, with the helper still to settle.
    assert reached.wait(2.0)
    assert fake.presses == 1
    threading.Timer(0.05, release.set).start()
    pausing.resume()  # Does not wait for the helper, whose check then hears the resumed media.
    pausing.wait()
    for thread in threading.enumerate():
        if thread.name == pause_media.PAUSE_THREAD:
            thread.join(2.0)
    assert fake.presses == 2
    assert fake.playing
    assert not [line for line in said() if "another app" in line]


def test_a_tap_that_ends_before_the_helper_has_pressed_the_key_resumes_once_after_it() -> None:
    r = rig()
    r.once(0.1)
    assert r.fake.presses == 2
    assert r.fake.playing


def test_nothing_is_done_when_the_setting_is_off() -> None:
    r = rig(Settings())
    entry = r.once()
    assert entry.outcome == Outcome.PASTED
    assert keys_of(r.events) == ["mic", "paste"]
    assert "pause_media" not in entry.timings_ms


def test_nothing_is_pressed_and_the_microphone_is_not_delayed_when_nothing_is_playing() -> None:
    r = rig(playing=False)
    entry = r.once()
    assert r.fake.presses == 0  # A press would start playback.
    assert keys_of(r.events) == ["mic", "paste"]
    assert entry.timings_ms["pause_media"] == pytest.approx(pause_media.LISTEN_S * 1000, abs=30)


def test_headphones_are_left_alone_in_speakers_mode_and_paused_in_always_mode() -> None:
    left = rig(speakers=False)
    left.once()
    assert left.fake.presses == 0
    paused = rig(Settings(pause_media="pause", pause_media_when="always"), speakers=False)
    paused.once()
    assert paused.fake.presses == 2


def test_no_media_key_is_posted_when_the_app_cannot_post_keys() -> None:
    r = rig(can_press=False)
    assert r.once().outcome == Outcome.PASTED
    assert r.fake.presses == 0


def test_the_microphone_opens_only_after_the_sound_has_stopped() -> None:
    r = rig(lag=2)
    r.once()
    polls = [i for i, e in enumerate(r.events) if e == "poll"]
    assert len(polls) == 3  # Two listens that still hear sound, then one that does not.
    assert r.events.index("key") < polls[0] < polls[-1] < r.events.index("mic")


def test_sound_that_goes_on_at_its_level_after_the_key_is_undone_after_the_whole_window() -> None:
    r = rig(lag=99)
    entry = r.once(4.0)  # Held past the 3 s wait.
    assert entry.outcome == Outcome.PASTED
    assert r.events.count("poll") == math.ceil(pause_media.VERIFY_S / pause_media.SETTLE_POLL_S)
    assert r.fake.presses == 2  # The key and its undo, and nothing is resumed after the paste.


def test_the_wait_after_the_key_ends_by_its_deadline_even_when_each_measure_takes_longer_than_its_window() -> None:
    r = rig(lag=99)
    r.fake.sleep = lambda seconds: r.clock.sleep(4 * seconds)  # Each 40 ms window takes 160 ms.
    r.once(4.0)
    polls = r.events.count("poll")
    assert polls <= math.ceil(pause_media.VERIFY_S / (4 * pause_media.SETTLE_POLL_S)) + 1
    assert r.fake.presses == 2  # The verdict is "continues", so the key is undone.


def test_the_microphone_opens_at_the_first_window_of_silence() -> None:
    fake = FakeMedia(script=[True, True, 0.3, 0.2, 0.0])  # Two measures, two loud windows after the key, then silence.
    pausing = Pausing(fake.media(), lambda: 0)
    pausing.begin("pause", "speakers")
    assert fake.listens == 5
    pausing.resume()
    pausing.wait()
    assert fake.presses == 2


def test_the_wait_for_the_sound_to_stop_is_capped_at_three_seconds_and_the_key_is_undone() -> None:
    assert pause_media.VERIFY_S == 3.0
    assert pause_media.PAUSE_LIMIT_S > pause_media.VERIFY_S  # The loop's own wait never cuts the check short.
    fake = FakeMedia(lag=999)
    pausing = Pausing(fake.media(), lambda: 0)
    pausing.begin("pause", "speakers")
    assert fake.listens == 2 + math.ceil(pause_media.VERIFY_S / pause_media.SETTLE_POLL_S)
    pausing.resume()
    pausing.wait()
    assert (fake.presses, fake.playing) == (2, True)


@pytest.fixture
def quick_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pause_media, "WAITING_NOTICE_S", 0.05)


def waiting_pausing(told: list[str], release: threading.Event, *, silent_after_key: bool) -> Pausing:
    fake = FakeMedia()

    def listen(seconds: float) -> list[float]:
        if fake.pressed and not silent_after_key:
            release.wait(5.0)
        return fake.listen(seconds)

    return Pausing(replace(fake.media(), hear=listening(listen)), lambda: 0, lambda: told.append("waiting"))


@pytest.mark.usefixtures("quick_notice")
def test_a_wait_for_the_sound_longer_than_the_notice_delay_shows_the_waiting_notice() -> None:
    told: list[str] = []
    release = threading.Event()
    pausing = waiting_pausing(told, release, silent_after_key=False)
    threading.Timer(0.3, release.set).start()
    pausing.begin("pause", "speakers")
    assert told == ["waiting"]


@pytest.mark.usefixtures("quick_notice")
def test_a_short_wait_for_the_sound_shows_no_notice() -> None:
    told: list[str] = []
    pausing = waiting_pausing(told, threading.Event(), silent_after_key=True)
    pausing.begin("pause", "speakers")
    assert told == []


def test_the_waiting_notice_reaches_the_indicator_with_its_own_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pause_media, "WAITING_NOTICE_S", 0.01)
    cards: list[tuple[str, str, object]] = []

    class Cards(Shown):
        @override
        def notice(self, title: str, detail: str, kind: object = None) -> None:
            cards.append((title, detail, kind))

    r = rig(lag=2)
    r.out = replace(r.out, indicator=Cards(r.events))
    real = r.fake.sleep
    r.fake.sleep = lambda seconds: (time.sleep(0.02), real(seconds))[1]
    r.once(4.0)
    assert [(c[0], c[2]) for c in cards] == [(dictation.WAITING_FOR_AUDIO[0], dictation.NoticeKind.WAITING)]


def test_a_key_let_go_while_the_media_is_pausing_never_opens_the_microphone_and_resumes_once() -> None:
    r = rig(lag=5)  # The sound takes a few windows to stop, and the key goes up in that time.
    entry = r.once(0.1)
    assert entry.outcome == dictation.End.IGNORED
    assert "mic" not in r.events
    assert entry.unheard is None
    assert (r.fake.presses, r.fake.playing) == (2, True)


def test_a_hold_let_go_while_the_media_is_pausing_says_why_nothing_was_pasted() -> None:
    cards: list[tuple[str, str]] = []

    class Cards(Shown):
        @override
        def notice(self, title: str, detail: str, kind: object = None) -> None:
            cards.append((title, detail))

    r = rig(lag=20)  # The sound takes 0.8 s to stop, and the key goes up after 0.5 s.
    r.out = replace(r.out, indicator=Cards(r.events))
    entry = r.once(0.5)
    dictation.report(entry, r.out, r.settings)
    assert entry.outcome == dictation.End.IGNORED
    assert "mic" not in r.events
    assert entry.unheard is dictation.Unheard.MEDIA
    assert cards == [dictation.MEDIA_TOO_LATE]
    assert (r.fake.presses, r.fake.playing) == (2, True)


def level(db: float) -> float:
    return float(10 ** (db / 20))


# The real sequence of a YouTube Short in Chrome: two measures before the key, then four windows after it.
CHROME_DECAY = [level(-35), level(-13), level(-8), level(-9), level(-12), level(-21)]


def test_sound_that_dies_away_slowly_after_the_key_is_the_paused_apps_and_is_not_undone(
    said: Callable[[], list[str]],
) -> None:
    r = rig(script=[*CHROME_DECAY])  # The last level repeats to the end of the window.
    r.once()
    assert r.fake.presses == 2  # The key, and the resume after the paste: no undo.
    assert r.fake.playing
    assert decided(said)[0].startswith(
        f"media: paused; output running: {CHROME}; before the key n=2, loudest -13, last -13, "
        "after n=75, loudest -8, last -21 dBFS"
    )


def test_sound_that_decays_and_then_stops_is_paused_and_the_wait_ends_at_once() -> None:
    r = rig(script=[level(-20), level(-20), level(-10), level(-30), 0.0])
    r.once()
    assert r.fake.presses == 2
    assert r.fake.listens == 5


def test_an_app_that_was_not_outputting_and_is_audible_after_the_key_is_the_wrong_target_at_once() -> None:
    r = rig(wrong="com.spotify.client", script=[0.3])  # Idle Spotify wakes up, and the browser goes on.
    r.once()
    assert r.fake.presses == 2  # The key and its undo, and nothing is resumed.
    assert r.fake.listens == 4  # Two measures before the key and two windows after it.
    assert (r.fake.other, r.fake.playing) == (False, True)


def test_an_app_that_is_audible_for_one_window_only_after_the_key_is_not_undone() -> None:
    r = rig(wrong="com.spotify.client", script=[0.3, 0.3, 0.3, 0.0])  # A short sound of its own, as a ding.
    r.once()
    assert r.fake.presses == 2  # The key and the resume: no undo.


def test_a_resume_that_comes_while_the_sound_is_still_being_checked_presses_once_each() -> None:
    r = rig(script=[*CHROME_DECAY])
    r.once(0.1)  # A tap: it ends while the helper is still listening.
    assert r.fake.presses == 2
    assert r.fake.playing


def test_an_app_that_keeps_its_output_open_but_is_silent_is_not_paused() -> None:
    r = rig(playing=False, stays_open=True)  # Chrome after its video was paused: open stream, no samples.
    entry = r.once()
    assert r.fake.presses == 0
    assert keys_of(r.events) == ["mic", "paste"]
    assert entry.timings_ms["pause_media"] == pytest.approx(pause_media.LISTEN_S * 1000, abs=60)


def test_a_blip_of_sound_is_not_taken_for_playback() -> None:
    r = rig(script=[True, False])  # Heard once, gone 40 ms later: an alert, say.
    r.once()
    assert r.fake.presses == 0
    assert keys_of(r.events) == ["mic", "paste"]


def test_a_pause_costs_one_listen_when_nothing_is_playing() -> None:
    quiet = rig(playing=False)
    entry = quiet.once()
    assert quiet.fake.listens == 1
    assert entry.timings_ms["pause_media"] == pytest.approx(pause_media.LISTEN_S * 1000, abs=60)


def test_sound_that_cannot_be_heard_means_no_pause_and_one_warning_in_the_log(said: Callable[[], list[str]]) -> None:
    r = rig(deaf=True)
    r.once()
    r.once()
    assert r.fake.presses == 0
    assert keys_of(r.events) == ["mic", "paste", "mic", "paste"]
    assert len([line for line in said() if "no sound can be heard" in line]) == 1


def test_the_key_that_started_another_app_is_undone_and_nothing_is_resumed(said: Callable[[], list[str]]) -> None:
    r = rig(wrong="com.spotify.client")  # The sound is from the browser, but the key goes to Spotify.
    r.once()
    assert r.fake.presses == 2  # The key and its undo.
    assert (r.fake.playing, r.fake.other) == (True, False)
    assert keys_of(r.events) == ["key", "key", "mic", "paste"]
    assert [line for line in said() if "com.spotify.client" in line and "undo" in line]


def fail() -> list[float]:
    raise OSError("the tap broke")


def test_a_tap_that_cannot_be_made_or_hangs_means_no_pause_and_the_dictation_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def breaks() -> AbstractContextManager[object]:
        raise TimeoutError("the audio tap did not come up in time")

    r = rig()
    r.out = replace(r.out, media=replace(r.fake.media(), hear=breaks))
    entry = r.once()
    assert (entry.outcome, r.fake.presses) == (Outcome.PASTED, 0)


def test_a_press_that_cannot_be_confirmed_leaves_the_media_paused_and_resumes_it_after() -> None:
    fake = FakeMedia()
    media = replace(fake.media(), hear=listening(lambda seconds: fail() if fake.pressed else fake.listen(seconds)))
    pausing = Pausing(media, lambda: 0)
    pausing.begin("pause", "speakers")
    pausing.resume()
    pausing.wait()
    assert fake.presses == 2
    assert fake.playing


def failing(_samples: np.ndarray) -> str:
    raise ValueError("the model broke")


def interrupted(_samples: np.ndarray) -> str:
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("transcribe", "outcome"),
    [
        (lambda _s: TEXT, Outcome.PASTED),
        (lambda _s: "", Outcome.EMPTY),
        (failing, Outcome.FAILED),
    ],
)
def test_the_media_resumes_once_whatever_the_dictation_came_to(
    transcribe: Callable[[np.ndarray], str], outcome: Outcome
) -> None:
    r = rig(transcribe=transcribe)
    assert r.once().outcome == outcome
    assert r.fake.presses == 2
    assert r.fake.playing


def test_the_media_resumes_when_the_text_is_copied_instead_of_pasted() -> None:
    r = rig()
    r.clipboard.accessible = False
    entry = r.once()
    assert entry.outcome == Outcome.COPIED
    assert (r.fake.presses, r.fake.playing) == (2, True)
    assert keys_of(r.events) == ["key", "mic", "key"]


def test_a_tap_that_is_ignored_resumes_at_once() -> None:
    r = rig()
    entry = r.once(0.1)
    assert entry.outcome == dictation.End.IGNORED
    assert (r.fake.presses, r.fake.playing) == (2, True)
    assert "paste" not in r.events


def test_a_stop_in_the_middle_of_a_dictation_resumes_the_media_before_it_ends() -> None:
    r = rig(transcribe=interrupted)
    with pytest.raises(KeyboardInterrupt):
        r.once()
    assert (r.fake.presses, r.fake.playing) == (2, True)


def test_the_media_is_never_resumed_when_it_was_not_paused() -> None:
    r = rig(playing=False, transcribe=failing)
    r.once()
    assert r.fake.presses == 0
    r.out.pausing.resume()
    r.out.pausing.wait()
    assert r.fake.presses == 0


def test_each_pause_is_resumed_only_once() -> None:
    r = rig()
    r.once()
    r.out.pausing.resume()
    r.out.pausing.wait()
    assert r.fake.presses == 2


@pytest.mark.parametrize("broken", ["qualifies", "hear", "listen", "players", "play_pause"])
def test_a_core_audio_error_never_breaks_the_dictation(broken: str) -> None:
    r = rig(broken={broken})
    entry = r.once()
    assert (entry.outcome, entry.text) == (Outcome.PASTED, TEXT)
    assert r.fake.playing


def test_a_pause_helper_that_unblocks_after_the_dictation_gave_up_on_it_presses_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pause_media, "PAUSE_LIMIT_S", 0.05)
    release = threading.Event()
    fake = FakeMedia()
    media = replace(fake.media(), hear=listening(lambda _seconds: [0.1] * 4 if release.wait(5.0) else []))
    pausing = Pausing(media, lambda: 0)
    started = time.monotonic()
    pausing.begin("pause", "speakers")  # Returns after the limit, with the helper still blocked.
    pausing.resume()  # Gives up on the helper: nothing is known to be paused.
    assert time.monotonic() - started < 2.0
    assert pausing.pause_span is not None
    release.set()
    for thread in threading.enumerate():
        if thread.name == pause_media.PAUSE_THREAD:
            thread.join(2.0)
    pausing.resume()
    pausing.wait()
    assert fake.presses == 0
    assert fake.playing


def test_a_pause_helper_that_unblocks_while_the_dictation_is_still_recording_presses_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pause_media, "PAUSE_LIMIT_S", 0.05)
    release = threading.Event()
    fake = FakeMedia()
    media = replace(fake.media(), hear=listening(lambda _seconds: [0.1] * 4 if release.wait(5.0) else []))
    pausing = Pausing(media, lambda: 0)
    pausing.begin("pause", "speakers")  # Returns after the limit, and the microphone opens.
    release.set()  # The helper unblocks and hears sound before the dictation ends.
    for thread in threading.enumerate():
        if thread.name == pause_media.PAUSE_THREAD:
            thread.join(2.0)
    assert fake.presses == 0
    pausing.resume()
    pausing.wait()
    assert fake.presses == 0
    assert fake.playing


def test_a_press_that_reached_another_app_is_still_undone_after_the_dictation_stopped_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pause_media, "PAUSE_LIMIT_S", 0.05)
    release = threading.Event()
    fake = FakeMedia(wrong="com.spotify.client")  # The key starts another app, which goes on playing.

    def listen(seconds: float) -> list[float]:
        if fake.pressed:
            release.wait(5.0)  # The check after the key outlasts the limit.
        return fake.listen(seconds)

    pausing = Pausing(replace(fake.media(), hear=listening(listen)), lambda: 0)
    pausing.begin("pause", "speakers")  # Returns after the limit with the key already pressed.
    assert (fake.presses, fake.other) == (1, True)
    release.set()
    for thread in threading.enumerate():
        if thread.name == pause_media.PAUSE_THREAD:
            thread.join(2.0)
    assert (fake.presses, fake.other) == (2, False)  # Undone during the recording, not left playing.
    pausing.resume()
    pausing.wait()
    assert fake.presses == 2


def test_resume_does_not_wait_for_a_pause_helper_that_is_still_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pause_media, "PAUSE_LIMIT_S", 0.05)
    release = threading.Event()
    fake = FakeMedia()
    media = replace(fake.media(), hear=listening(lambda _seconds: [0.1] * 4 if release.wait(5.0) else []))
    pausing = Pausing(media, lambda: 0)
    pausing.begin("pause", "speakers")
    monkeypatch.setattr(pause_media, "PAUSE_LIMIT_S", 3.5)
    started = time.monotonic()
    pausing.resume()
    assert time.monotonic() - started < 1.0
    release.set()


def test_a_pause_helper_that_unblocks_after_a_new_dictation_began_presses_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pause_media, "PAUSE_LIMIT_S", 0.05)
    release = threading.Event()
    fake = FakeMedia()
    pausing = Pausing(
        replace(fake.media(), hear=listening(lambda _seconds: [0.1] * 4 if release.wait(5.0) else [])),
        lambda: 0,
    )
    pausing.begin("pause", "speakers")
    pausing.begin("off", "speakers")
    release.set()
    for thread in threading.enumerate():
        if thread.name == pause_media.PAUSE_THREAD:
            thread.join(2.0)
    assert fake.presses == 0


def test_an_undo_that_comes_after_the_resume_took_over_presses_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pause_media, "PAUSE_LIMIT_S", 0.05)
    release = threading.Event()
    calls = [0]

    def listen(_seconds: float) -> list[float]:
        calls[0] += 1
        if calls[0] > 2:
            release.wait(5.0)  # The windows after the key come late.
        return [0.3] * 4

    fake = FakeMedia(wrong="com.spotify.client")
    pausing = Pausing(replace(fake.media(), hear=listening(listen)), lambda: 0)
    pausing.begin("pause", "speakers")
    pausing.resume()  # The key was pressed, so this resumes with a press of its own.
    pausing.wait()
    release.set()
    for thread in threading.enumerate():
        if thread.name == pause_media.PAUSE_THREAD:
            thread.join(2.0)
    assert fake.presses == 2  # The key and the resume. The late undo adds none.


def test_the_wait_for_the_pause_is_not_counted_as_a_slow_microphone(said: Callable[[], list[str]]) -> None:
    entry = Entry("id", "now", timings_ms={"down_to_first_frame": 400.0, "pause_media": 300.0})
    dictation.tell(entry, Settings())
    assert not [line for line in said() if "took" in line]
    entry.timings_ms["pause_media"] = 0.0
    dictation.tell(entry, Settings())
    assert [line for line in said() if "took 400 ms" in line]


@dataclass
class FakeAudio:
    """Stand in for `mac.AudioObjects`: a process list with pids, bundle IDs and output flags."""

    processes: dict[int, tuple[int, str, int]] = field(default_factory=dict)  # object -> (pid, bundle ID, running)

    def objects(self, obj: int, selector: str) -> list[int] | None:
        return list(self.processes)

    def u32(self, obj: int, selector: str, scope: str = "glob") -> int | None:
        if obj == DEVICE:
            return None
        if selector == mac.DEFAULT_OUTPUT:
            return DEVICE
        pid, _bundle, running = self.processes[obj]
        return {mac.PROCESS_PID: pid, mac.PROCESS_OUTPUT: running}[selector]

    def string(self, obj: int, selector: str) -> str | None:
        return "uid" if obj == DEVICE else self.processes[obj][1]


DEVICE = 7
PLAYER = {4: (12, "com.spotify.client", 1)}


def fake_output(processes: dict[int, tuple[int, str, int]], pid: int = 100, **audio: object) -> mac.Output:
    return mac.Output(FakeAudio(processes, **audio), pid=pid)  # ty: ignore[invalid-argument-type]


def test_the_system_sound_server_and_this_process_are_not_other_players() -> None:
    output = fake_output(
        {
            1: (10, "systemsoundserverd", 1),
            2: (100, "com.jacobbeaudin.secretarybird", 1),
            3: (11, "com.apple.systemsoundserverd", 1),
            4: (12, "com.spotify.client", 1),
            5: (13, "com.apple.Music", 0),
        }
    )
    assert output.bundles() == {"com.spotify.client"}
    assert fake_output({1: (10, "systemsoundserverd", 1)}).bundles() == frozenset()


@dataclass
class FakeTap:
    """Stand in for `audio_tap.Tap`: count what is made and torn down."""

    made: list[FakeTap] = field(default_factory=list)
    fail: bool = False
    hold: threading.Event | None = None
    entered: int = 0
    exited: int = 0
    args: tuple[str, list[int]] = ("", [])

    def __call__(self, uid: str, excluded: list[int]) -> FakeTap:
        tap = replace(self, entered=0, exited=0, args=(uid, excluded))
        self.made.append(tap)
        return tap

    def __enter__(self) -> FakeTap:
        if self.hold is not None:
            self.hold.wait(5.0)
        self.entered += 1
        if self.fail:
            raise OSError("no tap")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.exited += 1

    def listen(self, seconds: float) -> list[float]:
        return [0.5] * round(seconds / 0.02)


def taps(monkeypatch: pytest.MonkeyPatch, **options: object) -> FakeTap:
    fake = FakeTap(**options)  # ty: ignore[invalid-argument-type]
    monkeypatch.setattr(mac.audio_tap, "available", lambda: True)
    monkeypatch.setattr(mac.grants, "system_audio_off", lambda: False)
    monkeypatch.setattr(mac.audio_tap, "Tap", fake)
    return fake


def torn_down(fake: FakeTap) -> bool:
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if all(tap.exited == 1 for tap in fake.made):
            return True
        time.sleep(0.01)
    return False


def test_the_tap_leaves_out_this_process_and_the_system_sound_server_and_is_torn_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = taps(monkeypatch)
    output = fake_output({1: (10, "systemsoundserverd", 1), 2: (100, "us", 1), 4: (12, "com.spotify.client", 1)})
    with output.hear() as listen:
        assert listen is not None
        assert listen(0.04) == [0.5, 0.5]
    assert fake.made[0].args == ("uid", [1, 2])
    assert torn_down(fake)


@pytest.mark.parametrize(
    "processes",
    [
        {},
        {1: (10, "systemsoundserverd", 1), 2: (100, "us", 1)},
        {5: (13, "com.apple.Music", 0)},
    ],
)
def test_no_tap_is_made_when_no_other_process_has_its_output_running(
    monkeypatch: pytest.MonkeyPatch, processes: dict[int, tuple[int, str, int]]
) -> None:
    fake = taps(monkeypatch)
    started = time.monotonic()
    with fake_output(processes).hear() as listen:
        assert listen is not None
        assert listen(0.04) == [0.0, 0.0]
    assert fake.made == []
    assert time.monotonic() - started < 0.5


def test_the_tap_is_torn_down_when_the_block_that_used_it_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = taps(monkeypatch)
    with pytest.raises(ValueError, match="boom"), fake_output({}).hear():
        raise ValueError("boom")
    assert torn_down(fake)


@pytest.mark.parametrize("why", ["unsupported", "denied", "not_asked"])
def test_nothing_is_heard_and_no_tap_is_made_without_macos_support_or_the_grant_or_before_it_was_asked(
    monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    fake = taps(monkeypatch)
    monkeypatch.setattr(mac.audio_tap, "available", lambda: why != "unsupported")
    monkeypatch.setattr(mac.grants, "system_audio_off", lambda: why != "unsupported")
    with fake_output(PLAYER).hear() as listen:
        assert listen is None
    assert fake.made == []


def test_a_tap_that_cannot_be_made_is_an_error_for_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    taps(monkeypatch, fail=True)
    with pytest.raises(OSError, match="no tap"), fake_output(PLAYER).hear():
        pytest.fail("the block ran")


def test_a_tap_that_is_slow_to_come_up_is_given_up_on_and_closed_when_it_does_come_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    fake = taps(monkeypatch, hold=release)
    monkeypatch.setattr(mac, "TAP_SETUP_LIMIT_S", 0.05)
    started = time.monotonic()
    with pytest.raises(TimeoutError), fake_output(PLAYER).hear():
        pytest.fail("the block ran")
    assert time.monotonic() - started < 1.0
    release.set()
    assert torn_down(fake)


@pytest.mark.real_core_audio
def test_the_real_output_answers_the_read_only_questions_with_sane_types() -> None:
    output = mac.Output(pid=os.getpid())
    device = output.device()
    assert device is None or isinstance(device, int)
    if device is None:
        return
    transport, source = output.transport(device), output.source(device)
    assert transport is None or len(transport) == 4
    assert source is None or len(source) == 4
    assert isinstance(output.speakers(device), bool)
    assert isinstance(output.qualifies("speakers"), bool)
    assert output.qualifies("always")
    assert all(isinstance(bundle, str) for bundle in output.bundles())


@pytest.mark.real_core_audio
def test_a_test_cannot_post_the_real_media_key() -> None:
    with pytest.raises(AssertionError, match="media key"):
        mac.post_play_pause()


def decided(said: Callable[[], list[str]]) -> list[str]:
    return [line for line in said() if line.startswith("media: ")]


CHROME = "com.google.Chrome.helper"


NONE = "before the key none, after none dBFS"
SILENT = "n=1, loudest -120, last -120"


@pytest.mark.parametrize(
    ("media", "line"),
    [
        ({}, f"paused; output running: {CHROME}; before the key n=2, loudest -20, last -20, after {SILENT} dBFS"),
        (
            {"playing": False, "stays_open": True},
            f"silent; output running: {CHROME}; before the key {SILENT}, after none dBFS",
        ),
        ({"playing": False}, f"nothing_outputting; output running: none; before the key {SILENT}, after none dBFS"),
        ({"speakers": False}, f"output_not_qualifying; output running: none; {NONE}"),
        ({"deaf": True}, f"unavailable; output running: {CHROME}; {NONE}"),
        (
            {"script": [True, False]},
            f"blip; output running: {CHROME}; before the key n=2, loudest -20, last -120, after none dBFS",
        ),
        ({"can_press": False}, f"no_accessibility; output running: none; {NONE}"),
    ],
)
def test_every_dictation_logs_why_the_media_was_or_was_not_paused(
    said: Callable[[], list[str]], media: dict[str, object], line: str
) -> None:
    rig(PAUSING, **media).once()  # ty: ignore[invalid-argument-type]
    (logged,) = decided(said)
    assert logged.startswith(f"media: {line}")


def test_a_key_that_reaches_another_app_is_logged_as_the_wrong_target(said: Callable[[], list[str]]) -> None:
    rig(wrong="com.spotify.client").once()
    assert decided(said)[0].startswith("media: wrong_target; output running: com.google.Chrome.helper;")


def test_nothing_is_logged_about_media_when_the_setting_is_off(said: Callable[[], list[str]]) -> None:
    rig(Settings()).once()
    assert decided(said) == []


def test_the_first_buffers_of_a_new_tap_are_not_counted_as_silence() -> None:
    warm = mac.audio_tap.WARM_S
    assert mac.audio_tap.warm_wait(None, 5.0) == 0.0  # Nothing has come yet: the caller waits for the first buffer.
    assert mac.audio_tap.warm_wait(10.0, 10.0) == pytest.approx(warm)
    assert mac.audio_tap.warm_wait(10.0, 10.0 + warm) == 0.0
    early = [(10.0, 0.0), (10.01, 0.0), (10.05, 0.3)]
    assert mac.audio_tap.chunks(early, began=10.03, seconds=0.04) == [0.0, 0.3]  # Earlier buffers are not counted.


def press_during_the_pause(r: Rig, kind: KeyKind, at_s: float) -> None:
    r.keys.events.append(KeyEvent(kind, r.clock.now() + round(at_s * 1e9)))
    r.keys.events.sort(key=lambda e: e.t)


def test_another_key_brushed_while_the_media_is_pausing_does_not_drop_the_hold() -> None:
    r = rig(lag=20)  # The sound takes 0.8 s to stop.
    press_during_the_pause(r, KeyKind.OTHER, 0.4)
    press_during_the_pause(r, KeyKind.OTHER, 0.6)
    entry = r.once(3.0)
    assert (entry.outcome, r.clipboard.pasted) == ("pasted", [TEXT])
    assert entry.strays == 2


def test_a_release_after_a_brushed_key_still_says_the_media_was_pausing() -> None:
    r = rig(lag=20)
    press_during_the_pause(r, KeyKind.OTHER, 0.4)
    entry = r.once(0.5)
    assert (entry.outcome, entry.unheard) == ("ignored", dictation.Unheard.MEDIA)
    assert "mic" not in r.events


@pytest.mark.parametrize(("kind", "at_s"), [(KeyKind.OTHER, 0.1), (KeyKind.ESCAPE, 0.1), (KeyKind.ESCAPE, 0.5)])
def test_a_chord_or_escape_while_the_media_is_pausing_drops_the_press(kind: KeyKind, at_s: float) -> None:
    r = rig(lag=20)
    press_during_the_pause(r, kind, at_s)
    entry = r.once(3.0)
    assert (entry.outcome, entry.unheard) == ("ignored", None)
    assert "mic" not in r.events
    assert (r.fake.presses, r.fake.playing) == (2, True)


@pytest.mark.parametrize(("stray_keys", "outcome"), [("paste", "pasted"), ("copy", "copied"), ("cancel", "ignored")])
def test_a_late_key_while_the_media_is_pausing_follows_stray_keys(stray_keys: str, outcome: str) -> None:
    r = rig(Settings.model_validate({"pause_media": "pause", "stray_keys": stray_keys}), lag=20)
    press_during_the_pause(r, KeyKind.OTHER, 0.4)
    entry = r.once(3.0)
    assert entry.outcome == outcome
    assert ("mic" in r.events) is (stray_keys != "cancel")
