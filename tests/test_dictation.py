"""Test the dictation loop on stand-ins, covering gestures, recording limits and failures."""

from __future__ import annotations

import io
import json
import signal
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import numpy as np
import pytest
import soundfile as sf

from secretarybird import dictation, dictionary, engine, keys, logs, loop, stamp, standins, startup, store
from secretarybird.dictation import Entry, Outside, summary
from secretarybird.history import Dictation, Recent, RecentEntry, recent_entry
from secretarybird.indicator import DrawSlot, Guarded, Mark, NoticeKind, State
from secretarybird.interrupts import Interrupts
from secretarybird.loop import run
from secretarybird.microphone import BLOCK_FRAMES, Levels, MicrophoneError, Recording, voice_level
from secretarybird.paste import ACCESS_ASK, App
from secretarybird.requests import Request, RequestKind, Via
from secretarybird.settings import Settings
from secretarybird.stamp import Mode
from secretarybird.standins import ClipMicrophone, FakeClock, MemoryClipboard, ScriptedKeys, stand_ins
from tests import support

if TYPE_CHECKING:
    from collections.abc import Callable

    from secretarybird.indicator import Indicator

TEXT = "Hello there."
SECOND = 1_000_000_000


def tone(seconds: float, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(round(seconds * 16_000)) / 16_000
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


@dataclass
class Rig:
    out: Outside
    clock: FakeClock
    keys: ScriptedKeys
    mic: ClipMicrophone
    clipboard: MemoryClipboard
    output: Callable[[], list[str]]
    settings: Settings
    heard: list[np.ndarray] = field(default_factory=list)
    folder: Path | None = None  # The history that the dictations are saved to.
    patch: pytest.MonkeyPatch | None = None

    @property
    def said(self) -> list[str]:
        """Return the console lines so far, or the JSON lines in app mode."""
        return self.output()

    def once(self, hold_s: float = 2.0, *, deliver_up: bool = True) -> Entry:
        down = self.keys.press(0.0, hold_s, deliver_up=deliver_up)
        self.keys.next(0)
        return dictation.dictate(down, self.out, self.settings)

    def at(self, seconds: float, action: Callable[[], None]) -> None:
        """Run `action` once, when the stand-in clock passes `seconds` from now."""
        when = self.clock.now() + round(seconds * SECOND)

        def check(now: int) -> None:
            if now >= when and check in self.clock.listeners:
                self.clock.listeners.remove(check)
                action()

        self.clock.listeners.insert(0, check)

    def records(self) -> list[dict[str, object]]:
        return support.records_in(self.folder) if self.folder is not None else []

    def audio(self, dictation_id: str) -> bytes | None:
        assert self.folder is not None
        return support.audio_in(self.folder, dictation_id)

    def mic_closed(self) -> bool:
        return all(r.closed for r in self.mic.recordings) and self.mic.open_streams == 0


def kept_in(out: Outside, folder: Path) -> Outside:
    return replace(out, save=support.history_in(folder).save)


@pytest.fixture
def rig(tmp_path: Path, said: Callable[[], list[str]], monkeypatch: pytest.MonkeyPatch) -> Rig:
    heard: list[np.ndarray] = []

    def transcribe(samples: np.ndarray) -> str:
        heard.append(samples)
        return TEXT

    out, clock, keys, mic, clipboard = stand_ins(tone(5.0), transcribe)
    return Rig(kept_in(out, tmp_path), clock, keys, mic, clipboard, said, Settings(), heard, tmp_path, monkeypatch)


def model(rig: Rig, transcribe: Callable[[np.ndarray], str]) -> None:
    rig.out = replace(rig.out, transcribe=transcribe)


def test_a_hold_is_kept_before_it_is_transcribed_then_pasted_and_saved(rig: Rig) -> None:
    entry = rig.once(2.0)
    stored = rig.audio(entry.id)
    assert stored is not None
    assert stored == entry.flac
    assert np.array_equal(rig.heard[0], sf.read(io.BytesIO(stored), dtype="float32")[0])
    assert (entry.outcome, entry.text, rig.clipboard.pasted) == ("pasted", TEXT, [TEXT])
    assert rig.clipboard.held == MemoryClipboard().held
    assert rig.mic_closed()
    [line] = rig.records()
    assert "audio" not in line
    assert line["app"] == {"name": "Stand-in editor", "bundle_id": "test.stand-in.editor"}
    assert line["words"] == 2
    assert set(line["timings_ms"]) == {  # ty: ignore[invalid-argument-type]
        "down_to_first_frame",
        "release_to_captured",
        "encode",
        "warm_up",
        "warm_wait",
        "transcription",
        "dictionary",
        "release_to_text",
        "release_to_paste",
        "mic_close",
    }
    assert 2.2 < entry.duration_ms / 1000 < 2.4  # The hold minus the start delay, plus the tail.
    assert rig.said[0].startswith("pasted  [rec ")


def test_each_record_carries_the_runs_stamp_at_its_top_level(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("git runs once at start-up, never per dictation")

    monkeypatch.setattr(stamp, "git", no_git)
    rig.once(2.0)
    rig.once(2.0)
    for line in rig.records():
        assert line["mode"] == "terminal"
        assert line["version"] == {"commit": "0" * 40, "dirty": False, "app": None}
        assert line["model"] == {"repo": "stand-in/model", "revision": "stand-in"}
        assert line["precision"] == "float32"
        assert "stamp" not in line


@pytest.mark.parametrize(
    ("hold_s", "start_delay_s", "reason"),
    [(0.2, 0.08, "too short"), (0.35, 0.5, dictation.UNHEARD_WHY)],
)
def test_a_tap_or_a_press_with_no_audio_does_nothing(
    rig: Rig, hold_s: float, start_delay_s: float, reason: str
) -> None:
    rig.mic.start_delay_s = start_delay_s
    entry = rig.once(hold_s)
    assert not entry.is_dictation
    assert reason in entry.reason
    assert (rig.records(), rig.heard, rig.clipboard.pasted) == ([], [], [])
    assert rig.mic_closed()
    assert len(rig.said) == 1


@pytest.mark.parametrize("at_s", [0.05, 0.29])
def test_another_key_early_in_the_hold_makes_a_chord_not_a_dictation(rig: Rig, at_s: float) -> None:
    other_key(rig, at_s)
    entry = rig.once(2.0)
    assert not entry.is_dictation
    assert "chord" in entry.reason
    assert (rig.heard, rig.records(), rig.clipboard.pasted) == ([], [], [])


@pytest.mark.parametrize("at_s", [[0.31], [1.0], [0.5, 1.0, 1.02, 1.9]])
def test_another_key_later_in_the_hold_does_not_end_the_recording(rig: Rig, at_s: list[float]) -> None:
    for at in at_s:
        other_key(rig, at)
    entry = rig.once(2.0)
    assert (entry.outcome, rig.clipboard.pasted) == ("pasted", [TEXT])
    assert entry.duration_ms > 1800  # The audio after the stray keys is kept.
    assert rig.records()[0]["reason"] == f"kept recording through other key-downs ({len(at_s)})"


def test_a_modifier_brushed_during_the_hold_leaves_the_release_to_end_it(rig: Rig) -> None:
    fn, shift = keys.DICTATION_KEYS["fn"], keys.DICTATION_KEYS["left_shift"]

    def flags_changed(keycode: int, flags: int) -> keys.KeyKind | None:
        return keys.classify(keys.FLAGS_CHANGED, keycode, flags, keys.HID_SYSTEM_STATE, fn)

    held = fn.mask | shift.mask | keys.SHIFT
    pressed, let_go = flags_changed(shift.keycode, held), flags_changed(shift.keycode, fn.mask)
    released = flags_changed(fn.keycode, shift.mask | keys.SHIFT)  # The dictation key goes up with Shift held.
    assert (pressed, let_go, released) == (keys.KeyKind.OTHER, None, keys.KeyKind.UP)
    other_key(rig, 1.0)
    entry = rig.once(2.0)
    assert (entry.outcome, rig.clipboard.pasted) == ("pasted", [TEXT])
    assert 2000 <= entry.spans_ms["recording"][1] < 2100  # Ended by the key-up, not by the poll's grace.


def test_a_stray_key_that_changes_the_window_copies_instead_of_pasting(rig: Rig) -> None:
    other_key(rig, 1.0)
    change_focus(rig)
    entry = rig.once(2.0)
    assert entry.outcome == "copied"
    assert entry.reason.startswith("kept recording through other key-downs (1); ")


def test_another_key_during_a_hold_gives_no_joining_space(rig: Rig) -> None:
    rig.keys.press(0.5, 1.0)
    rig.keys.press(3.5, 1.0)
    other_key(rig, 4.0)
    run_until(rig, 9)
    assert rig.clipboard.pasted == [TEXT, TEXT]


@pytest.mark.parametrize(("at_s", "outcomes"), [(3.4, ["pasted"]), (4.5, ["pasted", "pasted"])])
def test_another_key_with_a_press_made_while_busy_drops_it_only_if_it_made_a_chord(
    rig: Rig, at_s: float, outcomes: list[str]
) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(2.0)
        return TEXT

    model(rig, slow)
    rig.keys.press(0.5, 2.0)
    rig.keys.press(3.3, 4.0)  # Pressed while the first dictation is transcribed, and still held after it.
    other_key(rig, at_s)  # Both times are before the loop is free.
    assert [e.outcome for e in run_until(rig, 16)] == outcomes


def test_silence_gives_an_empty_transcript_and_nothing_is_pasted(rig: Rig) -> None:
    model(rig, lambda _samples: "")
    entry = rig.once(1.0)
    assert entry.outcome == "empty"
    assert rig.clipboard.pasted == []
    assert rig.clipboard.changes == 0
    assert rig.records()[0]["outcome"] == "empty"


def test_a_microphone_that_delivers_only_zeros_fails_without_transcribing(rig: Rig) -> None:
    rig.mic.samples = np.zeros(16_000 * 5, dtype=np.float32)
    entry = rig.once(1.0)
    assert entry.outcome == "failed"
    assert "Microphone access" in entry.reason
    assert rig.heard == []


def test_a_slow_microphone_start_is_warned_about(rig: Rig) -> None:
    rig.mic.start_delay_s = 0.4
    rig.once(2.0)
    assert any(line.startswith("warning: the microphone took 4") for line in rig.said)


def test_a_missed_key_up_is_found_by_reading_the_key(rig: Rig) -> None:
    entry = rig.once(1.5, deliver_up=False)
    assert entry.outcome == "pasted"
    assert "key-up was missed" in entry.reason
    assert entry.duration_ms < 2300  # The hold, plus the poll's grace and the tail.
    assert rig.mic_closed()


def test_a_key_poll_that_never_sees_the_key_down_cannot_end_the_recording(rig: Rig) -> None:
    rig.out = replace(rig.out, dictation_key=dictation.KeyPoll(lambda: False))
    entry = rig.once(3.0)
    assert entry.outcome == "pasted"
    assert entry.reason == ""
    assert entry.duration_ms > 3000


def test_a_recording_stops_at_the_longest_length(rig: Rig) -> None:
    rig.settings = Settings(max_recording_s=2.0)
    entry = rig.once(30.0)
    assert entry.outcome == "pasted"
    assert "2 s limit" in entry.reason
    assert entry.duration_ms < 2500


def test_a_microphone_that_never_starts_fails_cleanly(rig: Rig) -> None:
    rig.mic.start_delay_s = 60.0
    entry = rig.once(10.0)
    assert entry.outcome == "failed"
    assert "no audio within 3 s" in entry.reason
    assert rig.mic_closed()
    assert rig.audio(entry.id) is None


def test_a_microphone_that_cannot_open_fails_the_dictation(rig: Rig) -> None:
    def refuse(_indicator: Indicator) -> Recording:
        raise MicrophoneError("no input device")

    rig.out = replace(rig.out, open_mic=refuse)
    entry = rig.once(1.0)
    assert entry.outcome == "failed"
    assert "could not be opened" in entry.reason


def lose_stream(rig: Rig) -> None:
    rig.mic.recordings[-1].lost = "the input stream ended (device lost or in error)"


def change_device(rig: Rig) -> None:
    rig.mic.recordings[-1].still_default = lambda: False


def sleep_the_mac(rig: Rig) -> None:
    rig.clock.asleep += 30 * SECOND
    rig.clock.skipped += 30 * SECOND


@pytest.mark.parametrize(
    ("interrupt", "reason"),
    [(lose_stream, "stream ended"), (change_device, "device changed"), (sleep_the_mac, "slept")],
)
def test_a_recording_cut_short_is_saved_and_failed_never_transcribed(
    rig: Rig, interrupt: Callable[[Rig], None], reason: str
) -> None:
    rig.at(1.0, lambda: interrupt(rig))
    entry = rig.once(4.0)
    assert entry.outcome == "failed"
    assert reason in entry.reason
    assert entry.flac is not None
    assert rig.audio(entry.id) == entry.flac
    assert (rig.heard, rig.clipboard.pasted) == ([], [])
    assert rig.mic_closed()


def test_nothing_in_the_history_folder_holds_the_text_the_audio_or_a_sqlite_header(rig: Rig) -> None:
    assert rig.folder is not None
    sentinel = "Quartz zebra sentinel 5521 in the history"
    model(rig, lambda _samples: sentinel)
    before = set(Path(tempfile.gettempdir()).iterdir())
    entry = rig.once(2.0)
    assert entry.flac is not None
    markers = (sentinel.encode(), sentinel.encode("utf-16-le"), b"fLaC", b"SQLite format 3", entry.flac[:64])
    found = sorted(p.name for p in rig.folder.iterdir())
    assert set(found) <= {store.DB_FILE, f"{store.DB_FILE}-wal", f"{store.DB_FILE}-shm"}
    for name in found:
        assert not [m for m in markers if m in (rig.folder / name).read_bytes()], name
    assert set(Path(tempfile.gettempdir()).iterdir()) == before


def test_a_record_with_a_level_json_cannot_hold_is_saved_with_its_text_and_audio(rig: Rig) -> None:
    assert rig.patch is not None
    rig.patch.setattr(dictation, "levels", lambda _samples: Levels(float("nan"), float("-inf"), 0))
    entry = rig.once(2.0)
    assert (entry.outcome, entry.not_saved) == ("pasted", "")
    [line] = rig.records()
    assert line["text"] == TEXT
    assert line["levels"] == {"peak": None, "rms_dbfs": None, "clipped": 0}
    assert rig.audio(entry.id) == entry.flac


def test_late_text_is_copied_not_pasted(rig: Rig) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(11.0)
        return TEXT

    model(rig, slow)
    entry = rig.once(1.0)
    assert entry.outcome == "copied"
    assert "more than 10 s after the release" in entry.reason
    assert (rig.clipboard.pasted, rig.clipboard.held) == ([], TEXT)
    assert rig.said[0].startswith("copied: press Cmd+V")
    assert rig.said[-1] == f"  {TEXT}"


def test_the_longest_release_tail_alone_never_makes_the_text_late(rig: Rig) -> None:
    rig.settings = Settings(release_tail_s=10.0)
    entry = rig.once(1.0)
    assert (entry.outcome, entry.reason, rig.clipboard.pasted) == ("pasted", "", [TEXT])


def test_a_click_into_another_window_of_the_same_app_in_the_hold_copies_and_keeps_no_window(rig: Rig) -> None:
    rig.at(1.0, lambda: setattr(rig.clipboard, "front", replace(standins.EDITOR, window=2)))
    entry = rig.once(2.0)
    assert (entry.outcome, entry.reason) == ("copied", "the front window of Stand-in editor changed")
    assert (rig.clipboard.pasted, rig.clipboard.held) == ([], TEXT)
    [record] = rig.records()
    assert record["app"] == {"name": standins.EDITOR.name, "bundle_id": standins.EDITOR.bundle_id}


def test_in_app_mode_a_copied_text_is_never_printed(rig: Rig) -> None:
    logs.configure(Mode.APP)
    change_focus(rig)  # The text is copied because the frontmost app changed during the hold.
    entry = rig.once(2.0)
    assert (entry.outcome, rig.clipboard.held) == ("copied", TEXT)
    [line] = [json.loads(line) for line in rig.said]
    assert (line["event"], line["outcome"], line["dictation"]) == ("dictation", "copied", entry.id)
    assert str(line["reason"]).startswith("the frontmost app changed")
    assert all(TEXT not in line for line in rig.said)
    [record] = rig.records()
    assert record["text"] == TEXT


def test_an_encoder_that_fails_fails_the_dictation_and_writes_no_file(rig: Rig) -> None:
    refuse_the_save(rig)
    before = set(Path(tempfile.gettempdir()).iterdir())
    entry = rig.once(1.0)
    assert entry.outcome == "failed"
    assert "the audio could not be encoded (ValueError)" in entry.reason
    assert entry.notice == dictation.NOT_SAVED
    assert rig.heard == []
    [line] = rig.records()  # The record is kept without audio.
    assert rig.audio(str(line["id"])) is None
    assert set(Path(tempfile.gettempdir()).iterdir()) == before


def test_a_dictation_the_history_cannot_take_stays_in_memory_with_one_card_and_is_saved_next(rig: Rig) -> None:
    assert rig.folder is not None
    for path in rig.folder.glob(f"{store.DB_FILE}*"):
        path.chmod(0o400)
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen)
    rig.keys.press(0.5, 1.0)
    rig.keys.press(5.0, 1.0)
    rig.keys.stop_at = rig.clock.now() + 8 * SECOND
    entries: list[Entry] = []
    logged = support.Logged()
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.not_saved for e in entries] == ["SQLITE_READONLY", "SQLITE_READONLY"]
    cards = [c for c in seen.calls if c[0] == "notice" and c[1] == dictation.not_saved_card("")[0]]
    # The card shows once per run.
    assert cards == [("notice", *dictation.not_saved_card("SQLITE_READONLY"), NoticeKind.INFO)]
    failed = [fields for _level, event, fields in logged.lines if event == "history.write_failed"]
    assert failed[0] == {"error_type": "OperationalError", "error_name": "SQLITE_READONLY"}
    assert TEXT not in repr(logged.lines)
    for path in rig.folder.glob(f"{store.DB_FILE}*"):
        path.chmod(0o600)
    rig.once(1.0)
    assert [r["id"] for r in rig.records()] == [*(e.id for e in entries), rig.records()[-1]["id"]]


def test_an_error_in_the_model_fails_one_dictation_and_the_loop_goes_on(rig: Rig) -> None:
    calls: list[int] = []

    def flaky(_samples: np.ndarray) -> str:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("metal went away")
        return TEXT

    model(rig, flaky)
    rig.keys.press(0.5, 1.0)
    rig.keys.press(5.0, 1.0)
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.outcome for e in entries] == ["failed", "pasted"]
    # Only the type is kept, because the message could quote the text.
    assert entries[0].reason == "unexpected error: RuntimeError"
    assert all(rig.audio(e.id) is not None for e in entries)
    assert rig.mic_closed()


def test_ctrl_c_or_a_closed_terminal_mid_recording_closes_the_microphone_and_saves(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    class HungUp:
        def write(self, _text: str) -> int:
            raise OSError(5, "Input/output error")

        def flush(self) -> None:
            raise OSError(5, "Input/output error")

    monkeypatch.setattr(sys, "stdout", HungUp())
    interrupts = Interrupts()
    rig.out = replace(rig.out, shield=interrupts.shield)
    rig.at(1.0, lambda: interrupts.handle(signal.SIGHUP, None))
    with pytest.raises(KeyboardInterrupt):
        rig.once(4.0)
    assert rig.mic_closed()
    [line] = rig.records()
    assert line["outcome"] == "failed"
    assert "stopped" in str(line["reason"])
    assert rig.audio(str(line["id"])) is not None


def test_a_hung_model_call_says_so_and_exits(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dictation, "MODEL_LIMIT_S", 0.05)
    monkeypatch.setattr(dictation, "MODEL_LIMIT_PER_AUDIO_S", 0.0)
    exited = threading.Event()
    codes: list[int] = []

    def exit_now(code: int) -> None:
        codes.append(code)
        exited.set()

    def stuck(_samples: np.ndarray) -> str:
        exited.wait(5.0)
        return TEXT

    rig.out = replace(rig.out, transcribe=stuck, exit_now=exit_now)
    rig.once(1.0)
    assert codes == [dictation.EXIT_HUNG]
    assert any("the model call did not return" in line for line in rig.said)
    assert rig.records()[0]["outcome"] == "failed"


def test_a_hang_with_a_restore_pending_gives_the_clipboard_back_before_it_exits(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dictation, "MODEL_LIMIT_S", 0.05)
    monkeypatch.setattr(dictation, "MODEL_LIMIT_PER_AUDIO_S", 0.0)
    exited = threading.Event()
    held_at_exit: list[object] = []
    calls = 0

    def exit_now(_code: int) -> None:
        held_at_exit.append(rig.clipboard.held)
        exited.set()

    def second_hangs(_samples: np.ndarray) -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            held_at_hang.append(rig.clipboard.held)
            exited.wait(5.0)
        return TEXT

    held_at_hang: list[object] = []
    rig.settings = Settings(restore_delay_s=5.0)  # The first restore is still due when the hang starts.
    rig.out = replace(rig.out, transcribe=second_hangs, exit_now=exit_now)
    rig.keys.press(0.5, 1.0)
    rig.keys.press(2.0, 1.0)
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, [])
    assert held_at_hang == [TEXT]
    assert held_at_exit == [MemoryClipboard().held]


def test_a_hang_after_a_stop_with_a_restore_pending_still_saves_and_logs_before_it_exits(rig: Rig) -> None:
    interrupts = Interrupts()
    codes: list[int] = []
    rig.out = replace(rig.out, shield=interrupts.shield, exit_now=codes.append)
    rig.out.clipboard.paste(TEXT, standins.EDITOR, copy_reason="", restore_delay_s=5.0)
    assert rig.out.clipboard.pending is not None  # The restore is still due when the hang is found.
    entry = dictation.new_entry(rig.out)
    interrupts.stop()
    raised: list[BaseException] = []

    def on_the_watchdogs_thread() -> None:
        try:
            dictation.hung(rig.out, "the model call", 1.0, entry)()
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=on_the_watchdogs_thread)
    thread.start()
    thread.join()
    assert (raised, codes) == ([], [dictation.EXIT_HUNG])
    assert rig.clipboard.held == MemoryClipboard().held
    assert [record["id"] for record in rig.records()][-1] == entry.id
    assert any("the model call did not return" in line for line in rig.said)


UNENCODABLE = "Hello \ud800 there."  # A lone surrogate, which UTF-8 cannot encode.


def test_a_text_that_cannot_be_encoded_is_kept_pasted_and_the_loop_goes_on(rig: Rig) -> None:
    texts = [UNENCODABLE, TEXT]
    model(rig, lambda _samples: texts.pop(0))
    logs.configure(Mode.APP)  # Every line goes to the log.
    rig.keys.press(0.5, 1.0)
    rig.keys.press(5.0, 1.0)
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.outcome for e in entries] == ["pasted", "pasted"]
    assert [r["text"] for r in rig.records()] == ["Hello \ufffd there.", TEXT]  # The text that the clipboard accepted.
    # Joined, because it went to the same app soon after.
    assert rig.clipboard.pasted == ["Hello \ufffd there.", f" {TEXT}"]
    assert entries[0].reason == (
        "1 character of the text could not be encoded as UTF-8 and was written to the clipboard as U+FFFD"
    )
    assert all("Hello" not in line for line in rig.said)


def test_a_text_that_cannot_be_encoded_is_printed_escaped_in_the_terminal(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="utf-8"))  # Strict, as a terminal's stdout is.
    model(rig, lambda _samples: UNENCODABLE)
    change_focus(rig)  # Copied, so the terminal shows the text.
    entry = rig.once(1.0)
    assert entry.outcome == "copied"
    assert raw.getvalue().decode().endswith("  Hello \\ud800 there.\n")
    assert rig.records()[0]["text"] == "Hello \ufffd there."  # The history keeps what UTF-8 can hold.


@pytest.mark.parametrize(
    ("encoding", "line", "shown"),
    [("ascii", "caf\u00e9", "caf\\xe9"), ("latin-1", "\u20ac 5", "\\u20ac 5"), ("utf-8", "a\udcffb", "a\\udcffb")],
)
def test_a_line_the_terminal_cannot_encode_is_printed_with_escapes(
    monkeypatch: pytest.MonkeyPatch, encoding: str, line: str, shown: str
) -> None:
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding=encoding))
    logs.WRITER.msg(line)
    assert raw.getvalue().decode(encoding) == f"{shown}\n"


def test_an_encoding_error_is_described_without_the_text(rig: Rig) -> None:
    def refuse(_samples: np.ndarray) -> str:
        raise UnicodeEncodeError("utf-8", UNENCODABLE, 6, 7, "surrogates not allowed")

    model(rig, refuse)
    entry = rig.once(1.0)
    assert entry.outcome == "failed"
    assert entry.reason == "unexpected error: UnicodeEncodeError (utf-8, positions 6 to 7: surrogates not allowed)"
    assert rig.records()[0]["reason"] == entry.reason


def test_a_press_while_the_last_dictation_is_being_finished_is_ignored_with_one_line(rig: Rig) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(1.5)
        return TEXT

    model(rig, slow)
    rig.keys.press(0.5, 2.0)
    rig.keys.press(3.3, 0.8)  # Pressed and released while the first dictation is transcribed.
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.outcome for e in entries] == ["pasted"]
    assert rig.said[-1] == "ignored a press made while the last dictation was being finished: hold the key again"


def test_a_key_poll_is_trusted_to_read_up_only_once_it_has_read_the_key_down() -> None:
    poll = dictation.KeyPoll(iter([False, False, True, False]).__next__)
    assert [poll.up() for _ in range(4)] == [False, False, False, True]


@pytest.mark.parametrize("blind", [False, True])
def test_a_press_held_through_the_last_dictation_is_dictated_next_even_with_a_blind_poll(
    rig: Rig, *, blind: bool
) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(1.5)
        return TEXT

    model(rig, slow)
    if blind:  # Reads the key as up while it is held, as happens after a relaunch.
        rig.out = replace(rig.out, dictation_key=dictation.KeyPoll(lambda: False))
    rig.keys.press(0.5, 2.0)
    rig.keys.press(3.3, 3.0)  # Pressed while the first dictation is transcribed, and still held after it.
    rig.keys.stop_at = rig.clock.now() + 15 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.outcome for e in entries] == ["pasted", "pasted"]


def test_a_press_made_while_busy_whose_key_up_was_missed_is_refused(rig: Rig) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(1.5)
        return TEXT

    model(rig, slow)
    rig.keys.press(0.5, 2.0)
    # Released before the first dictation is done, so the poll reads the key as up.
    rig.keys.press(3.3, 0.5, deliver_up=False)
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.outcome for e in entries] == ["pasted"]
    assert rig.said[-1] == "ignored a press made while the last dictation was being finished: hold the key again"


def test_the_summary_gives_the_median_and_90th_percentile() -> None:
    entries = [Entry(str(n), "", timings_ms={"release_to_text": n, "release_to_paste": n + 5}) for n in range(1, 11)]
    entries.append(Entry("ignored", "", is_dictation=False, timings_ms={"release_to_text": 999}))
    fields = summary(entries)
    assert fields == {
        "dictations": 10,
        "text_p50_ms": 5,
        "text_p90_ms": 9,
        "paste_p50_ms": 10,
        "paste_p90_ms": 14,
    }
    assert logs.console("run.summary", **fields) == (
        "10 dictations; release to text p50 5 ms, p90 9 ms; release to paste p50 10 ms, p90 14 ms"
    )
    assert logs.console("run.summary", **summary([])) == ("0 dictations; release to text none; release to paste none")


HEARD = "We ship the former IM fix in pie test."
FIXED = "We ship the 400 IM fix in pytest."
TERMS = dictionary.check(
    [dictionary.Term("400 IM", ("former IM",)), dictionary.Term("pytest", ("pie test",), replace_common=True)]
)


def test_the_dictionary_changes_the_text_pasted_and_the_history_keeps_the_models_text_and_each_change(
    rig: Rig,
) -> None:
    model(rig, lambda _samples: HEARD)
    rig.out = replace(rig.out, dictionary=lambda: (TERMS, None))
    entry = rig.once(2.0)
    assert (entry.outcome, rig.clipboard.pasted) == ("pasted", [FIXED])
    [line] = rig.records()
    assert line["text"] == HEARD  # Corrections hold offsets into the model's text.
    assert line["changes"] == [
        {"start": 12, "end": 21, "heard": "former IM", "written": "400 IM", "tier": 2},
        {"start": 29, "end": 37, "heard": "pie test", "written": "pytest", "tier": 2},
    ]
    assert line["words"] == 8  # Counted in the pasted text.
    assert "pasted" not in line
    assert "dictionary" in line["timings_ms"]  # ty: ignore[unsupported-operator]
    made = Dictation.from_record(line)
    assert made is not None
    assert recent_entry(made).text == FIXED  # Paste last pastes what was pasted the first time.


def test_a_dictionary_that_raises_pastes_the_models_text_and_says_so_by_its_type(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_terms: object, text: str) -> None:
        raise RuntimeError(text)

    model(rig, lambda _samples: HEARD)
    rig.out = replace(rig.out, dictionary=lambda: (TERMS, None))
    monkeypatch.setattr(dictionary, "apply", broken)
    logged = support.Logged()
    entry = rig.once(2.0)
    assert (entry.outcome, rig.clipboard.pasted) == ("pasted", [HEARD])
    assert entry.reason == "the dictionary failed (RuntimeError)"
    assert rig.records()[0]["changes"] == []
    assert ("error", "dictionary.failed", {"error_type": "RuntimeError"}) in logged.lines
    assert HEARD not in repr(logged.lines)


def test_a_dictionary_file_that_does_not_load_is_told_once_and_the_last_good_one_is_used(
    rig: Rig, tmp_path: Path
) -> None:
    file = tmp_path / "dictionary.toml"
    file.write_text(dictionary.encode(TERMS))
    seen, logged = Seen(), support.Logged()
    rig.out = replace(rig.out, indicator=seen, dictionary=dictionary.Current(dictionary.DictionaryFile(file)).read)
    model(rig, lambda _samples: HEARD)
    rig.once(2.0)
    file.write_text('version = 1\n[[term]]\nwritten = ""\n')  # Term 1 is empty, so the file is refused.
    rig.once(2.0)
    rig.once(2.0)
    file.unlink()
    file.mkdir()  # A folder in its place cannot be read.
    rig.once(2.0)
    assert rig.clipboard.pasted == [FIXED] * 4  # The last good dictionary applies every time.
    cards = [c for c in seen.calls if c[0] == "notice"]
    assert cards == [("notice", *dictionary_card, NoticeKind.INFO)] * 2  # One card for each new reason.
    refused = [fields["why"] for _level, event, fields in logged.lines if event == "dictionary.refused"]
    assert refused == [f"{file}: term 1: written as is empty", f"{file}: could not be read (IsADirectoryError)"]
    assert [r["outcome"] for r in rig.records()] == ["pasted"] * 4


dictionary_card = dictation.DICTIONARY_REFUSED


@dataclass
class Seen:
    """Record every indicator call, keeping the levels separate."""

    calls: list[tuple[str, ...]] = field(default_factory=list)
    levels: list[float] = field(default_factory=list)
    microphones: list[str] = field(default_factory=list)

    def show(self, state: State) -> None:
        self.calls.append(("show", state))

    def level(self, value: float) -> None:
        self.levels.append(value)

    def notice(self, title: str, detail: str, kind: NoticeKind = NoticeKind.TROUBLE) -> None:
        self.calls.append(("notice", title, detail, kind))

    def microphone(self, name: str) -> None:
        self.microphones.append(name)


def fail_the_model(rig: Rig) -> None:
    def broken(_samples: np.ndarray) -> str:
        raise RuntimeError("metal went away")

    model(rig, broken)


def change_focus(rig: Rig) -> None:
    rig.at(1.0, lambda: setattr(rig.clipboard, "front", App("Safari", "com.apple.Safari")))


def own_app_in_front(rig: Rig) -> None:
    rig.out = replace(rig.out, desktop=replace(rig.out.desktop, own_bundle_id=standins.EDITOR.bundle_id))


def chord(rig: Rig) -> None:
    rig.at(0.6, lambda: rig.keys.events.insert(0, keys.KeyEvent(keys.KeyKind.OTHER, rig.clock.now())))


def cut_the_stream(rig: Rig) -> None:
    rig.at(1.5, lambda: lose_stream(rig))


REST, STARTING, RECORDING = ("show", State.REST), ("show", State.STARTING), ("show", State.RECORDING)
TRANSCRIBING = ("show", State.TRANSCRIBING)
COPIED, TROUBLE = ("show", State.COPIED), ("show", State.TROUBLE)
GIVEN_BACK = ("clipboard given back",)
UNEXPECTED, CUT_SHORT = (*dictation.UNEXPECTED, NoticeKind.TROUBLE), (*dictation.CUT_SHORT, NoticeKind.TROUBLE)
NOTHING_HEARD = (*dictation.NOTHING_HEARD, NoticeKind.NOTHING_HEARD)


def silence(rig: Rig) -> None:
    model(rig, lambda _samples: "")


@pytest.mark.parametrize(
    ("hold_s", "arrange", "shown"),
    [
        # The pill rests at the paste.
        (2.0, lambda _rig: None, [REST, STARTING, RECORDING, TRANSCRIBING, REST, GIVEN_BACK]),
        (0.2, lambda _rig: None, [REST, STARTING, RECORDING, REST]),
        (2.0, chord, [REST, STARTING, RECORDING, REST]),
        (2.0, silence, [REST, STARTING, RECORDING, TRANSCRIBING, TROUBLE, ("notice", *NOTHING_HEARD)]),
        (0.8, silence, [REST, STARTING, RECORDING, TRANSCRIBING, REST]),  # Under QUIET_EMPTY_S, the pill rests quietly.
        (2.0, change_focus, [REST, STARTING, RECORDING, TRANSCRIBING, COPIED]),
        (2.0, own_app_in_front, [REST, STARTING, RECORDING, TRANSCRIBING, COPIED]),
        (2.0, fail_the_model, [REST, STARTING, RECORDING, TRANSCRIBING, TROUBLE, ("notice", *UNEXPECTED)]),
        (4.0, cut_the_stream, [REST, STARTING, RECORDING, TROUBLE, ("notice", *CUT_SHORT)]),
    ],
    ids=[
        "pasted",
        "too short",
        "chord",
        "silence",
        "a short silence",
        "focus changed: copied",
        "own app: copied",
        "model failed",
        "stream lost",
    ],
)
def test_the_indicator_is_told_each_state_in_order(
    rig: Rig, hold_s: float, arrange: Callable[[Rig], None], shown: list[tuple[str, ...]]
) -> None:
    seen = Seen()
    restore = rig.out.desktop.restore

    def give_back(saved: object) -> None:
        seen.calls.append(GIVEN_BACK)
        restore(saved)

    rig.out = replace(rig.out, indicator=seen, desktop=replace(rig.out.desktop, restore=give_back))
    rig.keys.press(0.5, hold_s)
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    arrange(rig)
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, [])
    assert seen.calls == shown
    assert seen.levels
    assert all(0 < level <= 1 for level in seen.levels)


@pytest.mark.parametrize(("hold_s", "start_delay_s"), [(1.0, 1.5), (0.2, 1.5)], ids=["held", "tap"])
def test_a_hold_released_before_the_microphone_started_has_a_card_and_a_warning_a_tap_rests(
    rig: Rig, hold_s: float, start_delay_s: float
) -> None:
    seen, logged = Seen(), support.Logged()
    rig.mic.start_delay_s = start_delay_s
    rig.out = replace(rig.out, indicator=seen, tells=True)
    rig.keys.press(0.5, hold_s)
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    [entry] = entries
    assert (entry.is_dictation, entry.outcome, rig.records(), rig.heard, rig.clipboard.pasted) == (
        False,
        "ignored",
        [],
        [],
        [],
    )
    [(level, _, fields)] = [line for line in logged.lines if line[1] == "dictation"]
    if hold_s < dictation.SHORTEST_PRESS_S:
        assert seen.calls == [REST, STARTING, REST]
        assert (level, fields["reason"]) == ("info", "too short to be a dictation")
    else:
        assert seen.calls == [REST, STARTING, TROUBLE, ("notice", *dictation.MIC_TOO_LATE, NoticeKind.TROUBLE)]
        assert (level, fields["reason"]) == ("warning", dictation.UNHEARD_WHY)


def test_a_stop_during_the_save_still_logs_counts_and_shows_the_dictation(rig: Rig) -> None:
    seen, logged, interrupts = Seen(), support.Logged(), Interrupts()
    save = rig.out.save

    def stop_while_saving(kept: dict[str, Any], flac: bytes | None) -> BaseException | None:
        interrupts.stop()
        return save(kept, flac)

    own_app_in_front(rig)
    rig.out = replace(rig.out, indicator=seen, shield=interrupts.shield, save=stop_while_saving, tells=True)
    rig.keys.press(0.5, 2.0)
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    [entry] = entries
    assert entry.outcome == "copied"
    assert [r["id"] for r in rig.records()] == [entry.id]
    assert "dictation" in logged.events()
    assert logs.scrub.texts == ()
    assert seen.calls[-1] == COPIED
    assert summary(entries)["dictations"] == 1


def test_a_press_right_after_a_paste_records_and_both_restores_give_back_the_clipboard_from_before(rig: Rig) -> None:
    restore_wait_s = rig.settings.restore_delay_s

    @dataclass
    class PressAtThePaste(Seen):
        @override
        def show(self, state: State) -> None:
            super().show(state)
            # The first paste has been posted.
            if self.calls[-2:] == [TRANSCRIBING, REST] and self.calls.count(REST) == 2:
                rig.keys.press(restore_wait_s / 4, 2.0)  # Pressed before the clipboard's deadline.

    seen = PressAtThePaste()
    rig.out = replace(rig.out, indicator=seen)
    rig.keys.press(0.5, 2.0)
    rig.keys.stop_at = rig.clock.now() + 20 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.outcome for e in entries] == ["pasted", "pasted"]
    assert seen.calls == [REST, *[STARTING, RECORDING, TRANSCRIBING, REST] * 2]
    assert rig.clipboard.pasted == [TEXT, f" {TEXT}"]
    assert rig.clipboard.held == MemoryClipboard().held  # Restored during the second hold, and after it.
    assert not any("ignored" in line for line in rig.said)


def test_the_loop_gives_the_clipboard_back_at_its_deadline_and_at_its_end(rig: Rig) -> None:
    held: list[object] = []
    rig.keys.press(0.5, 2.0)
    rig.at(
        2.5 + rig.settings.release_tail_s + rig.settings.restore_delay_s / 2, lambda: held.append(rig.clipboard.held)
    )
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, [])
    assert held == [TEXT]  # Before the deadline, the text is still there for a slow app.
    assert rig.clipboard.held == MemoryClipboard().held
    rig.keys.press(0.5, 2.0)
    before = 2.6 + rig.settings.release_tail_s  # After the paste, before its deadline.
    rig.keys.stop_at = rig.clock.now() + round(before * SECOND)
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, [])
    assert rig.clipboard.held == MemoryClipboard().held  # A stop before the deadline restores the clipboard.


def test_a_stop_just_after_a_paste_gives_the_clipboard_back_no_sooner_than_its_delay(rig: Rig) -> None:
    given_back: list[int] = []
    restore = rig.out.desktop.restore

    def give_back(saved: object) -> None:
        given_back.append(rig.clock.now())
        restore(saved)

    rig.out = replace(rig.out, desktop=replace(rig.out.desktop, restore=give_back))
    rig.keys.press(0.5, 2.0)
    rig.keys.stop_at = rig.clock.now() + round((2.6 + rig.settings.release_tail_s) * SECOND)
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    posted = entries[0].posted_ns
    assert posted is not None
    assert len(given_back) == 1
    assert given_back[0] - posted >= round(rig.settings.restore_delay_s * SECOND)
    assert rig.clipboard.held == MemoryClipboard().held


def test_the_voice_level_runs_from_a_quiet_room_to_loud_speech() -> None:
    assert voice_level(np.zeros(256, dtype=np.float32)) == 0.0
    assert voice_level(np.full(256, 10 ** (-60 / 20), dtype=np.float32)) == 0.0
    assert voice_level(np.full(256, 0.9, dtype=np.float32)) == 1.0
    assert 0.4 < voice_level(np.full(256, 10 ** (-32.5 / 20), dtype=np.float32)) < 0.6


def run_until(rig: Rig, seconds: float) -> list[Entry]:
    rig.keys.stop_at = rig.clock.now() + round(seconds * SECOND)
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    return entries


def test_a_press_held_through_the_model_call_is_kept_and_starts_when_the_loop_is_free(rig: Rig) -> None:
    seen = Seen()
    calls = 0

    def slow(_samples: np.ndarray) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            rig.keys.press(0.2, 3.0)  # Pressed 0.2 s into the model call and held well past it.
            rig.clock.sleep(0.2)
            rig.out.presses.down()  # The key tap makes this call as the key goes down.
            rig.clock.sleep(1.0)
        return TEXT

    rig.out = replace(rig.out, indicator=seen)
    model(rig, slow)
    rig.keys.press(0.5, 1.0)
    entries = run_until(rig, 12)
    assert [e.outcome for e in entries] == ["pasted", "pasted"]
    first, second = entries
    assert 1000 <= second.timings_ms["busy_wait"] < 1300  # Measured from the key-down until the loop is free.
    assert "busy_wait" not in first.timings_ms
    assert second.timings_ms["down_to_first_frame"] >= second.timings_ms["busy_wait"]
    assert seen.calls == [
        REST,
        *[STARTING, RECORDING, TRANSCRIBING],
        STARTING,  # Shown at once by the key tap while the model ran, so there is no Rest at the paste after it.
        *[STARTING, RECORDING, TRANSCRIBING, REST],
    ]
    assert rig.records()[1]["timings_ms"]["busy_wait"] == second.timings_ms["busy_wait"]  # ty: ignore[not-subscriptable]


def test_every_press_released_before_the_loop_is_free_is_refused_with_a_card(rig: Rig) -> None:
    seen = Seen()

    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(2.0)
        return TEXT

    rig.out = replace(rig.out, indicator=seen)
    model(rig, slow)
    rig.keys.press(0.5, 2.0)
    rig.keys.press(3.0, 0.4)  # Both pressed and released while the first dictation is transcribed.
    rig.keys.press(3.6, 0.4)
    entries = run_until(rig, 12)
    assert [e.outcome for e in entries] == ["pasted"]
    card = ("notice", *loop.REFUSED[loop.Why.BUSY], NoticeKind.DROPPED)
    assert seen.calls.count(card) == 2  # A card shows every time, but the cue has its own limit.
    assert seen.calls[-2:] == [REST, card]
    assert rig.said.count("ignored a press made while the last dictation was being finished: hold the key again") == 2


def test_a_press_while_paused_opens_nothing_and_shows_its_card(rig: Rig) -> None:
    seen = Seen()
    warmed: list[int] = []
    rig.out = replace(rig.out, indicator=seen, paused=lambda: True, warm=lambda: warmed.append(1))
    rig.keys.press(0.5, 2.0)
    assert run_until(rig, 5) == []
    assert (rig.mic.recordings, warmed, rig.records()) == ([], [], [])
    assert seen.calls == [REST, REST, ("notice", *loop.REFUSED[loop.Why.PAUSED], NoticeKind.DROPPED)]
    assert rig.said == ["ignored a press while paused: resume from the menu bar"]


def test_a_press_while_the_first_runs_recovery_window_shows_waits_with_its_card_and_then_dictates(rig: Rig) -> None:
    seen = Seen()
    window = [True]  # The window is open and visible, and then any path closes it.
    rig.out = replace(rig.out, indicator=seen, gated=lambda: window[0])
    rig.keys.press(0.5, 2.0)
    assert run_until(rig, 4) == []
    assert (rig.mic.recordings, rig.records()) == ([], [])
    assert ("notice", *loop.REFUSED[loop.Why.RECOVERY], NoticeKind.DROPPED) in seen.calls
    assert rig.said == ["ignored a press while the recovery key is shown: save it first, or close the window"]
    window[0] = False
    rig.keys.press(0.5, 1.0)
    assert [e.outcome for e in run_until(rig, 4)] == ["pasted"]


def test_the_recovery_windows_copy_is_served_concealed_between_dictations_and_answered(rig: Rig) -> None:
    secret = "AVYA-T6FT-37F5-KRY3-WV4V-RTJI-5HXU"  # noqa: S105
    answers: list[bool] = []
    queue = [Request(RequestKind.COPY_SECRET, None, 0.0, Via.MENU, secret=secret, done=answers.append)]
    rig.out = replace(rig.out, next_request=lambda: queue.pop(0) if queue else None)
    run_until(rig, 1)
    assert answers == [True]
    assert rig.clipboard.held == secret
    assert rig.clipboard.pasted == []
    assert logs.scrub.texts == ()
    assert secret not in "".join(rig.said)
    assert secret not in repr(queue)


def test_a_press_in_our_own_settings_page_is_ignored_with_a_line_and_no_card(rig: Rig) -> None:
    seen = Seen()
    own_app_in_front(rig)
    rig.out = replace(rig.out, indicator=seen, settings_shown=lambda: True)
    rig.keys.press(0.5, 2.0)
    assert run_until(rig, 5) == []
    # The loop's Rest, then the press's Rest.
    assert (rig.mic.recordings, rig.records(), seen.calls) == ([], [], [REST, REST])
    assert rig.said == ["ignored a press made in Secretarybird's own Settings page"]


def test_a_press_kept_while_our_settings_page_came_to_the_front_is_ignored_and_rests(rig: Rig) -> None:
    seen, shown = Seen(), [False]

    def slow(_samples: np.ndarray) -> str:
        if not shown[0]:
            rig.keys.press(0.2, 3.0)  # Pressed during the model call and held well past it.
            rig.clock.sleep(0.2)
            rig.out.presses.down()
            shown[0] = True  # The user opened our Settings page in the meantime.
            rig.clock.sleep(1.0)
        return TEXT

    own_app_in_front(rig)
    rig.out = replace(rig.out, indicator=seen, settings_shown=lambda: shown[0])
    model(rig, slow)
    rig.keys.press(0.5, 1.0)
    assert [e.outcome for e in run_until(rig, 12)] == ["copied"]  # The kept press dictated nothing.
    assert seen.calls[-1] == REST  # The pill is not left on Starting.
    assert not [call for call in seen.calls if call[0] == "notice"]
    assert rig.said[-1] == "ignored a press made in Secretarybird's own Settings page"


def test_a_press_waiting_through_a_copied_dictation_sees_no_copied_after_its_starting(rig: Rig) -> None:
    seen, calls = Seen(), 0

    def slow(_samples: np.ndarray) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            rig.keys.press(0.2, 3.0)  # Pressed during the model call and held well past it.
            rig.clock.sleep(0.2)
            rig.out.presses.down()
            rig.clock.sleep(1.0)
        return TEXT

    own_app_in_front(rig)  # Each dictation is copied, not pasted.
    rig.out = replace(rig.out, indicator=seen)
    model(rig, slow)
    rig.keys.press(0.5, 1.0)
    assert [e.outcome for e in run_until(rig, 12)] == ["copied", "copied"]
    copied = ("show", State.COPIED)
    assert seen.calls == [REST, STARTING, RECORDING, TRANSCRIBING, STARTING, STARTING, RECORDING, TRANSCRIBING, copied]


def test_a_stale_settings_flag_does_not_stop_a_dictation_in_another_app(rig: Rig) -> None:
    rig.out = replace(rig.out, settings_shown=lambda: True)
    rig.out = replace(rig.out, desktop=replace(rig.out.desktop, own_bundle_id="local.secretarybird"))
    rig.keys.press(0.5, 2.0)
    assert [e.outcome for e in run_until(rig, 6)] == ["pasted"]


def test_the_loading_refusal_shows_its_card_and_line(said: Callable[[], list[str]]) -> None:
    seen = Seen()
    loop.refuse(loop.Why.LOADING, seen)
    assert seen.calls == [REST, ("notice", *loop.REFUSED[loop.Why.LOADING], NoticeKind.DROPPED)]
    assert said() == ["ignored a press while the model loads: try again in a moment"]


def test_a_hold_ended_by_the_longest_recording_says_so_after_its_paste(rig: Rig) -> None:
    seen = Seen()
    rig.settings = Settings(max_recording_s=1.0)
    rig.out = replace(rig.out, indicator=seen)
    rig.keys.press(0.5, 3.0)
    assert [e.outcome for e in run_until(rig, 8)] == ["pasted"]
    assert ("notice", *dictation.limit_card(1.0), NoticeKind.INFO) in seen.calls
    assert seen.calls.index(("notice", *dictation.limit_card(1.0), NoticeKind.INFO)) > seen.calls.index(TRANSCRIBING)


def test_a_hold_with_no_voice_for_5_s_says_so_on_screen_not_in_a_line(
    tmp_path: Path, said: Callable[[], list[str]]
) -> None:
    out, clock, keys, mic, clipboard = stand_ins(tone(8.0, amplitude=1e-4), lambda _s: "")  # -80 dBFS, so no voice.
    seen = Seen()
    rig = Rig(replace(kept_in(out, tmp_path), indicator=seen), clock, keys, mic, clipboard, said, Settings())
    rig.once(7.0)
    quiet = ("notice", *dictation.quiet_card("stand-in microphone"), NoticeKind.INFO)
    assert seen.calls.count(quiet) == 1  # Once per hold.
    assert not any("stand-in microphone" in line for line in rig.said)
    loud = Seen()
    rig.out = replace(rig.out, indicator=loud)
    replace_clip(rig, tone(8.0))
    rig.once(7.0)
    assert not [call for call in loud.calls if call[0] == "notice"]


NAME = "Sam\u2019s AirPods Pro"  # A stand-in device name, with the curly apostrophe that macOS uses.


def test_the_pill_is_told_which_microphone_opened_and_no_line_says_it(rig: Rig) -> None:
    seen = Seen()
    rig.mic.name = NAME
    rig.out = replace(rig.out, indicator=seen)
    rig.once(2.0)
    assert seen.microphones == [NAME]
    assert not any(NAME in line for line in rig.said)


class TagFails(Seen):
    @override
    def microphone(self, name: str) -> None:
        raise RuntimeError(f"cannot draw {name}")


def test_a_failing_microphone_tag_turns_the_pill_off_and_leaves_the_dictation_intact(rig: Rig) -> None:
    rig.mic.name = NAME
    guarded = Guarded(TagFails())
    rig.out = replace(rig.out, indicator=guarded)
    entry = rig.once(2.0)
    assert (entry.outcome, rig.clipboard.pasted) == ("pasted", [TEXT])
    assert guarded.off
    assert not any(NAME in line for line in rig.said)


def replace_clip(rig: Rig, samples: np.ndarray) -> None:
    rig.mic.samples = samples


def test_a_clipboard_macos_will_not_let_us_read_is_said_once_a_run(rig: Rig) -> None:
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen, desktop=replace(rig.out.desktop, access=lambda: ACCESS_ASK))
    rig.keys.press(0.5, 1.0)
    rig.keys.press(4.0, 1.0)
    assert [e.outcome for e in run_until(rig, 10)] == ["pasted", "pasted"]
    assert seen.calls.count(("notice", *loop.UNREAD, NoticeKind.GRANT)) == 1
    # Pasted and joined. The clipboard was never read, so there is nothing to restore.
    assert rig.clipboard.held == f" {TEXT}"


def test_a_press_during_a_portaudio_refresh_waits_for_it_and_the_wait_is_kept(rig: Rig) -> None:
    logs.configure(Mode.APP)
    refreshes = [0.0, 300.0]  # The second idle turn finds the device list stale.

    def refresh() -> float | None:
        if not refreshes:
            return None
        took = refreshes.pop(0)
        if not took:
            return None
        rig.keys.press(0.1, 1.5)  # Pressed 0.1 s into the refresh.
        rig.clock.sleep(took / 1000)
        return took

    rig.out = replace(rig.out, refresh_mic=refresh)
    entries = run_until(rig, 5)
    assert [e.outcome for e in entries] == ["pasted"]
    assert 190 <= entries[0].timings_ms["busy_wait"] <= 210
    lines = [json.loads(line) for line in rig.said]
    assert [line["portaudio_refresh_ms"] for line in lines if line["event"] == "microphone.refreshed"] == [300.0]


def test_a_press_kept_through_a_device_change_opens_the_microphone_only_after_the_refresh(rig: Rig) -> None:
    order: list[str] = []
    stale = [False]
    calls = 0

    def slow(_samples: np.ndarray) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            stale[0] = True  # A device goes away during the first dictation.
            rig.keys.press(0.2, 3.0)  # Pressed during the model call and held well past it.
            rig.clock.sleep(1.2)
        return TEXT

    def refresh() -> float | None:
        if not stale[0]:
            return None
        stale[0] = False
        order.append("refresh")
        return 1.0

    def open_mic(indicator: Indicator) -> Recording:
        order.append("open")
        return rig.mic.open(indicator)

    rig.out = replace(rig.out, refresh_mic=refresh, open_mic=open_mic)
    model(rig, slow)
    rig.keys.press(0.5, 1.0)
    entries = run_until(rig, 12)
    assert [e.outcome for e in entries] == ["pasted", "pasted"]
    assert order == ["open", "refresh", "open"]


def test_a_hung_portaudio_restart_says_so_and_exits(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dictation, "MIC_OPEN_LIMIT_S", 0.05)
    exited = threading.Event()
    codes: list[int] = []

    def exit_now(code: int) -> None:
        codes.append(code)
        exited.set()

    rig.out = replace(rig.out, refresh_mic=lambda: exited.wait(5.0) and None, exit_now=exit_now)
    run_until(rig, 1)
    assert codes[:1] == [dictation.EXIT_HUNG]
    assert any("restarting PortAudio did not return" in line for line in rig.said)


@dataclass
class Drawing(Seen):
    """Draw each state and stamp the loop's slot, as the pill does."""

    rig: Rig | None = None
    late_release: bool = False

    @override
    def show(self, state: State) -> None:
        super().show(state)
        rig = self.rig
        assert rig is not None
        if state is State.STARTING:
            rig.out.drawn.drawn(Mark.DOWN)
        elif state is State.TRANSCRIBING and not self.late_release:
            rig.out.drawn.drawn(Mark.RELEASE)


def test_the_pills_first_draws_of_starting_and_transcribing_are_kept_as_timings(rig: Rig) -> None:
    rig.out = replace(rig.out, drawn=DrawSlot(rig.clock.now))
    rig.out = replace(rig.out, indicator=Drawing(rig=rig))
    entry = rig.once(2.0)
    assert 0 <= entry.timings_ms["down_to_drawn"] < 20
    assert 0 <= entry.timings_ms["release_to_drawn"] < 20


def test_a_draw_after_the_paste_is_left_out(rig: Rig) -> None:
    rig.out = replace(rig.out, drawn=DrawSlot(rig.clock.now))
    rig.out = replace(rig.out, indicator=Drawing(rig=rig, late_release=True))
    entry = rig.once(2.0)
    # This comes after the paste, so it is too late, and the slot is never written twice.
    rig.out.drawn.drawn(Mark.RELEASE)
    assert "release_to_drawn" not in entry.timings_ms
    assert "release_to_drawn" not in rig.records()[0]["timings_ms"]  # ty: ignore[unsupported-operator]


def other_key(rig: Rig, at_s: float) -> None:
    """Queue a key-down of another key, such as Return, an arrow or Cmd-Z, `at_s` from now."""
    rig.keys.events.append(keys.KeyEvent(keys.KeyKind.OTHER, rig.clock.now() + round(at_s * SECOND)))
    rig.keys.events.sort(key=lambda e: e.t)


def test_a_dictation_right_after_another_into_the_same_app_is_joined_with_one_space(rig: Rig) -> None:
    rig.keys.press(0.5, 1.0)
    rig.keys.press(3.5, 1.0)
    entries = run_until(rig, 9)
    assert rig.clipboard.pasted == [TEXT, f" {TEXT}"]
    assert [e.joined for e in entries] == [False, True]
    assert [line["text"] for line in rig.records()] == [TEXT, TEXT]  # The joining space is pasted but never kept.
    assert [line["joined"] for line in rig.records()] == [False, True]


def test_another_key_between_two_dictations_gives_no_space(rig: Rig) -> None:
    rig.keys.press(0.5, 1.0)
    other_key(rig, 3.0)
    rig.keys.press(3.5, 1.0)
    run_until(rig, 9)
    assert rig.clipboard.pasted == [TEXT, TEXT]


def test_another_app_a_late_dictation_or_a_copied_one_gives_no_space(rig: Rig) -> None:
    rig.keys.press(0.5, 1.0)
    rig.keys.press(3.5, 1.0)
    rig.at(3.0, lambda: setattr(rig.clipboard, "front", App("Notes", "com.apple.Notes")))
    rig.keys.press(3.5 + dictation.JOIN_WINDOW_S + 3, 1.0)  # In Notes again, but past the join window.
    rig.keys.press(3.5 + dictation.JOIN_WINDOW_S + 6, 1.0)  # Joined to the one before.
    run_until(rig, 3.5 + dictation.JOIN_WINDOW_S + 10)
    assert rig.clipboard.pasted == [TEXT, TEXT, TEXT, f" {TEXT}"]


def test_a_click_into_another_window_of_the_same_app_between_two_dictations_gives_no_space(rig: Rig) -> None:
    rig.clipboard.front = replace(standins.EDITOR, window=1)
    rig.keys.press(0.5, 1.0)
    rig.at(3.0, lambda: setattr(rig.clipboard, "front", replace(standins.EDITOR, window=2)))
    rig.keys.press(3.5, 1.0)
    rig.keys.press(6.5, 1.0)  # In the second window again, so this one is joined.
    run_until(rig, 12)
    assert rig.clipboard.pasted == [TEXT, TEXT, f" {TEXT}"]


def test_a_text_that_does_not_start_a_word_or_follows_a_digit_is_not_joined(rig: Rig) -> None:
    texts = iter(["Hello there", "- a list item", "and more", "at 5", "3 apples"])
    model(rig, lambda _samples: next(texts))
    for n in range(5):
        rig.keys.press(0.5 + 3 * n, 1.0)
    run_until(rig, 17)
    assert rig.clipboard.pasted == [
        "Hello there",
        "- a list item",
        " and more",
        " at 5",
        "3 apples",
    ]  # No space is added after a digit.


LAST = "the last dictation's text"
WALL = 1_800_000_000.0


@dataclass
class Asking:
    """Make the main thread's requests, each when the stand-in clock reaches its time."""

    rig: Rig
    queue: list[Request] = field(default_factory=list)
    entry: RecentEntry = field(
        default_factory=lambda: RecentEntry("d-last", datetime.fromtimestamp(WALL - 60, UTC), "Notes", 4, LAST)
    )
    modifiers_until: int = 0
    menu_until: int = 0
    asked_modifiers: int = 0

    def ask(self, at_s: float, kind: RequestKind = RequestKind.PASTE, via: Via = Via.MENU, **given: Any) -> None:
        t = (self.rig.clock.now() + round(at_s * SECOND)) / SECOND
        self.queue.append(Request(kind, given.get("target", standins.EDITOR), t, via, given.get("dictation_id")))

    def next(self) -> Request | None:
        if self.queue and self.queue[0].t * SECOND <= self.rig.clock.now():
            return self.queue.pop(0)
        return None

    def modifiers(self) -> bool:
        self.asked_modifiers += 1
        return self.rig.clock.now() < self.modifiers_until

    def wire(self) -> None:
        self.rig.out = replace(
            self.rig.out,
            next_request=self.next,
            recent=lambda _id: self.entry,
            menu_open=lambda: self.rig.clock.now() < self.menu_until,
            modifiers_down=self.modifiers,
            wall=lambda: WALL,
        )


@pytest.fixture
def asking(rig: Rig) -> Asking:
    asked = Asking(rig)
    asked.wire()
    return asked


def request_lines(rig: Rig) -> list[dict[str, Any]]:
    return [line for line in map(json.loads, rig.said) if str(line["event"]).startswith("ui.")]


def test_a_paste_last_between_dictations_pastes_and_gives_the_clipboard_back(rig: Rig, asking: Asking) -> None:
    logs.configure(Mode.APP)
    asking.ask(0.5)
    asking.ask(0.8)  # A second request within the first one's restore delay inherits the first one's save.
    run_until(rig, 4)
    assert rig.clipboard.pasted == [LAST, LAST]
    assert rig.clipboard.held == MemoryClipboard().held
    assert [(line["event"], line["outcome"], line["seconds"]) for line in request_lines(rig)] == [
        ("ui.paste_last", "pasted", 60.0)
    ] * 2


def test_a_press_released_while_a_request_is_served_is_refused_as_busy_and_opens_no_microphone(
    rig: Rig, asking: Asking
) -> None:
    logs.configure(Mode.APP)
    asking.menu_until = rig.clock.now() + round(1.5 * SECOND)  # The request waits a second for the menu to close.
    asking.ask(0.5)
    rig.keys.press(0.7, 0.5)
    entries = run_until(rig, 5)
    assert (entries, rig.mic.recordings) == ([], [])
    assert rig.clipboard.pasted == [LAST]
    assert [line["why"] for line in map(json.loads, rig.said) if line["event"] == "press.dropped"] == ["busy"]


def test_a_key_down_while_the_first_request_is_served_shows_starting_at_once(rig: Rig, asking: Asking) -> None:
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen)
    asking.menu_until = rig.clock.now() + round(1.5 * SECOND)
    asking.ask(0.5)
    rig.keys.press(0.7, 0.5)
    rig.at(0.7, rig.out.presses.down)  # The key tap makes this call as the key goes down.
    assert run_until(rig, 5) == []
    # No dictation ran, so Starting can only come from the key-down itself.
    busy = ("notice", *loop.REFUSED[loop.Why.BUSY], NoticeKind.DROPPED)
    assert seen.calls == [("show", State.REST), ("show", State.STARTING), ("show", State.REST), busy]


def test_a_press_held_while_a_request_is_served_is_dictated_after_it_and_its_wait_is_kept(
    rig: Rig, asking: Asking
) -> None:
    asking.menu_until = rig.clock.now() + round(1.5 * SECOND)
    asking.ask(0.5)
    rig.keys.press(0.7, 3.0)
    entries = run_until(rig, 9)
    assert [e.outcome for e in entries] == ["pasted"]
    assert rig.clipboard.pasted == [LAST, TEXT]
    assert 700 <= entries[0].timings_ms["busy_wait"] <= 900


def test_a_request_while_a_dictation_is_in_flight_is_dropped_with_the_card(rig: Rig, asking: Asking) -> None:
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen)
    logs.configure(Mode.APP)
    rig.keys.press(0.5, 2.0)
    asking.ask(1.5, via=Via.HOTKEY)  # Asked during the hold.
    run_until(rig, 6)
    assert rig.clipboard.pasted == [TEXT]
    assert ("notice", *loop.REFUSED[loop.Why.BUSY], NoticeKind.DROPPED) in seen.calls
    assert [line["outcome"] for line in request_lines(rig)] == ["dropped"]


def test_a_request_after_the_paste_survives_the_loops_drain_and_runs(rig: Rig, asking: Asking) -> None:
    rig.mic.close_s = SLOW_CLOSE_S  # The loop is still finishing when the request comes.
    rig.keys.press(0.5, 1.0)
    asking.ask(1.5 + rig.settings.release_tail_s + 0.05)
    run_until(rig, 6)
    assert rig.clipboard.pasted == [TEXT, LAST]


def test_a_late_request_copies_with_the_copied_pill(rig: Rig, asking: Asking) -> None:
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen)
    logs.configure(Mode.APP)
    asking.ask(0.5)
    # The loop takes the request this late, as after a long transcription.
    rig.clock.sleep(0.5 + loop.REQUEST_LATE_S + 0.1)
    run_until(rig, 3)
    assert (rig.clipboard.pasted, rig.clipboard.held) == ([], LAST)
    assert COPIED in seen.calls
    assert [line["copied_why"] for line in request_lines(rig)] == ["late"]


def test_the_menu_wait_never_makes_a_request_late(rig: Rig, asking: Asking) -> None:
    asking.menu_until = rig.clock.now() + round(1.8 * SECOND)
    asking.ask(0.3)
    run_until(rig, 4)
    assert rig.clipboard.pasted == [LAST]  # Pasted once the menu closed, 1.5 s after it was asked for.


def test_a_menu_that_stays_open_copies(rig: Rig, asking: Asking) -> None:
    logs.configure(Mode.APP)
    asking.menu_until = rig.clock.now() + 10 * SECOND
    asking.ask(0.3)
    run_until(rig, 4)
    assert (rig.clipboard.pasted, rig.clipboard.held) == ([], LAST)
    assert [line["copied_why"] for line in request_lines(rig)] == ["menu"]


@pytest.mark.parametrize(
    ("arrange", "why"),
    [
        (lambda rig: setattr(rig.clipboard, "front", App("Safari", "com.apple.Safari")), "not_pasted"),
        (own_app_in_front, "not_pasted"),
    ],
    ids=["front app changed", "secretarybird in front"],
)
def test_a_request_whose_app_is_not_in_front_copies(
    rig: Rig, asking: Asking, arrange: Callable[[Rig], None], why: str
) -> None:
    logs.configure(Mode.APP)
    arrange(rig)
    asking.wire()  # Wire again, on the arranged desktop.
    asking.ask(0.3)
    run_until(rig, 3)
    assert (rig.clipboard.pasted, rig.clipboard.held) == ([], LAST)
    assert [line["copied_why"] for line in request_lines(rig)] == [why]


def test_only_a_hot_key_waits_for_its_modifiers_to_go_up(rig: Rig, asking: Asking) -> None:
    asking.modifiers_until = rig.clock.now() + round(0.6 * SECOND)
    asking.ask(0.3, via=Via.MENU)
    run_until(rig, 2)
    assert (rig.clipboard.pasted, asking.asked_modifiers) == ([LAST], 0)
    asking.modifiers_until = rig.clock.now() + round(0.7 * SECOND)  # Under HOTKEY_RELEASE_WAIT_S.
    asking.ask(0.3, via=Via.HOTKEY)
    pasted_at: list[int] = []
    post = rig.out.desktop.post
    rig.out = replace(
        rig.out, desktop=replace(rig.out.desktop, post=lambda: (pasted_at.append(rig.clock.now()), post()))
    )
    asking.wire()
    run_until(rig, 2)
    assert rig.clipboard.pasted == [LAST, LAST]
    assert asking.asked_modifiers > 1
    assert pasted_at[0] >= asking.modifiers_until  # Posted once Control and Option were released.


def test_the_age_limit_applies_to_the_hot_key_only(rig: Rig, asking: Asking) -> None:
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen)
    asking.wire()
    asking.entry = replace(asking.entry, time=datetime.fromtimestamp(WALL - loop.PASTE_LAST_MAX_AGE_S - 60, UTC))
    asking.ask(0.3, via=Via.HOTKEY)
    asking.ask(1.5, via=Via.MENU)
    run_until(rig, 4)
    assert rig.clipboard.pasted == [LAST]  # The menu pastes it, whatever its age.
    assert ("notice", *loop.old_card(asking.entry.time), NoticeKind.DROPPED) in seen.calls  # ty: ignore[invalid-argument-type]


def test_copy_last_copies_and_leaves_the_text(rig: Rig, asking: Asking) -> None:
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen)
    asking.wire()
    asking.ask(0.3, kind=RequestKind.COPY, via=Via.HOTKEY)
    run_until(rig, 3)
    assert (rig.clipboard.pasted, rig.clipboard.held) == ([], LAST)
    assert COPIED not in seen.calls  # The user asked for a copy, so there is no Copied pill.


def test_a_requests_text_is_never_in_any_line(rig: Rig, asking: Asking) -> None:
    logs.configure(Mode.APP)
    asking.entry = replace(asking.entry, text="SENTINEL-paste-last-text")

    def broken() -> None:
        raise RuntimeError("could not post SENTINEL-paste-last-text")

    asking.ask(0.3)
    rig.at(0.5, lambda: asking.ask(0.0, dictation_id="d-last"))
    rig.out = replace(rig.out, desktop=replace(rig.out.desktop, post=broken))
    asking.wire()
    run_until(rig, 3)
    assert len(request_lines(rig)) == 2
    assert not any("SENTINEL" in line for line in rig.said)


def test_each_kept_record_reaches_the_last_n_store(rig: Rig) -> None:
    store = Recent()
    rig.out = replace(rig.out, recorded=lambda kept: store.add(recent_entry(Dictation.from_record(kept))))  # ty: ignore[invalid-argument-type]
    rig.keys.press(0.5, 1.0)
    run_until(rig, 4)
    last = store.last()
    assert last is not None
    assert (last.text, last.app, last.words) == (TEXT, "Stand-in editor", 2)


SLOW_CLOSE_S = 0.2  # A stand-in close, in real time, slower than PortAudio's (about 120 ms).


def stop_mid_recording(rig: Rig) -> None:
    interrupts = Interrupts()
    rig.out = replace(rig.out, shield=interrupts.shield, check_stop=interrupts.check)
    rig.at(1.0, interrupts.stop)


def stop_in_the_model(rig: Rig) -> None:
    interrupts = Interrupts()

    def stopped(_samples: np.ndarray) -> str:
        interrupts.stop()  # Like Ctrl-C or the app's quit, this raises at the stop point after the model.
        return TEXT

    rig.out = replace(rig.out, transcribe=stopped, shield=interrupts.shield, check_stop=interrupts.check)


def refuse_the_save(rig: Rig) -> None:
    """Make the FLAC encoder fail."""

    def refuse(_samples: np.ndarray) -> tuple[bytes, np.ndarray]:
        raise ValueError("the encoder failed")

    assert rig.patch is not None
    rig.patch.setattr(dictation, "flac_in_memory", refuse)


def late_text(rig: Rig) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(11.0)
        return TEXT

    model(rig, slow)


def never_starts(rig: Rig) -> None:
    rig.mic.start_delay_s = 60.0


def no_audio(rig: Rig) -> None:
    rig.mic.start_delay_s = 0.5


def zeros(rig: Rig) -> None:
    rig.mic.samples = np.zeros(16_000 * 5, dtype=np.float32)


CLOSE_PATHS = {
    "pasted": (2.0, lambda _rig: None, "pasted"),
    "too short": (0.2, lambda _rig: None, "ignored"),
    "no audio": (0.35, no_audio, "ignored"),
    "chord": (2.0, lambda rig: other_key(rig, 0.1), "ignored"),
    "silence": (2.0, lambda rig: model(rig, lambda _samples: ""), "empty"),
    "only zeros": (2.0, zeros, "failed"),
    "copied, late": (1.0, late_text, "copied"),
    "model failed": (2.0, fail_the_model, "failed"),
    "save failed": (1.0, refuse_the_save, "failed"),
    "stream lost": (4.0, cut_the_stream, "failed"),
    "never started": (10.0, never_starts, "failed"),
    "stopped mid-recording": (4.0, stop_mid_recording, "failed"),
    "stopped in the model": (2.0, stop_in_the_model, "failed"),
}


def test_the_microphone_closes_behind_so_captured_is_the_tail_alone(rig: Rig) -> None:
    rig.mic.close_s = SLOW_CLOSE_S
    entry = rig.once(2.0)
    tail_ms, close_ms, t = 1000 * rig.settings.release_tail_s, 1000 * SLOW_CLOSE_S, entry.timings_ms
    assert tail_ms <= t["release_to_captured"] < tail_ms + close_ms / 2
    assert t["release_to_text"] < tail_ms + close_ms  # The audio was saved and transcribed while the microphone closed.
    assert t["mic_close"] >= close_ms
    assert rig.mic_closed()
    assert rig.records()[0]["timings_ms"]["mic_close"] == t["mic_close"]  # ty: ignore[not-subscriptable]


@pytest.mark.parametrize(("hold_s", "arrange", "outcome"), CLOSE_PATHS.values(), ids=CLOSE_PATHS.keys())
def test_on_every_way_out_the_dictation_returns_only_once_the_microphone_is_closed(
    rig: Rig, hold_s: float, arrange: Callable[[Rig], None], outcome: str
) -> None:
    rig.mic.close_s = SLOW_CLOSE_S
    arrange(rig)
    entry: Entry | None = None
    try:
        entry = rig.once(hold_s)
    except KeyboardInterrupt:
        assert outcome == "failed"
    assert rig.mic_closed()
    [recording] = rig.mic.recordings
    if entry is not None:
        assert entry.outcome == outcome
        assert entry.timings_ms["mic_close"] >= 1000 * SLOW_CLOSE_S
    if outcome != "ignored":
        [line] = rig.records()
        assert line["outcome"] == outcome
        assert line["timings_ms"]["mic_close"] >= 1000 * SLOW_CLOSE_S  # ty: ignore[not-subscriptable]
    assert recording.closed


def test_a_hung_close_says_so_and_exits_and_the_dictation_waits_for_it_still(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stacks = tmp_path / "stderr"
    monkeypatch.setattr(sys, "stderr", stacks.open("w"))  # A real file, as the app's log is.
    monkeypatch.setattr(dictation, "MIC_CLOSE_LIMIT_S", SLOW_CLOSE_S / 4)
    rig.mic.close_s = SLOW_CLOSE_S
    codes: list[int] = []
    rig.out = replace(rig.out, exit_now=codes.append)  # The real exit would end the process here.
    entry = rig.once(1.0)
    assert codes == [dictation.EXIT_HUNG]
    assert any(line.startswith("closing the microphone did not return") for line in rig.said)
    assert 'standins.py", line' in stacks.read_text()  # Every thread's stack is dumped, including the stuck close.
    [line] = rig.records()  # Saved once, with its audio, before the exit.
    assert line["id"] == entry.id
    assert rig.audio(entry.id) is not None
    assert rig.mic_closed()
    assert entry.timings_ms["mic_close"] >= 1000 * SLOW_CLOSE_S


def test_audio_that_arrives_while_the_microphone_closes_is_not_kept(rig: Rig) -> None:
    rig.mic.close_s = SLOW_CLOSE_S
    late_s = 1.0
    offered_late: list[int] = []

    def transcribe(samples: np.ndarray) -> str:
        assert rig.mic.open_streams == 1  # The close is still under way.
        before = rig.mic.offered
        rig.clock.sleep(late_s)  # The stream keeps delivering for this long.
        offered_late.append(rig.mic.offered - before)
        rig.heard.append(samples)
        return TEXT

    model(rig, transcribe)
    entry = rig.once(2.0)
    [recording] = rig.mic.recordings
    kept = len(recording.samples())
    assert offered_late[0] * BLOCK_FRAMES >= 0.9 * late_s * 16_000
    assert kept == len(rig.heard[0])
    # None of those blocks is kept, nor any later one.
    assert kept <= (rig.mic.offered - offered_late[0]) * BLOCK_FRAMES
    assert len(sf.read(io.BytesIO(rig.audio(entry.id) or b""))[0]) == kept
    assert 2.2 < entry.duration_ms / 1000 < 2.4  # The hold minus the start delay, plus the tail.
    assert rig.mic_closed()


def test_a_press_while_the_microphone_closes_is_ignored_with_one_line(rig: Rig) -> None:
    rig.mic.close_s = SLOW_CLOSE_S
    second: list[keys.KeyEvent] = []

    def silent(_samples: np.ndarray) -> str:  # Nothing to paste, so only the close is left.
        second.append(rig.keys.press(SLOW_CLOSE_S / 4, SLOW_CLOSE_S / 2))
        return ""

    model(rig, silent)
    rig.keys.press(0.5, 2.0)
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.outcome for e in entries] == ["empty"]
    assert second[0].t < rig.mic.closes[0]  # Pressed before the close returned.
    assert len(rig.mic.recordings) == 1
    assert rig.said[-1] == "ignored a press made while the last dictation was being finished: hold the key again"


def test_the_next_dictation_opens_the_microphone_only_once_the_last_close_has_returned(rig: Rig) -> None:
    rig.mic.close_s = SLOW_CLOSE_S
    open_mic = rig.out.open_mic
    open_at_open: list[int] = []

    def opening(indicator: Indicator) -> Recording:
        open_at_open.append(rig.mic.open_streams)
        return open_mic(indicator)

    rig.out = replace(rig.out, open_mic=opening)
    rig.keys.press(0.5, 1.0)
    rig.keys.press(5.0, 1.0)
    rig.keys.stop_at = rig.clock.now() + 10 * SECOND
    entries: list[Entry] = []
    with pytest.raises(KeyboardInterrupt):
        run(rig.out, rig.settings, entries)
    assert [e.outcome for e in entries] == ["pasted", "pasted"]
    assert open_at_open == [0, 0]
    assert rig.mic_closed()


def test_a_stop_while_the_microphone_closes_ends_the_loop_only_once_it_is_closed(rig: Rig) -> None:
    rig.mic.close_s = SLOW_CLOSE_S
    stop_in_the_model(rig)
    in_flight: list[int] = []
    stopped = rig.out.transcribe

    def transcribe(samples: np.ndarray) -> str:
        in_flight.append(rig.mic.open_streams)
        return stopped(samples)

    model(rig, transcribe)
    rig.keys.press(0.5, 1.0)
    loop = startup.start_loop(rig.out, rig.settings, [])  # The terminal tool and the app both wait for this.
    loop.worker.join(10 * SLOW_CLOSE_S)
    assert loop.finished()
    with pytest.raises(KeyboardInterrupt):
        loop.result()
    assert in_flight == [1]  # The stop came while the close was under way.
    assert rig.mic_closed()
    [line] = rig.records()
    assert "stopped" in str(line["reason"])
    assert "mic_close" in line["timings_ms"]  # ty: ignore[unsupported-operator]


def test_a_close_that_raises_is_noted_and_the_text_still_reaches_the_app(rig: Rig) -> None:
    open_mic = rig.out.open_mic

    def opening(indicator: Indicator) -> Recording:
        recording = open_mic(indicator)
        close = recording.close_stream

        def broken() -> None:
            close()
            raise RuntimeError("PortAudio said no")

        recording.close_stream = broken
        return recording

    rig.out = replace(rig.out, open_mic=opening)
    entry = rig.once(2.0)
    assert (entry.outcome, rig.clipboard.pasted) == ("pasted", [TEXT])
    assert "the microphone did not close cleanly" in entry.reason
    # Only the type, because the close runs beside the model call.
    assert "(RuntimeError)" in str(rig.records()[0]["reason"])


REAL_WAIT_LIMIT_S = 10.0  # A wait on real time that has not ended by then fails the test.
REAL_WAIT_STEP_S = 0.005
WARM_S = 0.3  # A stand-in warm-up, in real time, as slow as the real one after a long quiet.


def timed(rig: Rig, timed_model: support.TimedModel) -> support.TimedModel:
    rig.out = replace(rig.out, warm=timed_model.warm, transcribe=timed_model.transcribe)
    return timed_model


def warm_ups_running() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == dictation.WARM_THREAD]


def test_the_model_call_waits_for_the_warm_up_and_the_wait_is_kept(rig: Rig) -> None:
    stand_in = timed(rig, support.TimedModel(TEXT, warm_s=WARM_S, call_s=0.05))
    entry = rig.once(0.5)  # The stand-in clock skips the hold, so the release comes before the warm-up ends.
    assert (entry.outcome, rig.clipboard.pasted) == ("pasted", [TEXT])
    assert [event for event, _ in stand_in.events] == ["warm-up start", "warm-up end", "call start", "call end"]
    assert stand_in.at("warm-up end") <= stand_in.at("call start")
    assert not stand_in.overlapped
    t = entry.timings_ms
    assert t["warm_up"] >= 1000 * WARM_S
    assert 0 < t["warm_wait"] <= t["warm_up"]
    assert t["transcription"] < 1000 * WARM_S  # The model call's own time, without the wait.
    assert t["release_to_text"] >= t["warm_wait"] + t["transcription"]
    [line] = rig.records()
    assert line["timings_ms"]["warm_wait"] == t["warm_wait"]  # ty: ignore[not-subscriptable]
    assert ", warm wait " in rig.said[0]


def test_the_model_cache_is_freed_once_after_the_paste_with_the_model_idle(rig: Rig) -> None:
    stand_in = timed(rig, support.TimedModel(TEXT, warm_s=0.05))
    freed: list[tuple[list[object], list[str]]] = []
    rig.out = replace(
        rig.out, free_cache=lambda: freed.append((list(rig.clipboard.pasted), [e for e, _ in stand_in.events]))
    )
    rig.once(0.5)
    assert freed == [([TEXT], ["warm-up start", "warm-up end", "call start", "call end"])]


def test_the_release_runs_one_more_warm_up_before_the_call_unless_one_is_under_way(rig: Rig) -> None:
    stand_in = timed(rig, support.TimedModel(TEXT))
    rig.at(1.0, lambda: time.sleep(0.2))  # The first warm-up is over by the release.
    entry = rig.once(2.0)
    warm, call = ["warm-up start", "warm-up end"], ["call start", "call end"]
    assert [event for event, _ in stand_in.events] == [*warm, *warm, *call]
    assert not stand_in.overlapped
    assert entry.outcome == "pasted"


def test_a_warm_up_over_before_the_release_costs_the_text_nothing(rig: Rig) -> None:
    stand_in = timed(rig, support.TimedModel(TEXT))
    rig.at(1.0, lambda: None)  # The instant warm-up has returned by now.
    entry = rig.once(2.0)
    assert entry.timings_ms["warm_wait"] < 5
    assert not stand_in.overlapped


def test_the_key_down_and_the_recording_never_wait_for_the_warm_up(rig: Rig) -> None:
    held = threading.Event()
    seen: list[tuple[bool, bool, bool]] = []

    def blocked() -> None:
        held.wait(5.0)  # Returns only once the hold has run for a second.

    def look() -> None:
        [recording] = rig.mic.recordings
        seen.append((recording.first_frame_ns is not None, bool(recording.blocks), bool(warm_ups_running())))
        held.set()

    rig.out = replace(rig.out, warm=blocked)
    rig.at(1.0, look)
    entry = rig.once(2.0)
    assert seen == [(True, True, True)]  # Recording, a second in, with the warm-up still under way.
    assert entry.timings_ms["down_to_first_frame"] < 1000 * rig.mic.start_delay_s + 20
    assert entry.outcome == "pasted"


def test_a_long_hold_warms_up_again_until_the_release_and_never_after(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dictation, "WARM_REPEAT_S", 0.02)
    stand_in = timed(rig, support.TimedModel(TEXT, warm_s=0.01))
    at_release: list[int] = []

    def starts() -> int:
        return sum(event == "warm-up start" for event, _ in stand_in.events)

    def until(done: Callable[[], bool]) -> None:
        """Wait in real time, which the stand-in clock skips, until `done` is true or a limit passes."""
        limit = time.monotonic() + REAL_WAIT_LIMIT_S
        while not done() and time.monotonic() < limit:
            time.sleep(REAL_WAIT_STEP_S)

    def in_the_tail() -> None:
        until(lambda: not warm_ups_running())  # Repeats that the release failed to stop would keep it running.
        at_release.append(starts())

    rig.at(0.5, lambda: until(lambda: starts() >= 4))  # The repeats go on while the key is held.
    rig.at(1.1, in_the_tail)  # The release is at 1.0 s, and the tail is 0.3 s.
    entry = rig.once(1.0)
    assert at_release[0] >= 4
    assert starts() == at_release[0]  # No starts after the warm-ups stopped at the release.
    assert max(t for event, t in stand_in.events if event == "warm-up start") < stand_in.at("call start")
    assert not stand_in.overlapped
    assert entry.outcome == "pasted"
    assert not warm_ups_running()


def test_a_failed_warm_up_is_noted_and_the_text_still_reaches_the_app(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dictation, "WARM_REPEAT_S", 0.02)
    stand_in = timed(rig, support.TimedModel(TEXT, warm_s=0.05, warm_error=RuntimeError("Metal said no")))
    rig.at(1.0, lambda: time.sleep(0.2))  # Long enough for repeats, which a failure stops.
    entry = rig.once(2.0)
    assert [event for event, _ in stand_in.events].count("warm-up start") == 1
    assert (entry.outcome, entry.text, rig.clipboard.pasted) == ("pasted", TEXT, [TEXT])
    assert entry.reason == "the model warm-up failed (RuntimeError)"  # By its type, never by its message.
    assert rig.records()[0]["reason"] == entry.reason
    assert "warm_wait" in entry.timings_ms


def test_a_hung_warm_up_trips_the_model_calls_limit(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dictation, "MODEL_LIMIT_S", 0.05)
    monkeypatch.setattr(dictation, "MODEL_LIMIT_PER_AUDIO_S", 0.0)
    exited = threading.Event()
    codes: list[int] = []
    called: list[np.ndarray] = []

    def exit_now(code: int) -> None:
        codes.append(code)
        exited.set()

    rig.out = replace(rig.out, warm=lambda: exited.wait(5.0) and None, transcribe=called.append, exit_now=exit_now)
    rig.once(1.0)
    assert codes == [dictation.EXIT_HUNG]
    assert any("the model call did not return" in line for line in rig.said)
    assert rig.records()[0]["outcome"] == "failed"


def test_a_hung_warm_up_after_a_tap_trips_the_same_limit(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dictation, "MODEL_LIMIT_S", 0.05)
    exited = threading.Event()
    codes: list[int] = []

    def exit_now(code: int) -> None:
        codes.append(code)
        exited.set()

    rig.out = replace(rig.out, warm=lambda: exited.wait(5.0) and None, exit_now=exit_now)
    entry = rig.once(0.2)  # A tap makes no model call, so the end waits for the warm-up.
    assert entry.outcome == "ignored"
    assert codes == [dictation.EXIT_HUNG]
    assert any("the model warm-up did not return" in line for line in rig.said)


@pytest.mark.parametrize(("hold_s", "arrange", "outcome"), CLOSE_PATHS.values(), ids=CLOSE_PATHS.keys())
def test_on_every_way_out_the_dictation_returns_only_once_the_warm_up_is_over(
    rig: Rig, hold_s: float, arrange: Callable[[Rig], None], outcome: str
) -> None:
    stand_in = support.TimedModel(TEXT, warm_s=WARM_S)
    rig.out = replace(rig.out, warm=stand_in.warm)
    arrange(rig)
    try:
        entry = rig.once(hold_s)
        assert entry.outcome == outcome
        assert entry.timings_ms["warm_up"] >= 1000 * WARM_S
    except KeyboardInterrupt:
        assert outcome == "failed"
    assert not warm_ups_running()
    assert [event for event, _ in stand_in.events] == ["warm-up start", "warm-up end"]


def test_the_warm_ups_text_is_never_kept_shown_or_pasted(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    warm_text = "WARM-UP TEXT"
    monkeypatch.setattr(engine, "transcribe", lambda _model, _samples: warm_text)
    stand_in_model = object()
    rig.out = replace(rig.out, warm=lambda: engine.warm(stand_in_model))  # ty: ignore[invalid-argument-type]
    model(rig, lambda _samples: "")  # Hears nothing, so nothing else could be pasted.
    entry = rig.once(2.0)
    assert entry.outcome == "empty"
    assert warm_text not in repr(rig.records())
    assert not any(warm_text in line for line in rig.said)
    assert rig.clipboard.pasted == []
    assert rig.clipboard.held == MemoryClipboard().held


def spans(line: dict[str, object]) -> dict[str, list[float]]:
    found = line["spans_ms"]
    assert isinstance(found, dict)
    return {str(name): [float(end) for end in ends] for name, ends in found.items()}


def test_a_pasted_dictations_spans_follow_the_path_in_order(rig: Rig) -> None:
    rig.once(2.0)
    [line] = rig.records()
    s = spans(line)
    assert set(s) == {
        "first_frame",
        "warm",
        "recording",
        "tail",
        "captured",
        "mic_close",
        "encode",
        "warm_wait",
        "transcription",
        "dictionary",
        "text",
        "paste",
    }  # No `restore`, because the clipboard is restored after the record, as `clipboard.restored`.
    assert all(0 <= start <= end for start, end in s.values())
    assert s["first_frame"][0] == 0.0
    assert s["first_frame"][1] == s["recording"][0]
    assert s["recording"][1] == s["tail"][0] == s["captured"][0] == s["text"][0] == s["paste"][0]
    assert s["tail"][1] <= s["captured"][1] <= s["encode"][0]
    assert s["encode"][1] <= s["warm_wait"][0]
    assert s["warm_wait"][1] == s["transcription"][0]
    assert s["transcription"][1] <= s["dictionary"][0] <= s["dictionary"][1] <= s["text"][1] <= s["paste"][1]
    assert s["mic_close"][0] >= s["tail"][1]
    assert s["warm"][0] <= s["recording"][1]  # The first warm-up starts while the key is held.
    starts = [start for start, _ in s.values()]
    assert starts == sorted(starts)
    assert "down_ns" not in line


def test_each_timing_is_its_spans_length_and_the_timings_keep_their_order(rig: Rig) -> None:
    entry = rig.once(2.0)
    [line] = rig.records()
    s, t = spans(line), line["timings_ms"]
    assert isinstance(t, dict)
    # A press that the loop started at once waited for nothing, no pill drew anything, and no media was paused.
    assert set(dictation.TIMINGS_OF_SPANS) - set(s) == {"busy_wait", "down_drawn", "release_drawn", "pause", "resume"}
    for span, timing in dictation.TIMINGS_OF_SPANS.items():
        if span in s:
            assert t[timing] == round(s[span][1] - s[span][0], 1), span
    assert list(t) == [
        "release_to_captured",
        "down_to_first_frame",
        "encode",
        "warm_wait",
        "transcription",
        "dictionary",
        "release_to_text",
        "release_to_paste",
        "warm_up",
        "mic_close",
    ]
    assert t == entry.timings_ms


def test_a_slow_close_shows_as_a_span_beside_the_save_and_the_model_call(rig: Rig) -> None:
    rig.mic.close_s = SLOW_CLOSE_S
    timed(rig, support.TimedModel(TEXT, call_s=SLOW_CLOSE_S / 2))
    rig.once(2.0)
    s = spans(rig.records()[0])
    assert s["mic_close"][0] < s["transcription"][1]
    assert s["mic_close"][1] > s["transcription"][0]  # The close ran while the model did.
    assert s["mic_close"][1] - s["mic_close"][0] >= 1000 * SLOW_CLOSE_S


def test_a_first_frame_after_the_release_gives_no_recording_span(rig: Rig) -> None:
    rig.mic.start_delay_s = 0.5
    entry = rig.once(0.35)
    assert "first_frame" in entry.spans_ms
    assert "recording" not in entry.spans_ms  # Its start would come after its end.


def test_app_mode_cards_never_mention_a_terminal_and_nothing_heard_names_the_input() -> None:
    mode = stamp.Mode
    cards = [value for name, value in vars(dictation).items() if name.isupper() and isinstance(value, tuple)]
    cards = [c for c in cards if len(c) == 2 and all(isinstance(part, str) for part in c)]
    assert dictation.NOT_COPIED in cards
    for card in cards:
        shown = dictation.for_mode(card, mode.APP)
        assert "terminal" not in " ".join(shown).lower(), shown
    assert dictation.for_mode(dictation.UNEXPECTED, mode.TERMINAL) == (
        "Something went wrong",
        "The terminal says what.",
    )
    assert dictation.for_mode(dictation.NOT_COPIED, mode.APP) == (
        "The text could not be copied",
        "Open History to copy it.",
    )
    heard = dictation.nothing_heard_card("MacBook Pro Microphone", mode.APP)
    assert heard == ("Nothing heard from MacBook Pro Microphone", "Choose another microphone in the menu bar.")
    assert dictation.nothing_heard_card("MacBook Pro Microphone", mode.TERMINAL) == dictation.NOTHING_HEARD


def test_a_records_time_is_iso_with_a_colon_offset_as_sqlite_date_functions_read(rig: Rig) -> None:
    entry = dictation.new_entry(rig.out)
    assert entry.time[-3] == ":"
    assert datetime.fromisoformat(entry.time).utcoffset() is not None


def test_a_48_khz_microphone_reaches_the_model_at_16_khz(rig: Rig) -> None:
    rig.mic.rate = 48_000  # The built-in microphone's rate.
    entry = rig.once(2.0)
    assert (entry.outcome, entry.device_rate_hz) == ("pasted", 48_000)
    assert entry.flac is not None
    samples, rate = sf.read(io.BytesIO(entry.flac), dtype="float32")
    assert rate == 16_000
    assert np.array_equal(rig.heard[0], samples)
    # From the first frame at 0.08 s to the tail's end at 2.3 s.
    assert len(samples) / 16_000 == pytest.approx(2.22, abs=0.05)


@pytest.mark.parametrize(("after_ns", "chord"), [(299_999_999, True), (300_000_000, False)])
def test_a_key_is_a_chord_only_before_the_shortest_press(after_ns: int, chord: bool) -> None:
    down = keys.KeyEvent(keys.KeyKind.DOWN, SECOND)
    other = keys.KeyEvent(keys.KeyKind.OTHER, SECOND + after_ns)
    assert dictation.is_chord(down, other) is chord


def escape(rig: Rig, at_s: float) -> None:
    """Queue a key-down of Esc `at_s` from now."""
    rig.keys.events.append(keys.KeyEvent(keys.KeyKind.ESCAPE, rig.clock.now() + round(at_s * SECOND)))
    rig.keys.events.sort(key=lambda e: e.t)


def test_escape_early_in_the_hold_is_a_chord(rig: Rig) -> None:
    escape(rig, 0.1)
    entry = rig.once(2.0)
    assert (entry.is_dictation, entry.outcome) == (False, "ignored")
    assert "chord" in entry.reason
    assert (rig.heard, rig.records()) == ([], [])


def test_escape_later_in_the_hold_keeps_the_text_without_pasting_or_copying_it(rig: Rig) -> None:
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen)
    escape(rig, 1.0)
    entry = rig.once(5.0)
    assert (entry.outcome, entry.reason) == ("cancelled", dictation.CANCELLED_WHY)
    assert entry.spans_ms["recording"][1] < 1100  # Esc ended it, not the release.
    assert (rig.clipboard.pasted, rig.clipboard.changes) == ([], 0)
    [line] = rig.records()
    assert (line["outcome"], line["text"]) == ("cancelled", TEXT)
    assert rig.audio(entry.id) is not None
    dictation.report(entry, rig.out, rig.settings)
    assert seen.calls[-2:] == [REST, ("notice", *dictation.CANCELLED_CARD, NoticeKind.INFO)]
    assert TRANSCRIBING in seen.calls


def test_a_cancel_that_could_not_be_saved_has_no_card_saying_it_was(rig: Rig) -> None:
    seen = Seen()
    rig.out = replace(rig.out, indicator=seen)
    refuse_the_save(rig)
    escape(rig, 1.0)
    entry = rig.once(2.0)
    dictation.report(entry, rig.out, rig.settings)
    assert ("notice", *dictation.CANCELLED_CARD, NoticeKind.INFO) not in seen.calls


def test_escape_before_the_microphone_gave_audio_records_nothing(rig: Rig) -> None:
    rig.mic.start_delay_s = 0.6
    escape(rig, 0.4)
    entry = rig.once(2.0)
    assert (entry.is_dictation, entry.outcome, entry.unheard) == (False, "ignored", None)
    assert rig.records() == []


def test_a_dictation_after_a_cancelled_one_is_not_joined(rig: Rig) -> None:
    rig.keys.press(0.5, 1.0)
    rig.keys.press(3.5, 1.0)
    escape(rig, 4.0)
    rig.keys.press(6.0, 1.0)
    run_until(rig, 12)
    assert rig.clipboard.pasted == [TEXT, TEXT]


@pytest.mark.parametrize("at_s", [3.4, 4.5])
def test_escape_with_a_press_made_while_busy_drops_it(rig: Rig, at_s: float) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(2.0)
        return TEXT

    model(rig, slow)
    rig.keys.press(0.5, 2.0)
    rig.keys.press(3.3, 4.0)
    escape(rig, at_s)
    assert [e.outcome for e in run_until(rig, 16)] == ["pasted"]


def choose(rig: Rig, stray_keys: keys.StrayKeys) -> None:
    rig.settings = rig.settings.model_copy(update={"stray_keys": stray_keys})


def test_with_copy_a_key_later_in_the_hold_keeps_recording_and_copies(rig: Rig) -> None:
    choose(rig, "copy")
    other_key(rig, 0.5)
    other_key(rig, 1.0)
    entry = rig.once(2.0)
    assert (entry.outcome, entry.reason) == ("copied", dictation.STRAY_WHY)
    assert entry.duration_ms > 1800
    assert (rig.clipboard.pasted, rig.clipboard.held) == ([], TEXT)
    assert (rig.records()[0]["outcome"], rig.records()[0]["text"]) == ("copied", TEXT)


def test_with_cancel_the_first_key_later_in_the_hold_ends_it_like_escape(rig: Rig) -> None:
    choose(rig, "cancel")
    other_key(rig, 1.0)
    entry = rig.once(5.0)
    assert (entry.outcome, entry.reason) == ("cancelled", dictation.STRAY_WHY)
    assert entry.spans_ms["recording"][1] < 1100
    assert (rig.clipboard.pasted, rig.clipboard.changes) == ([], 0)
    assert rig.records()[0]["text"] == TEXT
    assert rig.audio(entry.id) is not None


@pytest.mark.parametrize("stray_keys", keys.STRAY_KEYS)
def test_in_every_mode_an_early_key_is_a_chord_and_a_late_escape_cancels(rig: Rig, stray_keys: keys.StrayKeys) -> None:
    choose(rig, stray_keys)
    other_key(rig, 0.1)
    assert rig.once(2.0).outcome == "ignored"
    escape(rig, 1.0)
    assert rig.once(2.0).outcome == "cancelled"
    assert rig.clipboard.pasted == []


def test_a_stray_keys_setting_saved_between_two_dictations_applies_to_the_next_one(rig: Rig) -> None:
    choice: list[keys.StrayKeys] = ["paste"]
    rig.out = replace(rig.out, stray_choice=lambda: choice[0])
    other_key(rig, 1.0)
    assert rig.once(2.0).outcome == "pasted"
    choice[0] = "cancel"
    other_key(rig, 1.0)
    assert rig.once(2.0).outcome == "cancelled"


@pytest.mark.parametrize(
    ("stray_keys", "outcomes"),
    [("paste", ["pasted", "pasted"]), ("copy", ["pasted", "copied"]), ("cancel", ["pasted"])],
)
def test_a_late_key_with_a_press_made_while_busy_drops_it_only_with_cancel(
    rig: Rig, stray_keys: keys.StrayKeys, outcomes: list[str]
) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(2.0)
        return TEXT

    model(rig, slow)
    choose(rig, stray_keys)
    rig.keys.press(0.5, 2.0)
    rig.keys.press(3.3, 4.0)
    other_key(rig, 4.5)
    assert [e.outcome for e in run_until(rig, 16)] == outcomes


@pytest.mark.parametrize(
    ("stray_keys", "outcome", "reason"),
    [
        ("copy", "copied", dictation.STRAY_WHY),
        ("paste", "pasted", "kept recording through other key-downs (2)"),
    ],
)
def test_a_late_key_read_after_a_press_made_while_busy_counts_in_its_dictation(
    rig: Rig, stray_keys: keys.StrayKeys, outcome: str, reason: str
) -> None:
    def slow(_samples: np.ndarray) -> str:
        rig.clock.sleep(2.0)
        return TEXT

    model(rig, slow)
    choose(rig, stray_keys)
    rig.keys.press(0.5, 2.0)
    rig.keys.press(2.8, 4.0)
    other_key(rig, 3.5)  # Both are read while the first dictation is still finishing.
    other_key(rig, 4.0)
    first, second = run_until(rig, 16)
    assert (first.outcome, first.strays) == ("pasted", 0)
    assert (second.outcome, second.strays, second.reason) == (outcome, 2, reason)
