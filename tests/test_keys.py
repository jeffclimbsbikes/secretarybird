from __future__ import annotations

from typing import get_args

import pytest

from secretarybird import keys
from secretarybird.keys import (
    DICTATION_KEYS,
    FLAGS_CHANGED,
    HID_SYSTEM_STATE,
    KEY_DOWN,
    KEY_UP,
    OPTION,
    KeyKind,
    classify,
)

RIGHT_OPTION = DICTATION_KEYS["right_option"]
HELD = OPTION | RIGHT_OPTION.mask
# The combined session state, the constant for a private state, and an id like the arbitrary one macOS gives each
# private source, which is what a posted paste carries.
POSTED = (0, -1, 269441500)


def event(event_type: int, keycode: int, flags: int, source: int = HID_SYSTEM_STATE) -> KeyKind | None:
    return classify(event_type, keycode, flags, source, RIGHT_OPTION)


def test_the_key_going_down_and_up() -> None:
    assert event(FLAGS_CHANGED, RIGHT_OPTION.keycode, HELD) is KeyKind.DOWN
    assert event(FLAGS_CHANGED, RIGHT_OPTION.keycode, 0) is KeyKind.UP


def test_left_option_is_another_key() -> None:
    left = DICTATION_KEYS["left_option"]
    assert event(FLAGS_CHANGED, left.keycode, OPTION | left.mask) is KeyKind.OTHER
    assert event(FLAGS_CHANGED, left.keycode, 0) is None


@pytest.mark.parametrize("source", POSTED)
def test_events_posted_by_software_are_ignored(source: int) -> None:
    assert event(FLAGS_CHANGED, RIGHT_OPTION.keycode, HELD, source) is None
    assert event(KEY_DOWN, 0x09, 0, source) is None  # Another tool's Cmd+V is not a chord.


def test_a_letter_while_held_is_a_chord_and_its_release_means_nothing() -> None:
    assert event(KEY_DOWN, 0x00, HELD) is KeyKind.OTHER
    assert event(KEY_UP, 0x00, HELD) is None


def test_pressing_the_key_while_another_modifier_is_held_is_a_chord_from_the_start() -> None:
    shift = DICTATION_KEYS["left_shift"]
    assert event(FLAGS_CHANGED, RIGHT_OPTION.keycode, HELD | shift.mask) is KeyKind.OTHER


def test_an_unknown_modifier_counts_as_another_key() -> None:
    assert event(FLAGS_CHANGED, 0x39, 0) is KeyKind.OTHER  # Caps Lock


@pytest.mark.parametrize(
    ("name", "event_type", "keycode", "flags"),
    [
        ("Return", KEY_DOWN, 0x24, 0),
        ("Tab", KEY_DOWN, 0x30, 0),
        ("an arrow", KEY_DOWN, 0x7B, 0),
        ("Cmd for Cmd-Z", FLAGS_CHANGED, DICTATION_KEYS["left_command"].keycode, DICTATION_KEYS["left_command"].mask),
        (
            "Shift for a Shift-arrow selection",
            FLAGS_CHANGED,
            DICTATION_KEYS["left_shift"].keycode,
            DICTATION_KEYS["left_shift"].mask,
        ),
    ],
)
def test_each_key_that_can_move_the_cursor_between_dictations_is_another_key(
    name: str, event_type: int, keycode: int, flags: int
) -> None:
    """Any of these since the last paste stops the next dictation from joining it."""
    assert event(event_type, keycode, flags) is KeyKind.OTHER, name


def test_every_key_has_its_three_names() -> None:
    assert set(keys.NAMES) == set(DICTATION_KEYS) == set(get_args(keys.Modifier))
    assert all(n.symbol and n.spoken and n.popup for n in keys.NAMES.values())
    assert keys.NAMES["right_option"] == keys.KeyName("Right ⌥", "Right Option", "Right ⌥ (Option)")
    assert keys.NAMES["left_command"].symbol == "Left ⌘"
    assert keys.NAMES["right_control"].spoken == "Right Control"
    assert keys.NAMES["left_shift"].popup == "Left ⇧ (Shift)"
    assert keys.NAMES["fn"] == keys.KeyName("Fn", "Fn", "Fn")
    assert not any("⌥" in n.spoken or "⌘" in n.spoken for n in keys.NAMES.values())  # VoiceOver gets words.


def test_a_key_the_table_lacks_is_named_by_its_own_words() -> None:
    assert keys.name_of("caps_lock").symbol == "caps lock"


@pytest.mark.parametrize(
    ("modifiers", "key", "shown"),
    [
        (("command",), "v", "⌘V"),
        (("control", "option"), "v", "⌃⌥V"),
        (("option", "control"), "c", "⌃⌥C"),  # Always in macOS's order, whatever order the modifiers are given in.
        (("command", "shift"), "g", "⇧⌘G"),
        (("command",), ".", "⌘."),
    ],
)
def test_a_chord_is_written_as_macos_writes_it(modifiers: tuple[str, ...], key: str, shown: str) -> None:
    assert keys.chord(modifiers, key) == shown


def test_a_chord_refuses_a_modifier_it_does_not_know() -> None:
    with pytest.raises(ValueError, match="not a modifier"):
        keys.chord(("hyper",), "v")


def test_the_global_shortcuts_are_defined_once() -> None:
    assert [(c.name, c.text) for c in keys.CHORDS] == [("paste_last", "⌃⌥V"), ("copy_last", "⌃⌥X")]
    assert keys.PASTE_LAST.spoken == "Control Option V"


def test_escape_is_told_apart_from_other_keys() -> None:
    assert event(KEY_DOWN, 0x35, HELD) is KeyKind.ESCAPE
    assert event(KEY_UP, 0x35, HELD) is None
