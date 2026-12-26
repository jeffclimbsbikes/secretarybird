"""Define the dictation key and decide what one raw keyboard event means for it, without macOS calls."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, get_args

KEY_DOWN, KEY_UP, FLAGS_CHANGED = 10, 11, 12  # CGEventType
HID_SYSTEM_STATE = 1  # kCGEventSourceStateHIDSystemState
ESCAPE_KEYCODE = 0x35  # kVK_Escape

SHIFT, CONTROL, OPTION, COMMAND, FN = 0x020000, 0x040000, 0x080000, 0x100000, 0x800000  # kCGEventFlagMask*


@dataclass(frozen=True)
class DictationKey:
    """Describe a modifier by its virtual key code, its device-dependent flag bit and its side-blind flag."""

    keycode: int
    mask: int
    poll_mask: int


Modifier = Literal[
    "fn",
    "left_control",
    "left_shift",
    "right_shift",
    "left_command",
    "right_command",
    "left_option",
    "right_option",
    "right_control",
]
DICTATION_KEYS: dict[Modifier, DictationKey] = {
    "fn": DictationKey(0x3F, FN, FN),  # kVK_Function, NX_SECONDARYFNMASK
    "left_control": DictationKey(0x3B, 0x0001, CONTROL),  # kVK_Control, NX_DEVICELCTLKEYMASK
    "left_shift": DictationKey(0x38, 0x0002, SHIFT),  # kVK_Shift, NX_DEVICELSHIFTKEYMASK
    "right_shift": DictationKey(0x3C, 0x0004, SHIFT),  # kVK_RightShift, NX_DEVICERSHIFTKEYMASK
    "left_command": DictationKey(0x37, 0x0008, COMMAND),  # kVK_Command, NX_DEVICELCMDKEYMASK
    "right_command": DictationKey(0x36, 0x0010, COMMAND),  # kVK_RightCommand, NX_DEVICERCMDKEYMASK
    "left_option": DictationKey(0x3A, 0x0020, OPTION),  # kVK_Option, NX_DEVICELALTKEYMASK
    "right_option": DictationKey(0x3D, 0x0040, OPTION),  # kVK_RightOption, NX_DEVICERALTKEYMASK
    "right_control": DictationKey(0x3E, 0x2000, CONTROL),  # kVK_RightControl, NX_DEVICERCTLKEYMASK
}
_BY_KEYCODE = {key.keycode: key for key in DICTATION_KEYS.values()}


def modifier(name: str) -> Modifier | None:
    return next((key for key in DICTATION_KEYS if key == name), None)


class KeyKind(StrEnum):
    DOWN = "down"
    UP = "up"
    OTHER = "other key"  # Early in a hold, it makes a chord, not a dictation.
    ESCAPE = "escape"  # Another key too, but later in a hold it cancels the paste.


ANOTHER_KEY = frozenset({KeyKind.OTHER, KeyKind.ESCAPE})  # A key that is not the dictation key went down.

# What another key does once a hold is too long to be a chord. Esc always cancels.
StrayKeys = Literal["paste", "copy", "cancel"]
STRAY_KEYS = get_args(StrayKeys)


@dataclass(frozen=True)
class KeyEvent:
    kind: KeyKind
    t: int  # Nanoseconds on the program's clock.


# Listed in the order macOS writes chords.
MODIFIER_SYMBOLS = {"control": "⌃", "option": "⌥", "shift": "⇧", "command": "⌘"}
MODIFIER_WORDS = {"control": "Control", "option": "Option", "shift": "Shift", "command": "Command", "fn": "Fn"}


@dataclass(frozen=True)
class KeyName:
    """Hold a key's names for interface text, VoiceOver and the key popup."""

    symbol: str  # "Right ⌥"
    spoken: str  # "Right Option"
    popup: str  # "Right ⌥ (Option)"


def _name(key: str) -> KeyName:
    side, _, modifier = key.rpartition("_")
    words = MODIFIER_WORDS[modifier]
    if not side:
        return KeyName(words, words, words)
    symbol = f"{side.title()} {MODIFIER_SYMBOLS[modifier]}"
    return KeyName(symbol, f"{side.title()} {words}", f"{symbol} ({words})")


NAMES: dict[str, KeyName] = {key: _name(key) for key in DICTATION_KEYS}


def name_of(key: str) -> KeyName:
    """Return a key's names. An unknown key is named by its own words."""
    found = NAMES.get(key)
    if found is not None:
        return found
    words = key.replace("_", " ")
    return KeyName(words, words, words)


def chord(modifiers: tuple[str, ...], key: str) -> str:
    """Write a shortcut the way macOS does, so ("control", "option") with "v" gives "⌃⌥V"."""
    unknown = set(modifiers) - set(MODIFIER_SYMBOLS)
    if unknown:
        raise ValueError(f"not a modifier: {sorted(unknown)}")
    return "".join(MODIFIER_SYMBOLS[m] for m in MODIFIER_SYMBOLS if m in modifiers) + key.upper()


@dataclass(frozen=True)
class Chord:
    name: str
    key: str
    modifiers: tuple[str, ...]
    key_code: int

    @property
    def text(self) -> str:
        return chord(self.modifiers, self.key)

    @property
    def spoken(self) -> str:
        """Return the shortcut as VoiceOver says it, such as "Control Option V"."""
        words = [MODIFIER_WORDS[m] for m in MODIFIER_SYMBOLS if m in self.modifiers]
        return " ".join([*words, self.key.upper()])


PASTE = chord(("command",), "v")
GO_TO_FOLDER = chord(("command", "shift"), "g")  # Go to Folder in an Open panel.
PASTE_LAST = Chord("paste_last", "v", ("control", "option"), 0x09)  # kVK_ANSI_V
COPY_LAST = Chord("copy_last", "x", ("control", "option"), 0x07)  # kVK_ANSI_X, because Rectangle binds ⌃⌥C.
CHORDS = (PASTE_LAST, COPY_LAST)


def classify(event_type: int, keycode: int, flags: int, source: int, key: DictationKey) -> KeyKind | None:
    """Return what one keyboard event means for the dictation key, or None if it means nothing."""
    if source != HID_SYSTEM_STATE:  # Only the keyboard driver counts, never posted keys such as our own paste.
        return None
    if event_type == FLAGS_CHANGED and keycode == key.keycode:
        if not flags & key.mask:
            return KeyKind.UP
        # Another modifier held at the same time makes a chord.
        others = sum(k.mask for k in DICTATION_KEYS.values() if k is not key)
        return KeyKind.OTHER if flags & others else KeyKind.DOWN
    if event_type == FLAGS_CHANGED:
        other = _BY_KEYCODE.get(keycode)  # Caps Lock and other unlisted modifiers count as another key going down.
        return None if other is not None and not flags & other.mask else KeyKind.OTHER
    if event_type != KEY_DOWN:
        return None
    return KeyKind.ESCAPE if keycode == ESCAPE_KEYCODE else KeyKind.OTHER
