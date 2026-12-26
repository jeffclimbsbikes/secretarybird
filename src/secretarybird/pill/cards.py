"""Draw the pill's hint and notice card.

The mouse buttons are polled instead of read from AppKit events, so hover.py decides what counts as a click.
"""

from __future__ import annotations

import importlib
import time
from typing import TYPE_CHECKING, Any

from secretarybird.indicator import NoticeKind, State
from secretarybird.macos import desktop, timers
from secretarybird.pill.hover import REACH_FLOOR_PT, Hover, Notice, Rect, Screen, flipped, screen_of
from secretarybird.pill.shape import ANNOUNCED_NOTICES, HOVER_SIZE, SIZES, Display
from secretarybird.pill.view import (
    CONTRAST_EDGE_ALPHA,
    DETAIL_RGB,
    EDGE_ALPHA,
    EDGE_PT,
    GLASS,
    KEY_CAP_ALPHA,
    KEY_CAP_PAD,
    KEY_CAP_RADIUS,
    KEY_PT,
    OPAQUE,
    PILL_BOTTOM_PT,
    SHINE_ALPHA,
    TEXT_PT,
    TROUBLE_GLASS_ALPHA,
    WHITE,
    AppKit,
    _box,
    _colour,
    _rect,
    announce,
    display,
    glass_backdrop,
    make_panel,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from secretarybird.keys import KeyName
    from secretarybird.pill.view import Pill

LEFT_BUTTON = 1  # The left button's bit in NSEvent.pressedMouseButtons.

HINT_WORDS, HINT_CANCEL = "Dictate", "Esc cancels"
HINT_H, HINT_PAD, HINT_GAP = 28.0, 12.0, 8.0
HINT_FILL = (14 / 255, 14 / 255, 17 / 255)  # A solid fill, darker than the glass.
ABOVE_PT = 8.0  # The gap above the pill.
CARD_W, CARD_PAD, CARD_RADIUS, CARD_GAP = 232.0, (14.0, 12.0), 16.0, 8.0
TITLE_PT = 13.0
# Each shadow is (alpha, blur, drop).
SHADOW: dict[str, tuple[float, float, float]] = {"hint": (0.24, 20.0, 8.0), "card": (0.30, 30.0, 12.0)}
MARGIN = 44.0  # Leaves room for the shadows.
WRAP = AppKit.NSStringDrawingUsesLineFragmentOrigin


def _words(text: str, font: Any, rgb: tuple[float, float, float] = WHITE) -> Any:
    attributes = {AppKit.NSFontAttributeName: font, AppKit.NSForegroundColorAttributeName: _colour(rgb)}
    return AppKit.NSAttributedString.alloc().initWithString_attributes_(text, attributes)


def _font(pt: float, weight: str, *, mono: bool = False) -> Any:
    make = AppKit.NSFont.monospacedSystemFontOfSize_weight_ if mono else AppKit.NSFont.systemFontOfSize_weight_
    return make(pt, getattr(AppKit, f"NSFontWeight{weight}"))


def _shadowed(kind: str, path: Any) -> None:
    """Fill `path` in the current colour, with the hint or card shadow."""
    alpha, blur, drop = SHADOW[kind]
    AppKit.NSGraphicsContext.saveGraphicsState()
    shadow = AppKit.NSShadow.alloc().init()
    shadow.setShadowOffset_((0, -drop))
    shadow.setShadowBlurRadius_(blur)
    shadow.setShadowColor_(_colour((0, 0, 0), alpha))
    shadow.set()
    path.fill()
    AppKit.NSGraphicsContext.restoreGraphicsState()


def hint_width(parts: tuple[Any, Any, Any]) -> float:
    words, key, cancel = (part.size().width for part in parts)
    return float(2 * HINT_PAD + words + HINT_GAP + 2 * KEY_CAP_PAD[0] + key + HINT_GAP + cancel)


class SBHintView(AppKit.NSView):
    """Draw the hint: "Dictate", the key in a cap, and "Esc cancels". Set `parts` first."""

    def drawRect_(self, _dirty: object) -> None:
        _colour(HINT_FILL).set()
        _shadowed("hint", _box(MARGIN, MARGIN, self.bounds().size.width - 2 * MARGIN, HINT_H))
        words, key, cancel = self.parts
        x, cy = MARGIN + HINT_PAD, MARGIN + HINT_H / 2
        words.drawAtPoint_((x, cy - words.size().height / 2))
        x += words.size().width + HINT_GAP
        cap_w, cap_h = key.size().width + 2 * KEY_CAP_PAD[0], key.size().height + 2 * KEY_CAP_PAD[1]
        _colour(WHITE, KEY_CAP_ALPHA).set()
        _box(x, cy - cap_h / 2, cap_w, cap_h, KEY_CAP_RADIUS).fill()
        key.drawAtPoint_((x + KEY_CAP_PAD[0], cy - key.size().height / 2))
        x += cap_w + HINT_GAP
        cancel.drawAtPoint_((x, cy - cancel.size().height / 2))


class SBCardView(AppKit.NSView):
    """Draw the notice card, with its title and detail on dark glass. Set `display` first."""

    parts: tuple[tuple[Any, float], ...] | list[tuple[Any, float]] = ()  # AppKit may draw before the first notice.

    def drawRect_(self, _dirty: object) -> None:
        h = self.bounds().size.height - 2 * MARGIN
        _colour(GLASS, OPAQUE if self.display.reduce_transparency else TROUBLE_GLASS_ALPHA).set()
        _shadowed("card", _box(MARGIN, MARGIN, CARD_W, h, CARD_RADIUS))
        shine = _box(MARGIN, MARGIN, CARD_W, h, CARD_RADIUS)  # A crescent of shine along the top edge.
        shine.appendBezierPath_(_box(MARGIN, MARGIN - EDGE_PT, CARD_W, h, CARD_RADIUS))
        shine.setWindingRule_(AppKit.NSWindingRuleEvenOdd)
        _colour(WHITE, SHINE_ALPHA).set()
        shine.fill()
        rim = _box(MARGIN + EDGE_PT / 2, MARGIN + EDGE_PT / 2, CARD_W - EDGE_PT, h - EDGE_PT, CARD_RADIUS)
        rim.setLineWidth_(EDGE_PT)
        _colour(WHITE, CONTRAST_EDGE_ALPHA if self.display.increase_contrast else EDGE_ALPHA).set()
        rim.stroke()
        top = MARGIN + h - CARD_PAD[1]
        for part, height in self.parts:
            top -= height
            part.drawWithRect_options_(((MARGIN + CARD_PAD[0], top), (CARD_W - 2 * CARD_PAD[0], height)), WRAP)
            top -= CARD_GAP


def card_parts(title: str, detail: str) -> list[tuple[Any, float]]:
    """Return the title and detail, each with its wrapped height."""
    parts = [_words(title, _font(TITLE_PT, "Medium")), _words(detail, _font(TEXT_PT, "Regular"), DETAIL_RGB)]
    wrap = (CARD_W - 2 * CARD_PAD[0], 1e4)
    return [(part, float(part.boundingRectWithSize_options_(wrap, WRAP).size.height)) for part in parts]


def hint_parts(key: str) -> tuple[Any, Any, Any]:
    return (
        _words(HINT_WORDS, _font(TEXT_PT, "Regular")),
        _words(key, _font(KEY_PT, "Regular", mono=True)),
        _words(HINT_CANCEL, _font(TEXT_PT, "Regular"), DETAIL_RGB),
    )


def front_window() -> Rect | None:
    """Return the bounds of the front app's top window, in AppKit coordinates."""
    quartz: Any = importlib.import_module("Quartz")
    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        return None
    info = desktop.top_window(int(app.processIdentifier()))
    if info is None:
        return None
    listed = AppKit.NSScreen.screens()
    if not listed:  # While displays change, macOS can list none for a moment.
        return None
    main = listed[0].frame().size.height
    b = info.get(quartz.kCGWindowBounds)
    return flipped((float(b["X"]), float(b["Y"]), float(b["Width"]), float(b["Height"])), float(main))


def present(panel: Any, on: bool) -> None:
    """Show the card's panel without activating the app, or hide it."""
    if on:
        panel.orderFrontRegardless()
    else:
        panel.orderOut_(None)


def pointer() -> tuple[float, float, bool]:
    """Return the pointer's position in screen points, and whether the primary button is down."""
    at = AppKit.NSEvent.mouseLocation()
    return float(at.x), float(at.y), bool(AppKit.NSEvent.pressedMouseButtons() & LEFT_BUTTON)


class Overlay:
    """Manage the hint, the notice card and the pointer poll for one pill. Use it on the main thread only."""

    def __init__(
        self,
        pill: Pill,
        key: KeyName,
        *,
        pointer: Callable[[], tuple[float, float, bool]] = pointer,
        clock: Callable[[], float] = time.monotonic,
        display: Callable[[], Display] = display,
        announce: Callable[[str], None] = announce,
        front_window: Callable[[], Rect | None] = front_window,
        present: Callable[[Any, bool], None] = present,
    ) -> None:
        self._pill, self._pointer, self._holds = pill, pointer, set[str]()
        self._timer: timers.Timer | None = None
        self._display, self._front_window, self._present = display, front_window, present
        self._on: Screen | None = None  # Chosen when the notice arrives.
        self._up = False  # True while the card panel is on screen.
        self.panel = make_panel()
        self.hover, self.notice = Hover(clock, lambda: display().reduce_motion), Notice(clock)
        self._waiting = False
        self.hint, self.card = SBHintView.alloc().init(), SBCardView.alloc().init()
        self.card.display = Display()
        self.hint.parts = hint_parts(key.symbol)
        self.hint.setAccessibilityElement_(True)
        self.hint.setAccessibilityRole_(AppKit.NSAccessibilityStaticTextRole)
        self.hint.setAccessibilityLabel_(f"{HINT_WORDS}: hold {key.spoken}. {HINT_CANCEL}.")
        self.card.setAccessibilityElement_(True)
        self.card.setAccessibilityRole_(AppKit.NSAccessibilityStaticTextRole)
        self.hint.setWantsLayer_(True)  # A layer makes its opacity apply.
        self.blur = glass_backdrop(CARD_RADIUS, display())
        self.hint.setHidden_(True)
        pill.stage.addSubview_(self.hint)
        for view in (self.blur, self.card):
            self.panel.contentView().addSubview_(view)
        on_state, on_notice = pill.on_state, pill.on_notice

        def state_changed(state: State) -> None:
            on_state(state)
            self.hover.state = state
            if state is not State.RECORDING:  # Starting counts as Recording, so a wait ends at the microphone below.
                self._stop_waiting()
            pill.on_main(self.tick)

        def noticed(title: str, detail: str, kind: NoticeKind) -> None:
            on_notice(title, detail, kind)
            self._waiting = kind is NoticeKind.WAITING
            self.notice.show(title, detail)
            self._on = self._card_screen()
            self.card.parts = card_parts(title, detail)
            self.card.setAccessibilityLabel_(f"{title}. {detail}")
            if kind in ANNOUNCED_NOTICES:  # A refused press or a note is shown but not spoken.
                announce(f"{title}. {detail}")
            self.tick()

        def microphone_opened() -> None:
            on_microphone()
            self._stop_waiting()

        on_microphone = pill.on_microphone
        pill.on_state, pill.on_notice, pill.on_microphone = state_changed, noticed, microphone_opened
        self.tick()

    def _stop_waiting(self) -> None:
        """Take the "waiting for audio" card down, because the microphone is open or the press is over."""
        if self._waiting:
            self._waiting = False
            self.notice.dismiss()
            self.tick()

    def card_rect(self) -> Rect | None:
        """Return the screen rectangle of the card's glass while the notice shows, otherwise None."""
        if self.notice.words() is None:
            return None
        r = self.panel.convertRectToScreen_(self.blur.frame())
        return float(r.origin.x), float(r.origin.y), float(r.size.width), float(r.size.height)

    def tick(self) -> None:
        """Place the card, read the pointer, apply it, and schedule the next read."""
        self._card()
        x, y, pressed = self._pointer()
        frame = self._pill.screen_frame()
        floor = (0.0 if frame is None else frame[1]) + REACH_FLOOR_PT
        seen = self.hover.read((x, y), self._pill.pill_rect(), self.card_rect(), pressed=pressed, floor=floor)
        if seen.click == "card":
            self.notice.dismiss()
            self._card()
        elif seen.click == "pill" and self.hover.state is State.COPIED:
            self._pill.show(State.REST)
        if seen.hover != self._pill.hover:
            self._pill.set_hover(seen.hover)
        self._hold("hint", on=seen.hover)
        self._pill.set_click_through(seen.over != "pill")
        self.panel.setIgnoresMouseEvents_(seen.over != "card")
        w = hint_width(self.hint.parts) + 2 * MARGIN
        bottom = PILL_BOTTOM_PT + HOVER_SIZE[1] + ABOVE_PT - MARGIN
        self.hint.setFrame_(((self._middle() - w / 2, bottom), (w, HINT_H + 2 * MARGIN)))
        self.hint.setAlphaValue_(seen.hint)
        self.hint.setHidden_(seen.hint <= 0)
        if self._timer is not None:
            self._timer.cancel()
        self._timer = timers.after(min(seen.wait, self.notice.left()), lambda: self._pill.on_main(self.tick))

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.hint.removeFromSuperview()
        self._show_panel(on=False)

    def _hold(self, holder: str, *, on: bool) -> None:
        if (holder in self._holds) != on:
            (self._holds.add if on else self._holds.discard)(holder)
            self._pill.hold_stage(holder, on)

    def _middle(self) -> float:
        return float(self._pill.stage.bounds().size.width / 2)

    def _card_screen(self) -> Screen | None:
        """Return the screen of the front app's top window, or the pill's screen, or None if no display is listed."""
        front = self._front_window()
        on = None if front is None else screen_of(front, self._pill.screens())
        return self._pill.screen() if on is None else on

    def _show_panel(self, *, on: bool) -> None:
        if on != self._up:
            self._up = on
            self._present(self.panel, on)

    def _card(self) -> None:
        """Show the card above the pill's place on its screen while the notice lasts, and hide it otherwise."""
        shown = self.notice.words() is not None
        self.card.display = settings = self._display()
        self.blur.setHidden_(settings.reduce_transparency)
        if not shown or self._on is None:
            self._show_panel(on=False)
            return
        h = sum(height for _, height in self.card.parts) + CARD_GAP + 2 * CARD_PAD[1]
        ax, ay, aw, _ = self._on[1]
        left, bottom = ax + aw / 2 - CARD_W / 2, ay + PILL_BOTTOM_PT + SIZES[State.TROUBLE][1] + ABOVE_PT
        frame = ((left - MARGIN, bottom - MARGIN), (CARD_W + 2 * MARGIN, h + 2 * MARGIN))
        if _rect(self.panel.frame()) != (frame[0][0], frame[0][1], frame[1][0], frame[1][1]):
            self.panel.setFrame_display_(frame, True)
        self.card.setFrame_(((0, 0), frame[1]))
        self.blur.setFrame_(((MARGIN, MARGIN), (CARD_W, h)))
        self._show_panel(on=True)


def attach(pill: Pill, key: KeyName) -> Overlay:
    """Give the pill its hover, hint and notice card."""
    return Overlay(pill, key)
