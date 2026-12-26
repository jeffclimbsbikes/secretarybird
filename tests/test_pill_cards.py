from __future__ import annotations

import os
import platform
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import AppKit
import pytest

from secretarybird import keys
from secretarybird.indicator import NoticeKind, State
from secretarybird.macos import runloop
from secretarybird.pill import cards as cards_module
from secretarybird.pill import view as view_module
from secretarybird.pill.cards import CARD_W, MARGIN, Overlay, SBCardView, hint_parts, hint_width
from secretarybird.pill.hover import NOTICE_S, Rect, Screen, reach
from secretarybird.pill.shape import HOVER_SIZE, SIZES, Display
from secretarybird.pill.view import PILL_BOTTOM_PT, REST_WINDOW, STAGE, Look, Pill, SBPillView, make_panel
from secretarybird.ui import design as ui_design
from tests import support

if TYPE_CHECKING:
    from collections.abc import Iterator

SCALE = 2  # Pixels per point, as on a Retina display.
MAIN_BUDGET_MS = 8  # No UI callback on the main thread may run longer than this.
TITLE, DETAIL = "No sound from the microphone", "Check the input, then hold the key again."
PILL_RECT: Rect = (236.0, 14.0, 40.0, 8.0)
MAIN: Screen = ((0.0, 0.0, 1728.0, 1117.0), (0.0, 0.0, 1728.0, 1080.0))  # The pill's display.
# A second display, with its Dock shown.
SIDE: Screen = ((1728.0, -200.0, 1920.0, 1080.0), (1728.0, -130.0, 1920.0, 1080.0))
SCREEN: Rect = MAIN[0]
# The skip goes by the system version, so a macOS 26 run fails if NSGlassEffectView is missing.
BEFORE_MACOS_26 = int(platform.mac_ver()[0].split(".")[0]) < 26
screen = pytest.mark.skipif(
    os.environ.get("SECRETARYBIRD_SCREEN_TESTS") != "1", reason="shows a window: set SECRETARYBIRD_SCREEN_TESTS=1"
)


class Pointer:
    def __init__(self, at: tuple[float, float]) -> None:
        self.at, self.pressed = at, False

    def __call__(self) -> tuple[float, float, bool]:
        return (*self.at, self.pressed)


class StandIn:
    """Stand in for a pill whose panel is never shown, and run its work at once."""

    def __init__(self) -> None:
        self.window = make_panel()
        self.window.setFrame_display_(((0, 0), STAGE), False)
        self.stage = self.window.contentView()
        self.hover, self.holds, self.shown = False, set[str](), list[State]()
        self.on_state: Any = lambda _state: None
        self.on_notice: Any = lambda _title, _detail, _kind: None
        self.on_microphone: Any = lambda: None

    def pill_rect(self) -> Rect:
        return PILL_RECT

    def screen(self) -> Screen:
        return MAIN

    def screen_frame(self) -> Rect:
        return SCREEN

    def screens(self) -> list[Screen]:
        return [MAIN, SIDE]

    def set_hover(self, on: bool) -> None:
        self.hover = on

    def hold_stage(self, holder: str, on: bool) -> None:
        (self.holds.add if on else self.holds.discard)(holder)

    def set_click_through(self, on: bool) -> None:
        self.window.setIgnoresMouseEvents_(on)

    def show(self, state: State) -> None:
        self.shown.append(state)

    def on_main(self, work: Any) -> None:
        work()


Rig = tuple[StandIn, Overlay, Pointer, support.Clock]
SPOKEN: list[str] = []  # What the rig's overlay asked VoiceOver to say.
PRESENTED: list[bool] = []  # One entry each time the rig's card panel would go on or off the screen.
FRONT: list[Rect | None] = [None]  # The front app's top window, as the rig's overlay reads it.


@pytest.fixture
def rig() -> Iterator[Rig]:
    pill, pointer, clock = StandIn(), Pointer((900.0, 500.0)), support.Clock()
    SPOKEN.clear()
    PRESENTED.clear()
    FRONT[0] = None
    overlay = Overlay(
        pill,  # ty: ignore[invalid-argument-type]
        keys.name_of("right_option"),
        pointer=pointer,
        clock=clock,
        display=Display,
        announce=SPOKEN.append,
        front_window=lambda: FRONT[0],
        present=lambda _panel, on: PRESENTED.append(on),
    )
    yield pill, overlay, pointer, clock
    overlay.close()  # Closing leaves no timer to fire in a later test.


def shown_card(overlay: Overlay) -> Rect:
    rect = overlay.card_rect()
    assert rect is not None
    return rect


def test_the_window_takes_the_mouse_only_while_the_pointer_is_over_the_pill_or_the_card(rig: Rig) -> None:
    pill, overlay, pointer, _ = rig
    assert pill.window.ignoresMouseEvents()
    pointer.at = (256.0, 18.0)
    overlay.tick()
    assert not pill.window.ignoresMouseEvents()
    pointer.at = (256.0, 200.0)
    overlay.tick()
    assert pill.window.ignoresMouseEvents()
    pill.on_notice(TITLE, DETAIL, NoticeKind.TROUBLE)
    x, y, w, h = shown_card(overlay)
    assert (w, x + w / 2) == (CARD_W, MAIN[1][2] / 2)  # The bottom centre of the pill's display.
    assert y == PILL_BOTTOM_PT + SIZES[State.TROUBLE][1] + 8
    assert overlay.panel.ignoresMouseEvents()
    pointer.at = (x + w / 2, y + h / 2)
    overlay.tick()
    assert not overlay.panel.ignoresMouseEvents()  # The card's own window takes the click.
    assert pill.window.ignoresMouseEvents()  # The pill's window lets the click through to it.
    pointer.at = (256.0, 18.0)
    overlay.tick()
    assert overlay.panel.ignoresMouseEvents()
    assert not pill.window.ignoresMouseEvents()


def test_hover_and_the_hint_follow_the_pointer_at_rest_only(rig: Rig) -> None:
    pill, overlay, pointer, clock = rig
    pointer.at = (256.0, 18.0)
    overlay.tick()
    clock.ms(149)
    overlay.tick()
    assert (pill.hover, pill.holds) == (False, set())
    clock.ms(1)
    overlay.tick()
    assert (pill.hover, pill.holds, overlay.hint.isHidden()) == (True, {"hint"}, True)  # The hint is at opacity 0.
    for ms, alpha in ((60, 0.5), (60, 1.0)):
        clock.ms(ms)
        overlay.tick()
        assert overlay.hint.alphaValue() == pytest.approx(alpha, abs=0.01)
        assert not overlay.hint.isHidden()
    pill.on_state(State.RECORDING)
    assert (pill.hover, pill.holds, overlay.hint.isHidden()) == (False, set(), True)
    pill.on_state(State.REST)
    clock.ms(151)
    overlay.tick()
    assert pill.hover
    pointer.at = (256.0, 200.0)
    overlay.tick()
    assert (pill.hover, pill.holds, overlay.hint.isHidden()) == (False, set(), True)


def test_the_reach_lies_inside_the_rest_window_and_below_the_hint(rig: Rig) -> None:
    pill, overlay, pointer, clock = rig
    x, y, w, h = reach((REST_WINDOW[0] / 2 - SIZES[State.REST][0] / 2, PILL_BOTTOM_PT, *SIZES[State.REST]))
    assert x >= 0  # A click in the reach belongs to the pill window, never to the app behind it.
    assert x + w <= REST_WINDOW[0]
    assert y > 0  # The bottom points, where an auto-hidden Dock is revealed, stay free.
    assert y + h <= REST_WINDOW[1]
    pointer.at = (256.0, 18.0)
    overlay.tick()
    clock.ms(300)
    overlay.tick()
    top = reach(pill.pill_rect())[1] + h
    # The hint's capsule starts above the reach, so clicks pass through there.
    assert top <= overlay.hint.frame().origin.y + MARGIN
    pointer.at = (256.0, top - 1)
    overlay.tick()
    assert not pill.window.ignoresMouseEvents()
    pointer.at = (256.0, top + 1)
    overlay.tick()
    assert pill.window.ignoresMouseEvents()


def test_a_notice_is_spoken_once_and_labels_the_card_and_the_hint_names_key_and_cancel(rig: Rig) -> None:
    _, overlay, _, _ = rig
    assert overlay.hint.accessibilityLabel() == "Dictate: hold Right Option. Esc cancels."
    assert SPOKEN == []
    rig[0].on_notice(TITLE, DETAIL, NoticeKind.TROUBLE)
    assert [f"{TITLE}. {DETAIL}"] == SPOKEN
    assert overlay.card.accessibilityLabel() == f"{TITLE}. {DETAIL}"
    overlay.tick()
    assert len(SPOKEN) == 1  # Once per notice, not once per reading.


@pytest.mark.parametrize(
    ("kind", "spoken"),
    [
        (NoticeKind.TROUBLE, True),
        (NoticeKind.NOTHING_HEARD, True),
        (NoticeKind.GRANT, True),
        (NoticeKind.DROPPED, False),
        (NoticeKind.COPIED, False),  # The pill speaks Copied as it enters the state, so the card does not.
        (NoticeKind.INFO, False),
    ],
)
def test_voiceover_hears_a_card_only_for_a_failure_nothing_heard_or_a_grant(
    rig: Rig, kind: NoticeKind, *, spoken: bool
) -> None:
    pill, overlay, _, _ = rig
    pill.on_notice(TITLE, DETAIL, kind)
    assert ([f"{TITLE}. {DETAIL}"] if spoken else []) == SPOKEN
    assert overlay.card.accessibilityLabel() == f"{TITLE}. {DETAIL}"  # The card is labelled whatever its kind.


def test_the_notice_shows_its_own_panel_and_hides_it_after_6_s(rig: Rig) -> None:
    pill, overlay, _, clock = rig
    pill.on_notice(TITLE, DETAIL, NoticeKind.TROUBLE)
    assert PRESENTED == [True]
    assert pill.holds == set()  # The card is not on the pill's stage, so the stage need not stay large.
    clock.ms(int(NOTICE_S * 1000) - 1)
    overlay.tick()
    assert PRESENTED == [True]
    clock.ms(1)
    overlay.tick()
    assert PRESENTED == [True, False]
    assert overlay.card_rect() is None


@pytest.mark.parametrize(
    ("front", "screen"),
    [
        ((1900.0, 200.0, 800.0, 600.0), SIDE),  # The window the user types in is on the second display.
        ((100.0, 200.0, 800.0, 600.0), MAIN),  # On the pill's display, the card keeps its place above the pill.
        ((1500.0, 200.0, 800.0, 600.0), SIDE),  # Across the edge, mostly on the second display.
        ((9000.0, 9000.0, 100.0, 100.0), MAIN),  # On no display, so the pill's display is used.
        (None, MAIN),  # No window of the front app is on screen, so the pill's display is used.
    ],
)
def test_the_card_shows_on_the_front_windows_screen_else_on_the_pills(
    rig: Rig, front: Rect | None, screen: Screen
) -> None:
    pill, overlay, _, _ = rig
    FRONT[0] = front
    pill.on_notice(TITLE, DETAIL, NoticeKind.TROUBLE)
    x, y, w, _ = shown_card(overlay)
    ax, ay, aw, _ = screen[1]
    assert x + w / 2 == ax + aw / 2
    assert y == ay + PILL_BOTTOM_PT + SIZES[State.TROUBLE][1] + 8  # Where the card sits above the pill on that display.
    FRONT[0] = (100.0, 200.0, 800.0, 600.0)
    overlay.tick()
    # The place is chosen when the notice arrives, and does not follow the window.
    assert shown_card(overlay)[:2] == (x, y)


def test_the_overlay_reads_no_window_title() -> None:
    for name in support.existing({"pill.cards", "pill.view", "pill.hover", "pill.shape"}):
        assert "kCGWindowName" not in support.sources()[name]


def test_a_click_on_the_card_dismisses_it_and_one_on_the_copied_pill_goes_to_rest(rig: Rig) -> None:
    pill, overlay, pointer, _ = rig
    pill.on_notice(TITLE, DETAIL, NoticeKind.TROUBLE)
    x, y, w, h = shown_card(overlay)
    pointer.at = (x + w / 2, y + h / 2)
    for pressed in (False, True, False):
        pointer.pressed = pressed
        overlay.tick()
    assert PRESENTED == [True, False]
    assert overlay.card_rect() is None
    pointer.at = (256.0, 18.0)
    for pressed in (False, True, False):  # A click at rest does nothing.
        pointer.pressed = pressed
        overlay.tick()
    assert pill.shown == []
    pill.on_state(State.COPIED)
    for pressed in (True, False):
        pointer.pressed = pressed
        overlay.tick()
    assert pill.shown == [State.REST]


def render(view: Any, name: str, rect: Any = None) -> Any:
    rect = view.bounds() if rect is None else rect
    size = AppKit.NSMakeRect(*rect[0], *rect[1]).size if isinstance(rect, tuple) else rect.size
    alpha, planar = True, False
    rep = AppKit.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(  # noqa: E501
        None, int(size.width * SCALE), int(size.height * SCALE), 8, 4, alpha, planar, AppKit.NSDeviceRGBColorSpace, 0, 0
    )
    rep.setSize_(size)
    view.cacheDisplayInRect_toBitmapImageRep_(rect, rep)
    if (folder := os.environ.get("PILL_RENDERS")) is not None:
        png = rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {})
        png.writeToFile_atomically_(str(Path(folder) / f"{name}@{SCALE}x.png"), True)
    return rep


def solid_width(rep: Any, y: float) -> float:
    """Return the solid width, in points, of the row `y` points above the bottom."""
    row = round((rep.size().height - y) * SCALE)
    solid = [x for x in range(rep.pixelsWide()) if rep.colorAtX_y_(x, row).alphaComponent() > 0.5]
    return (max(solid) - min(solid) + 1) / SCALE


def test_a_card_draws_before_any_notice_has_given_it_words() -> None:
    # AppKit may draw the card's view before the first notice, and an error in drawRect_ ends the app.
    card = SBCardView.alloc().initWithFrame_(((0, 0), (CARD_W + 2 * MARGIN, 80)))
    card.display = Display()
    render(card, "card-empty")


def test_the_card_is_232_wide_fits_its_words_and_sits_above_the_pill(rig: Rig) -> None:
    pill, overlay, _, _ = rig
    pill.on_notice(TITLE, DETAIL, NoticeKind.TROUBLE)
    title, detail = (height for _, height in overlay.card.parts)
    assert 14 < title < 20  # One line of 13-point text.
    assert 28 < detail < 36  # This detail wraps to two lines of 12-point text.
    _, y, _, h = shown_card(overlay)
    assert h == pytest.approx(12 + title + 8 + detail + 12)
    assert solid_width(render(overlay.card, "notice"), MARGIN + h / 2) == pytest.approx(CARD_W, abs=1)
    view = SBPillView.alloc().initWithFrame_(pill.stage.bounds())
    view.look, view.guard = (
        Look(State.TROUBLE, hover=False, size=SIZES[State.TROUBLE], heights=[0.0] * 10),
        support.at_once,
    )
    canvas = AppKit.NSView.alloc().initWithFrame_(pill.stage.bounds())
    x = STAGE[0] / 2 - CARD_W / 2  # Where the card sits over the pill's stage on the same display.
    for each in (view, overlay.card):
        canvas.addSubview_(each)
    overlay.card.setFrame_(((x - MARGIN, y - MARGIN), overlay.card.frame().size))
    render(canvas, "notice-above-trouble", ((x - 30, 0), (CARD_W + 60, y + h + 30)))


CARDS = {  # The two-sentence cards, split into title and detail.
    "trouble": (TITLE, DETAIL),
    "nothing_heard": ("Nothing was heard", "Check the microphone."),
    "busy": ("Still finishing the last dictation", "Hold the key again."),
    "paused": ("Paused", "Resume from the menu bar."),
    "loading": ("Loading the model", "Try again in a moment."),
    "old_last": ("The last dictation is from 10:42", "Paste it from the menu."),
    "device": ("AirPods did not start", "Using MacBook Pro Microphone."),
}
LINE_PT = {"title": 17.0, "detail": 16.0}  # One line of 13-point and of 12-point system text.


@pytest.mark.parametrize("kind", CARDS)
def test_each_outcomes_card_holds_its_words_in_at_most_two_lines_each(rig: Rig, kind: str) -> None:
    pill, overlay, _, _ = rig
    title, detail = CARDS[kind]
    pill.on_notice(title, detail, NoticeKind.TROUBLE)
    (_, title_h), (_, detail_h) = overlay.card.parts
    assert 0 < title_h <= 2 * LINE_PT["title"], kind
    assert 0 < detail_h <= 2 * LINE_PT["detail"], kind
    _, _, w, h = shown_card(overlay)
    assert w == CARD_W
    assert h == pytest.approx(title_h + detail_h + 8 + 24)  # The padding and the gap, with no clipping.
    render(overlay.card, f"card-{kind}")


def test_a_reading_of_the_pointer_stays_inside_the_main_threads_budget(rig: Rig) -> None:
    pill, overlay, pointer, _ = rig
    pill.on_notice(TITLE, DETAIL, NoticeKind.TROUBLE)
    pointer.at = (256.0, 18.0)
    times = []
    for _ in range(50):
        start = time.perf_counter()
        overlay.tick()
        times.append(time.perf_counter() - start)
    assert sorted(times)[len(times) // 2] * 1000 < MAIN_BUDGET_MS


def test_the_hint_sits_above_the_hovered_pill() -> None:
    canvas = AppKit.NSView.alloc().initWithFrame_(((0, 0), (300, 140)))
    pill = SBPillView.alloc().initWithFrame_(canvas.bounds())
    pill.look, pill.guard = Look(State.REST, hover=True, size=HOVER_SIZE, heights=[0.0] * 10), support.at_once
    stand_in, pointer, clock = StandIn(), Pointer((256.0, 18.0)), support.Clock()
    stand_in.window.setFrame_display_(((0, 0), (300, 140)), False)
    overlay = Overlay(
        stand_in,  # ty: ignore[invalid-argument-type]
        keys.name_of("right_option"),
        pointer=pointer,
        clock=clock,
        display=lambda: Display(reduce_motion=True),
        announce=lambda _words: None,
    )
    try:
        clock.ms(150)
        # After 150 ms with the pointer over the pill, the hint is at full opacity, as Reduce Motion shows it.
        overlay.tick()
        assert overlay.hint.alphaValue() == 1
        canvas.addSubview_(pill)
        canvas.addSubview_(overlay.hint)
        rep = render(canvas, "hover-with-hint")
        hint = render(overlay.hint, "hint")
    finally:
        overlay.close()
    hint_w = solid_width(hint, MARGIN + 14)
    # The width of "Dictate", the keycap and the cancel words.
    assert hint_w == pytest.approx(hint_width(hint_parts("Right ⌥")), abs=1)
    assert 170 < hint_w < 260
    assert solid_width(rep, PILL_BOTTOM_PT + 15) == pytest.approx(HOVER_SIZE[0], abs=1)
    assert solid_width(rep, PILL_BOTTOM_PT + 30 + 8 + 14) == pytest.approx(hint_w, abs=1)
    assert all(0 < part.size().height < 20 for part in hint_parts("Right ⌥"))  # One line of 12-point text.


def spin(seconds: float) -> None:
    AppKit.NSRunLoop.currentRunLoop().runUntilDate_(AppKit.NSDate.dateWithTimeIntervalSinceNow_(seconds))


@screen
def test_on_screen_the_window_takes_the_mouse_and_grows_only_while_hovering_the_pill() -> None:
    runloop.use_accessory_policy()  # Terminal mode does this before it shows the pill.
    pill = Pill()
    pointer = Pointer((0.0, 0.0))
    overlay = Overlay(pill, keys.name_of("right_option"), pointer=pointer)
    try:
        spin(0.2)
        assert pill.window.ignoresMouseEvents()
        assert tuple(pill.window.frame().size) == REST_WINDOW
        x, y, w, h = pill.pill_rect()
        pointer.at = (x + w / 2, y + h / 2)
        spin(0.6)  # The next reading, then 150 ms of hover and the fade.
        assert not pill.window.ignoresMouseEvents()
        assert pill.hover
        assert tuple(pill.window.frame().size) == STAGE
        assert overlay.hint.alphaValue() == pytest.approx(1.0)
        pointer.at = (x + w / 2, y + 300)
        spin(0.5)
        assert pill.window.ignoresMouseEvents()
        assert not pill.hover
        assert tuple(pill.window.frame().size) == REST_WINDOW
        worker = threading.Thread(target=lambda: (pill.notice(TITLE, DETAIL), pill.show(State.TROUBLE)))
        worker.start()
        worker.join()
        spin(0.8)  # Trouble is over, but the card stays in its own window.
        assert pill.state is State.REST
        assert overlay.panel.isVisible()
        assert not overlay.panel.isKeyWindow()
        assert tuple(pill.window.frame().size) == REST_WINDOW
    finally:
        overlay.close()
        pill.close()


@pytest.mark.skipif(BEFORE_MACOS_26, reason="NSGlassEffectView needs macOS 26")
def test_the_cards_backdrop_is_glass_where_appkit_has_it_with_a_border_under_increase_contrast() -> None:
    plain = view_module.glass_backdrop(16.0, Display())
    assert plain.isKindOfClass_(AppKit.NSGlassEffectView)
    assert plain.layer().borderWidth() == 0.0
    assert view_module.glass_backdrop(16.0, Display(increase_contrast=True)).layer().borderWidth() == 1.0


def test_without_glass_the_backdrop_is_the_hud_blur(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(view_module, "glass_effect_class", lambda: None)
    older = view_module.glass_backdrop(16.0, Display())
    assert older.isKindOfClass_(AppKit.NSVisualEffectView)
    assert older.material() == AppKit.NSVisualEffectMaterialHUDWindow
    assert older.layer().cornerRadius() == 16.0


def hex_of(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{round(c * 255):02X}" for c in rgb)


def over_white(rgb: tuple[float, float, float], alpha: float) -> str:
    return hex_of(tuple(alpha * c + (1 - alpha) for c in rgb))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("alpha", [view_module.TROUBLE_GLASS_ALPHA, view_module.GLASS_ALPHA])
def test_card_and_pill_words_read_over_a_white_backdrop_whatever_the_glass_shows(alpha: float) -> None:
    """Check that the near-black fill drawn under the glass keeps text legible over the brightest page."""
    behind = over_white(view_module.GLASS, alpha)
    for words in (cards_module.DETAIL_RGB, view_module.WHITE):
        assert ui_design.contrast(hex_of(words), behind) >= ui_design.TEXT_CONTRAST_MIN


def test_the_active_pills_edge_is_past_three_to_one_on_black() -> None:
    edge = hex_of(tuple(view_module.EDGE_ALPHA for _ in range(3)))  # ty: ignore[invalid-argument-type]
    assert ui_design.contrast(edge, "#000000") >= 3.0


def test_the_waiting_card_goes_when_the_microphone_opens_or_the_press_ends_and_no_other_card_does(rig: Rig) -> None:
    pill, overlay, _, _ = rig
    pill.on_notice("Waiting for audio to stop…", DETAIL, NoticeKind.WAITING)
    assert overlay.card_rect() is not None
    pill.on_state(State.RECORDING)  # Starting counts as Recording, so this does not end the wait.
    assert overlay.card_rect() is not None
    pill.on_microphone()
    assert overlay.card_rect() is None
    pill.on_notice("Waiting for audio to stop…", DETAIL, NoticeKind.WAITING)
    pill.on_state(State.REST)
    assert overlay.card_rect() is None
    pill.on_notice(TITLE, DETAIL, NoticeKind.TROUBLE)
    pill.on_microphone()
    assert overlay.card_rect() is not None  # A card that is not the wait stays.
