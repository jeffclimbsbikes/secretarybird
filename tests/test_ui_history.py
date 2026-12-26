from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, override

import AppKit
import pytest

from secretarybird import dictionary, history, keys, logs, store
from secretarybird.dictionary import Term
from secretarybird.history import Dictation, Reader
from secretarybird.macos import runloop
from secretarybird.store import Correction
from secretarybird.ui import design as ui_design
from secretarybird.ui import history as ui_history
from secretarybird.ui import shell as ui_window
from secretarybird.ui.design import ROW_HISTORY_PT
from secretarybird.ui.history import (
    CROSSES_TERM,
    GUARD_CASING,
    GUARD_HEARD,
    TOO_MANY_WORDS,
    FixDraft,
    HistoryModel,
    HistoryPage,
    Parts,
    Refused,
    State,
    Target,
    fix_target,
    load,
)
from secretarybird.ui.shell import HISTORY, Actions, Shell
from tests import support

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_files = support.only_tmp_files

PACIFIC = timezone(timedelta(hours=-8))
NOW = datetime(2026, 11, 27, 10, 42, tzinfo=PACIFIC)
TODAY = NOW.astimezone().date()
SENTINEL = "ZQXJ sentinel words"
SCREEN_S = 0.5


def record(ident: str, text: str, when: datetime = NOW, **more: Any) -> dict[str, Any]:
    return {
        "id": ident,
        "time": when.isoformat(timespec="seconds"),
        "app": {"name": "Slack", "bundle_id": "com.tinyspeck.slackmacgap"},
        "outcome": "pasted",
        "reason": "",
        "text": text,
        "timings_ms": {"release_to_paste": 512.0},
        **more,
    }


def dictation(ident: str, text: str, when: datetime = NOW, **more: Any) -> Dictation:
    made = Dictation.from_record(record(ident, text, when, **more))
    assert made is not None
    return made


def item(text: str, fixes: tuple[Correction, ...] = (), ident: str = "d-1") -> ui_history.Item:
    return ui_history.make_item(dictation(ident, text), fixes, "Today")


def answer_now(work: Callable[[], object], done: Callable[[object], None]) -> None:
    """Act as a worker that runs each job at once on the calling thread."""
    try:
        result = work()
    except Exception as error:  # Pass the exception on, as the real workers do.
        result = error
    done(result)


@dataclass
class Later:
    jobs: list[tuple[Callable[[], object], Callable[[object], None]]] = field(default_factory=list)

    def __call__(self, work: Callable[[], object], done: Callable[[object], None]) -> None:
        self.jobs.append((work, done))

    def run_all(self) -> None:
        jobs, self.jobs = self.jobs, []
        for work, done in jobs:
            answer_now(work, done)


@dataclass
class Stand:
    folder: Path
    shell: Shell
    page: HistoryPage
    log: support.Logged
    copied: list[str]
    store: dictionary.DictionaryFile
    recent: history.Recent
    clock: list[float]


def write_records(folder: Path, records: list[dict[str, Any]]) -> None:
    saver = support.history_in(folder)
    for line in records:
        assert saver.save(line, None) is None


def reader(folder: Path) -> Reader:
    return Reader(folder, support.TEST_KEY)


def stand(
    folder: Path,
    records: list[dict[str, Any]] | None = None,
    *,
    run: Callable[..., None] = answer_now,
    writer: Callable[..., None] = answer_now,
    copy: Callable[[str], object] | None = None,
    ask: Callable[[Any, Callable[[], None]], None] = lambda _window, _then: pytest.fail("an alert would show"),
) -> Stand:
    write_records(folder, records if records is not None else [record("d-1", "We ship the former IM fix after lunch.")])
    copied: list[str] = []
    clock = [100.0]
    store = dictionary.DictionaryFile(folder / "dictionary.toml")
    recent = history.Recent()
    recent.seed(reader(folder))
    log = support.Logged()
    parts = Parts(
        reader=reader(folder),
        store=store,
        writer=writer,
        run=run,
        copy=copy or copied.append,
        key=keys.name_of("right_option"),
        recent=recent,
        ask=ask,
        clock=lambda: clock[0],
        today=lambda: TODAY,
    )
    shell = Shell({HISTORY.name: ui_history.factory(parts)}, Actions(lambda: "", lambda: ""))
    shell.prepare(HISTORY.name)
    page = shell.page()
    assert isinstance(page, HistoryPage)
    return Stand(folder, shell, page, log, copied, store, recent, clock)


def select_words(page: HistoryPage, words: str) -> None:
    item = page.model.selected_item()
    assert item is not None
    start = item.fixed.text.index(words)
    begin = ui_history.to_utf16(item.fixed.text, start)
    page.text.setSelectedRange_((begin, ui_history.to_utf16(item.fixed.text, start + len(words)) - begin))


def no_sentinel_in_lines(log: support.Logged) -> None:
    for _level, event, fields in log.lines:
        line = logs.LINES[event](dict(fields))
        assert SENTINEL not in line
        assert SENTINEL not in repr(fields)


def test_a_read_gives_the_newest_first_in_day_groups_with_corrections_applied(tmp_path: Path) -> None:
    write_records(
        tmp_path,
        [
            record("old", "from the day before", NOW - timedelta(days=1)),
            record("new", "the engine dot pie file"),
            record("older", "much earlier", NOW - timedelta(days=4)),
        ],
    )
    start = "the engine dot pie file".index("dot pie")
    reader(tmp_path).add_correction(Correction("new", start, start + 7, "dot pie", ".py"))
    loaded = load(reader(tmp_path), TODAY)
    assert [(i.id, i.day) for i in loaded.items] == [
        ("new", "Today"),
        ("old", "Yesterday"),
        ("older", history.day_label(TODAY - timedelta(days=4), TODAY)),
    ]
    assert loaded.items[0].fixed.text == "the engine .py file"
    assert loaded.problems == ()
    model = HistoryModel(lambda: TODAY)
    model.loaded(loaded)
    assert [type(r).__name__ for r in model.rows] == ["Header", "Item", "Header", "Item", "Header", "Item"]
    assert (model.state, model.selected, model.subtitle()) == (State.LIST, "new", "3 dictations")


def test_search_reads_the_fixed_text_the_model_text_and_the_app_ignoring_case() -> None:
    fixed = item("the engine dot pie file", (Correction("a", 11, 18, "dot pie", ".py"),), "a")
    other = ui_history.make_item(dictation("b", "Lunch at noon", app={"name": "Mail"}), (), "Today")
    model = HistoryModel(lambda: TODAY)
    model.loaded(ui_history.Loaded((fixed, other)))
    for query, found in ((".PY", ["a"]), ("dot pie", ["a"]), ("mail", ["b"]), ("", ["a", "b"])):
        model.search(query)
        assert [r.id for r in model.rows if isinstance(r, ui_history.Item)] == found
    model.search("mail")
    assert (model.selected, model.subtitle()) == ("b", "1 of 2 dictations")
    model.search("nothing like it")
    assert (model.state, model.selected, model.rows) == (State.NO_MATCH, None, [])


def test_the_states_for_no_dictations_and_for_a_file_that_cannot_be_read() -> None:
    model = HistoryModel(lambda: TODAY)
    assert model.state is State.LOADING
    model.loaded(ui_history.Loaded())
    assert model.state is State.EMPTY
    model.loaded(ui_history.Loaded(problems=("dictations.jsonl could not be read: line 3 is not JSON",) * 3))
    assert model.state is State.UNREADABLE
    assert model.problem_line() == "dictations.jsonl could not be read: line 3 is not JSON (and 2 more)"


def test_a_dictation_finished_while_open_goes_on_top_and_one_during_a_read_is_not_lost() -> None:
    model = HistoryModel(lambda: TODAY)
    first = item("first", ident="a")
    late = dictation("b", "finished while the read ran")
    model.loaded(ui_history.Loaded((first,)), pending=[late, dictation("a", "already read")])
    assert [i.id for i in model.items] == ["b", "a"]
    model.dictated(dictation("c", "newest"))
    assert [i.id for i in model.items] == ["c", "b", "a"]
    assert model.selected == "b"  # The user's selection stays.


def test_drop_forgets_every_text() -> None:
    model = HistoryModel(lambda: TODAY)
    model.loaded(ui_history.Loaded((item("words"),)))
    model.search("wor")
    model.drop()
    assert (model.items, model.rows, model.fixes, model.selected, model.query) == ([], [], {}, None, "")
    assert model.state is State.LOADING


def test_the_row_and_detail_words() -> None:
    copied = ui_history.make_item(
        dictation("a", "one two three", outcome="copied", reason="the app changed", timings_ms={}), (), "Today"
    )
    pasted = item("one")
    assert (ui_history.badge(copied), ui_history.badge(pasted)) == ("Copied", "")
    assert ui_history.meta_line(copied) == "Copied: the app changed."
    assert ui_history.meta_line(pasted) == "Pasted into Slack"  # Its release-to-paste time stays in the log.
    assert ui_history.detail_header(pasted) == ("Slack", f"Fri 27 Nov, {ui_history.row_time(NOW)} · 1 word")
    assert ui_history.row_time(None) == ""
    undated = ui_history.make_item(Dictation("u", None, "Notes", "", "pasted", "", "two words"), (), "No date")
    assert ui_history.detail_header(undated) == ("Notes", "2 words")


def test_a_cancelled_dictation_is_named_in_its_row_and_detail() -> None:
    reason = "Esc was pressed during the hold"
    cancelled = ui_history.make_item(dictation("d-9", "hello", outcome="cancelled", reason=reason), (), "Today")
    assert ui_history.badge(cancelled) == "Cancelled"
    assert ui_history.meta_line(cancelled) == "Cancelled: Esc was pressed during the hold."


def test_the_fix_hint_shows_with_no_words_selected_and_hides_with_some(tmp_path: Path) -> None:
    s = stand(tmp_path)
    s.page.open_newest()
    s.page.text.setSelectedRange_((0, 0))
    s.page.draw_buttons()
    assert not s.page.fix_hint.isHidden()
    assert str(s.page.fix_hint.stringValue()) == "Select the wrong words, then click Add to Dictionary."
    select_words(s.page, "former IM")
    s.page.draw_buttons()
    assert s.page.fix_hint.isHidden()
    empty = stand(tmp_path / "empty", [])
    empty.page.draw_buttons()
    assert empty.page.fix_hint.isHidden()  # With no dictation open, there is nothing to fix.


def test_a_day_row_draws_no_rule_and_a_dictations_row_is_the_tables_own(tmp_path: Path) -> None:
    s = stand(tmp_path)
    table = s.page.table
    assert isinstance(s.page.target.tableView_rowViewForRow_(table, 0), ui_history.SBDayRowView)
    assert s.page.target.tableView_rowViewForRow_(table, 1) is None
    assert str(s.page.cell(table, 0).textField().stringValue()) == "Today"
    assert s.page.cell(table, 0).textField().font().fontDescriptor().symbolicTraits() & AppKit.NSFontBoldTrait


def test_a_no_text_row_says_nothing_heard_in_the_tertiary_colour(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("e", "", outcome="empty", app={"name": "Notes", "bundle_id": ""})])
    cell = s.page.cell(s.page.table, 1)
    assert str(cell.textField().stringValue()) == ui_history.NOTHING_HEARD
    assert cell.textField().textColor() == AppKit.NSColor.tertiaryLabelColor()


def test_the_detail_header_gives_the_app_then_the_day_time_and_words(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("a", "one two three", NOW - timedelta(days=3))])
    s.page.open_newest()
    assert str(s.page.header.stringValue()) == "Slack"
    assert str(s.page.when.stringValue()).startswith("Tue 24 Nov, ")
    assert s.page.when.textColor() == AppKit.NSColor.secondaryLabelColor()


def test_utf16_offsets_round_trip_around_characters_outside_the_basic_plane() -> None:
    text = "a👋b café"
    assert [ui_history.to_utf16(text, i) for i in range(len(text) + 1)] == [0, 1, 3, 4, 5, 6, 7, 8, 9]
    for index in range(len(text) + 1):
        assert ui_history.from_utf16(text, ui_history.to_utf16(text, index)) == index
    assert ui_history.from_utf16(text, 2) == 2  # An offset inside the surrogate pair maps to the next character.


def test_a_selection_snaps_to_whole_words_and_maps_to_the_models_text() -> None:
    fixed = item("the engine dot pie file is former IM", (Correction("d-1", 11, 18, "dot pie", ".py"),))
    shown = fixed.fixed.text
    assert shown == "the engine .py file is former IM"
    start = shown.index("ormer")  # Start inside a word.
    found = fix_target(fixed, start, start + len("ormer I"))
    assert isinstance(found, Target)
    assert found.heard == "former IM"
    # Offsets into the model's text, after the shorter fix.
    assert fixed.dictation.text[found.start : found.end] == "former IM"
    assert (found.shown_start, found.shown_end) == (shown.index("former"), len(shown))


def test_a_caret_or_punctuation_opens_nothing_and_says_nothing() -> None:
    plain = item("Hello, world.")
    assert fix_target(plain, 3, 3) == Refused()
    assert fix_target(plain, 5, 6) == Refused()  # ", " holds no word.


def test_more_than_six_words_or_a_corrected_span_are_refused_with_a_reason() -> None:
    long = item("one two three four five six seven")
    assert fix_target(long, 0, len(long.fixed.text)) == Refused(TOO_MANY_WORDS)
    assert isinstance(fix_target(long, 0, long.fixed.text.index(" seven")), Target)
    fixed = item("the engine dot pie file", (Correction("d-1", 11, 18, "dot pie", ".py"),))
    assert fix_target(fixed, 4, 13) == Refused(CROSSES_TERM)


def draft_for(text: str, heard: str, wanted: str) -> FixDraft:
    found = fix_target(item(text), text.index(heard), text.index(heard) + len(heard))
    assert isinstance(found, Target)
    return FixDraft(found, wanted, opened_at=0.0)


def test_a_casing_only_fix_is_a_term_of_its_own_with_no_sounds_like() -> None:
    draft = draft_for("I use nemo daily", "nemo", "NeMo")
    assert draft.casing_only
    assert draft.guard_title(dictionary.EMPTY) == GUARD_HEARD  # "nemo" is not ordinary, but "ne mo" is held.
    assert draft.change(dictionary.EMPTY).terms == (Term("NeMo"),)


def test_a_casing_fix_of_an_ordinary_word_offers_everywhere_off_and_saves_a_held_term() -> None:
    draft = draft_for("open linear now", "linear", "Linear")
    assert draft.guard_title(dictionary.EMPTY) == GUARD_CASING
    assert not draft.replace_common
    held = draft.change(dictionary.EMPTY)
    assert held.terms == (Term("Linear", replace_common=False),)
    assert dictionary.apply(held, "open linear now").text == "open linear now"  # The guard leaves it unchanged.
    draft.replace_common = True
    assert draft.change(dictionary.EMPTY).terms == (Term("Linear", replace_common=True),)


def test_a_sounds_like_of_ordinary_words_offers_the_replace_box_and_ticks_allow() -> None:
    draft = draft_for("run the pie test now", "pie test", "pytest")
    assert not draft.casing_only
    assert draft.guard_title(dictionary.EMPTY) == GUARD_HEARD
    draft.replace_common = True
    assert draft.change(dictionary.EMPTY).terms == (Term("pytest", ("pie test",), replace_common=True),)


def test_a_joined_term_heard_as_short_ordinary_words_offers_the_box() -> None:
    draft = draft_for("see the read me file", "read me", "README")
    assert draft.casing_only
    assert dictionary.guarded(Term("README"))
    assert draft.guard_title(dictionary.EMPTY) == GUARD_HEARD
    draft.replace_common = True
    allowed = draft.change(dictionary.EMPTY)
    assert allowed.terms == (Term("README", replace_common=True),)
    assert dictionary.apply(allowed, "see the read me file").text == "see the README file"


def test_an_entry_the_guard_does_not_hold_has_no_box_and_an_allowed_one_needs_none() -> None:
    draft = draft_for("We ship the former IMX fix", "former IMX", "400 IM")
    assert draft.guard_title(dictionary.EMPTY) == ""
    pytest_fix = draft_for("run the pie test now", "pie test", "pytest")
    allowed = dictionary.check([Term("pytest", ("pie tests",), replace_common=True)])
    assert pytest_fix.guard_title(allowed) == ""
    assert pytest_fix.change(allowed).terms == (Term("pytest", ("pie tests", "pie test"), replace_common=True),)


def test_an_unusable_or_unchanged_entry_cannot_be_saved() -> None:
    draft = draft_for("the former IM fix", "former IM", "former  IM ")
    assert not draft.can_save()
    assert draft.problem() == ""
    draft.typed = "400\x01IM"
    assert not draft.can_save()
    assert "control characters" in draft.problem()
    draft.typed = "400 IM"
    assert draft.can_save()
    assert draft.correction() == Correction("d-1", 4, 13, "former IM", "400 IM")


def test_the_base_rate_counts_the_past_dictations_the_entry_would_change() -> None:
    texts = ["the former IM fix", "no match here", "former IM again, and former IM", "the read me file"]
    found = ui_history.matches(Term("400 IM", ("former IM",)), texts)
    assert found.count == 2
    assert [m.after for m in found.shown] == ["the 400 IM fix", "400 IM again, and 400 IM"]
    held = ui_history.matches(Term("README", ("read me",)), texts)
    assert held.count == 0  # The guard leaves ordinary words unchanged until the user allows them.
    assert ui_history.matches(Term("README", ("read me",), replace_common=True), texts).count == 1
    many = ui_history.matches(Term("x1", ("former IM",)), ["former IM " + "word " * 20] * 9)
    assert many.count == 9
    assert len(many.shown) == ui_history.MATCHES_SHOWN
    assert many.shown[0].before.endswith(ui_design.ELLIPSIS)
    assert ui_history.matches_line(1) == "Matches 1 past dictation"


def test_the_edit_size_is_the_characters_changed() -> None:
    assert ui_history.edit_size("former IM", "400 IM") == 6
    assert ui_history.edit_size("nemo", "NeMo") == 2
    assert ui_history.edit_size("", "abc") == 3


def test_a_save_writes_the_dictionary_then_the_correction(tmp_path: Path) -> None:
    terms = dictionary.DictionaryFile(tmp_path / "dictionary.toml")
    draft = draft_for("We ship the former IM fix", "former IM", "400 IM")
    text = "We ship the former IM fix"
    write_records(tmp_path, [record(draft.target.dictation_id, text)])
    assert ui_history.save_fix(terms, reader(tmp_path), text, draft) is True
    assert terms.reload().terms == (Term("400 IM", ("former IM",)),)
    assert reader(tmp_path).corrections().items == (draft.correction(),)
    assert ui_history.save_fix(terms, reader(tmp_path), text, draft) is False  # The fix is not new.


def test_a_fix_keeps_the_dictionarys_comments(tmp_path: Path) -> None:
    file = tmp_path / "dictionary.toml"
    file.write_text('# mine\nversion = 1\n\n# the language\n[[term]]\nwritten = "NeMo"\n')
    draft = draft_for("We ship the former IM fix", "former IM", "400 IM")
    text = "We ship the former IM fix"
    write_records(tmp_path, [record(draft.target.dictation_id, text)])
    assert ui_history.save_fix(dictionary.DictionaryFile(file), reader(tmp_path), text, draft) is True
    assert file.read_text().startswith('# mine\nversion = 1\n\n# the language\n[[term]]\nwritten = "NeMo"\n')
    assert dictionary.parse(file.read_text()).terms == (Term("NeMo"), Term("400 IM", ("former IM",)))


def test_a_save_into_a_dictionary_that_does_not_load_writes_nothing(tmp_path: Path) -> None:
    (tmp_path / "dictionary.toml").write_text("version = 1\n[[term]]\nwritten = 3\n")
    terms = dictionary.DictionaryFile(tmp_path / "dictionary.toml")
    draft = draft_for("the former IM fix", "former IM", "400 IM")
    write_records(tmp_path, [record(draft.target.dictation_id, "the former IM fix")])
    with pytest.raises(dictionary.DictionaryError):
        ui_history.save_fix(terms, reader(tmp_path), "the former IM fix", draft)
    assert reader(tmp_path).corrections().items == ()
    assert (tmp_path / "dictionary.toml").read_text() == "version = 1\n[[term]]\nwritten = 3\n"


def test_a_correction_that_no_longer_fits_changes_neither_file(tmp_path: Path) -> None:
    terms = dictionary.DictionaryFile(tmp_path / "dictionary.toml")
    draft = draft_for("the former IM fix", "former IM", "400 IM")
    write_records(tmp_path, [record(draft.target.dictation_id, "another text altogether")])
    with pytest.raises(store.CorrectionError):
        ui_history.save_fix(terms, reader(tmp_path), "another text altogether", draft)
    assert not (tmp_path / "dictionary.toml").exists()
    assert reader(tmp_path).corrections().items == ()


def test_the_table_enables_a_menu_item_it_does_not_handle(tmp_path: Path) -> None:
    # NSTableView has no validateMenuItem: of its own, so calling it raised while AppKit built a menu.
    item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Select All", "selectAll:", "a")
    assert stand(tmp_path).page.table.validateMenuItem_(item)


def test_the_fix_flow_takes_five_actions_and_saves_both_files_and_one_event(tmp_path: Path) -> None:
    s = stand(tmp_path)
    page = s.page
    page.shown(focus=True)  # Step 1: the user's own open selects the newest dictation.
    assert page.model.selected == "d-1"
    assert str(page.text.string()) == "We ship the former IM fix after lunch."
    select_words(page, "former I")  # Step 2: selecting part of a word is enough.
    assert page.can_fix
    bar = ui_window.main_menu(s.shell.target)
    fix_item = ui_window.menu_named(bar, "Edit").itemWithTitle_(ui_history.FIX_TITLE)
    assert s.shell.target.validateMenuItem_(fix_item)
    s.shell.target.addToDictionary_(fix_item)  # Step 3: Cmd-D.
    fix = page.fix
    assert fix is not None
    assert str(page.text.string())[slice(*_range(page.text.selectedRange()))] == "former IM"  # Snapped to words.
    s.clock[0] += 6.3
    fix.field.setStringValue_("400 IM")
    page.target.controlTextDidChange_(_note(fix.field))  # Step 4: type.
    assert support.wait_until(lambda: fix.counted, ui_history.MATCH_DEBOUNCE_S + 5.0)
    assert str(fix.matches_label.stringValue()) == "Matches 1 past dictation"
    assert fix.guard_box.isHidden()
    assert fix.save.keyEquivalent() == "\r"
    fix.save.performClick_(None)  # Step 5: Return.
    assert s.store.reload().terms == (Term("400 IM", ("former IM",)),)
    assert reader(tmp_path).corrections().items == (Correction("d-1", 12, 21, "former IM", "400 IM"),)
    assert s.log.lines == [
        ("info", "ui.history_fix", {"dictation_id": "d-1", "chars": 6, "new_term": True, "seconds": 6.3})
    ]
    assert str(page.text.string()) == "We ship the 400 IM fix after lunch."
    assert page.text.textStorage().attribute_atIndex_effectiveRange_(AppKit.NSUnderlineStyleAttributeName, 12, None)[0]
    assert page.fix is None
    assert page.status.isHidden()
    newest = s.recent.last()
    assert newest is not None
    assert newest.text == "We ship the 400 IM fix after lunch."


def _range(found: Any) -> tuple[int, int]:
    return int(found.location), int(found.location + found.length)


def _note(sender: Any) -> Any:
    return AppKit.NSNotification.notificationWithName_object_("NSControlTextDidChangeNotification", sender)


def test_the_guard_box_shows_for_a_held_entry_and_its_tick_allows_it(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("d-1", "see the read me file")])
    page = s.page
    page.shown(focus=True)
    select_words(page, "read me")
    page.add_to_dictionary()
    fix = page.fix
    assert fix is not None
    page.fix_typed("README")
    assert not fix.guard_box.isHidden()
    assert str(fix.guard_box.title()) == GUARD_HEARD
    assert fix.guard_box.state() == AppKit.NSControlStateValueOff
    fix.guard_box.performClick_(None)
    assert fix.draft.replace_common
    page.save_fix()
    assert s.store.reload().terms == (Term("README", replace_common=True),)


def test_more_than_six_words_say_so_and_open_no_popover(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("d-1", "one two three four five six seven")])
    page = s.page
    page.shown(focus=True)
    select_words(page, "one two three four five six seven")
    assert page.can_fix  # Cmd-D still responds, and shows the reason.
    page.add_to_dictionary()
    assert page.fix is None
    assert str(page.status.stringValue()) == TOO_MANY_WORDS
    page.text.setSelectedRange_((0, 0))
    assert not page.can_fix


def test_a_dictionary_that_does_not_load_keeps_the_popover_open_with_the_reason(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("d-1", f"the former IM fix {SENTINEL}")])
    (tmp_path / "dictionary.toml").write_text("version = 1\n[[term]]\nwritten = 3\n")
    page = s.page
    page.shown(focus=True)
    select_words(page, "former IM")
    page.add_to_dictionary()
    page.fix_typed("400 IM")
    page.save_fix()
    fix = page.fix
    assert fix is not None
    assert str(fix.message.stringValue()).startswith("The dictionary was not changed: ")
    assert fix.save.isEnabled()
    assert reader(tmp_path).corrections().items == ()
    assert s.log.lines == [("error", "ui.error", {"where": "history.fix_save", "error_type": "DictionaryError"})]
    no_sentinel_in_lines(s.log)


def test_copy_takes_the_selection_or_the_whole_fixed_text_and_a_failure_logs_only_the_type(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("d-1", f"hello there {SENTINEL}")])
    page = s.page
    page.shown(focus=True)
    page.table.copy_(None)
    select_words(page, "there")
    page.text.copy_(None)
    page.table.copy_(None)  # Copying from the list copies the whole dictation, whatever the text's selection.
    assert s.copied == [f"hello there {SENTINEL}", "there", f"hello there {SENTINEL}"]
    assert str(page.status.stringValue()) == ui_history.COPIED_LINE

    def refuse(text: str) -> None:
        raise ValueError(text)

    failing = stand(tmp_path / "other", [record("d-1", f"hello {SENTINEL}")], copy=refuse)
    failing.page.shown(focus=True)
    failing.page.copy_selected()
    assert failing.log.lines == [("error", "ui.error", {"where": "history.copy", "error_type": "ValueError"})]
    assert str(failing.page.status.stringValue()) == ui_history.NOT_COPIED
    no_sentinel_in_lines(failing.log)


def test_a_rows_copy_button_copies_its_dictation_and_shows_the_checkmark(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("a", "older words", NOW - timedelta(days=1)), record("b", "newest words")])
    page = s.page
    cell = page.cell(page.table, page.model.row_of("a"))
    assert cell.copy_button.isHidden()  # It shows on hover.
    cell.copy_button.performClick_(None)
    assert s.copied == ["older words"]
    assert str(page.status.stringValue()) == ui_history.COPIED_LINE
    assert str(cell.copy_button.symbol.image().accessibilityDescription()) == "Copied"
    support.spin(ui_history.COPIED_CHECK_S + 0.3)
    assert str(cell.copy_button.symbol.image().accessibilityDescription()) == ui_history.COPY_TITLE


def test_the_list_has_floating_day_rows_that_cannot_be_selected_and_badges_that_follow_the_selection(
    tmp_path: Path,
) -> None:
    s = stand(tmp_path, [record("a", "words", outcome="copied"), record("b", "more", NOW - timedelta(days=1))])
    page, table = s.page, s.page.table
    assert table.floatsGroupRows()
    assert table.style() == AppKit.NSTableViewStyleInset
    assert [page.is_header(r) for r in range(table.numberOfRows())] == [True, False, True, False]
    assert not page.target.tableView_shouldSelectRow_(table, 0)
    assert page.target.tableView_heightOfRow_(table, 1) == ROW_HISTORY_PT
    assert str(page.cell(table, 0).textField().stringValue()) == "Today"
    cell = page.cell(table, 1)
    assert str(cell.badge.stringValue()) == "Copied"
    # This is not a problem, so it is never SIGNAL.
    assert cell.badge.textColor() == AppKit.NSColor.secondaryLabelColor()
    assert not cell.badge_symbol.isHidden()
    cell.setBackgroundStyle_(AppKit.NSBackgroundStyleEmphasized)
    assert cell.badge.textColor() == AppKit.NSColor.alternateSelectedControlTextColor()
    assert not page.cell(table, 3).badge.stringValue()


@pytest.mark.parametrize(
    ("outcome", "word", "symbol", "signal"),
    [("copied", "Copied", True, False), ("empty", "No text", True, False), ("failed", "Failed", False, True)],
)
def test_only_a_failure_badge_is_in_signal_and_the_others_carry_a_symbol(
    tmp_path: Path, outcome: str, word: str, *, symbol: bool, signal: bool
) -> None:
    s = stand(tmp_path, [record("a", "words", outcome=outcome)])
    cell = s.page.cell(s.page.table, 1)
    assert str(cell.badge.stringValue()) == word
    assert cell.badge_symbol.isHidden() is not symbol
    assert not cell.badge_symbol.isAccessibilityElement()
    expected = ui_design.color(ui_design.SIGNAL) if signal else AppKit.NSColor.secondaryLabelColor()
    assert cell.badge.textColor() == expected


def test_the_detail_text_has_no_writing_tools_find_or_menu_beyond_copy_and_fix(tmp_path: Path) -> None:
    s = stand(tmp_path)
    text = s.page.text
    assert not text.isEditable()
    assert text.isSelectable()
    assert not text.usesFindBar()
    assert not text.usesFindPanel()
    if text.respondsToSelector_(b"writingToolsBehavior"):
        assert text.writingToolsBehavior() == ui_history.WRITING_TOOLS_NONE
    menu = text.menuForEvent_(None)
    assert [str(i.title()) for i in menu.itemArray()] == [ui_history.COPY_TITLE, ui_history.FIX_TITLE]


def test_a_correction_shows_underlined_with_the_heard_words_as_its_tooltip(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("d-1", "a 👋 the engine dot pie file")])
    text = "a 👋 the engine dot pie file"
    start = text.index("dot pie")
    reader(tmp_path).add_correction(Correction("d-1", start, start + 7, "dot pie", ".py"))
    s.page.hidden()
    s.page.shown(focus=True)
    storage = s.page.text.textStorage()
    at = ui_history.to_utf16("a 👋 the engine .py file", start)
    assert str(storage.string()) == "a 👋 the engine .py file"
    tip, span = storage.attribute_atIndex_effectiveRange_(AppKit.NSToolTipAttributeName, at, None)
    assert str(tip) == "Heard as: dot pie"
    assert (span.location, span.length) == (at, 3)
    # After the emoji and the correction, so UTF-16 offsets must be turned into str indexes.
    select_words(s.page, "file")
    s.page.add_to_dictionary()
    assert s.page.fix is not None
    assert s.page.fix.draft.target.heard == "file"


def test_hidden_drops_every_text_and_a_read_answered_after_it_is_ignored(tmp_path: Path) -> None:
    later = Later()
    s = stand(tmp_path, run=later)
    page = s.page
    assert page.model.state is State.LOADING
    page.hidden()
    later.run_all()  # The read started by `prepare` answers after the page was hidden.
    assert page.model.items == []
    page.shown(focus=False)
    later.run_all()
    assert page.table.numberOfRows() == 2
    page.hidden()
    assert (page.table.numberOfRows(), str(page.text.string()), str(page.header.stringValue())) == (0, "", "")


def test_the_spinner_shows_only_after_half_a_second_of_loading(tmp_path: Path) -> None:
    later = Later()
    s = stand(tmp_path, run=later)
    page = s.page
    assert page.spinner.isHidden()
    support.spin(ui_history.LOADING_SPINNER_DELAY_S + 0.2)
    assert not page.spinner.isHidden()
    later.run_all()
    assert page.state_views[State.LOADING].isHidden()


def test_the_empty_page_names_the_running_key_and_the_unreadable_page_names_the_line(tmp_path: Path) -> None:
    s = stand(tmp_path, [])
    assert s.page.model.state is State.EMPTY
    assert not s.page.state_views[State.EMPTY].isHidden()
    assert s.page.split.isHidden()
    labels = [str(v.accessibilityLabel() or "") for v in support_views(s.page.state_views[State.EMPTY])]
    assert "Right Option key" in labels
    other = tmp_path / "bad"
    other.mkdir()
    (other / store.DB_FILE).write_bytes(b"not a database" * 512)
    bad = stand(other, [])
    assert bad.page.model.state is State.UNREADABLE
    assert "SQLITE_NOTADB" in str(bad.page._unreadable_line.stringValue())


def support_views(view: Any) -> list[Any]:
    found = [view]
    for sub in view.subviews():
        found.extend(support_views(sub))
    return found


def test_a_dictation_the_loop_finishes_while_the_page_shows_is_added_not_read(tmp_path: Path) -> None:
    s = stand(tmp_path)
    s.page.dictated(dictation("d-2", "a new one"))
    assert s.page.table.numberOfRows() == 3
    assert s.shell.window.subtitle() == "2 dictations"


def test_search_from_the_toolbar_filters_and_names_the_count(tmp_path: Path) -> None:
    s = stand(tmp_path, [record("a", "alpha"), record("b", "beta")])
    s.shell.target.search_(_field("ALP"))
    assert s.shell.window.subtitle() == "1 of 2 dictations"
    s.shell.target.search_(_field("zzz"))
    assert not s.page.state_views[State.NO_MATCH].isHidden()


def _field(text: str) -> Any:
    found = AppKit.NSSearchField.alloc().init()
    found.setStringValue_(text)
    return found


def test_a_sentinel_in_every_file_never_reaches_a_logged_line(tmp_path: Path) -> None:
    text = f"{SENTINEL} former IM"
    s = stand(tmp_path, [record("d-1", text)], writer=lambda _w, done: done(OSError(SENTINEL)))
    reader(tmp_path).add_correction(Correction("d-1", 0, 4, "ZQXJ", SENTINEL))
    (tmp_path / "dictionary.toml").write_text(f'version = 1\n[[term]]\nwritten = "{SENTINEL}"\n')
    s.page.hidden()
    s.page.shown(focus=True)
    select_words(s.page, "former IM")
    s.page.add_to_dictionary()
    s.page.fix_typed(SENTINEL)
    s.page.save_fix()
    s.page.dictated(dictation("x", SENTINEL))
    assert ("error", "ui.error", {"where": "history.fix_save", "error_type": "OSError"}) in s.log.lines
    no_sentinel_in_lines(s.log)


@support.screen
def test_cmd_d_opens_the_popover_at_the_selection_with_the_field_focused(tmp_path: Path) -> None:
    runloop.use_accessory_policy()
    s = stand(tmp_path)
    shell, page = s.shell, s.page
    try:
        shell.show(HISTORY.name)
        end = time.monotonic() + SCREEN_S
        runloop.run_main_loop(lambda: time.monotonic() >= end)
        assert shell.window.firstResponder() == page.text
        select_words(page, "former IM")
        page.add_to_dictionary()
        end = time.monotonic() + SCREEN_S
        runloop.run_main_loop(lambda: time.monotonic() >= end)
        fix = page.fix
        assert fix is not None
        assert fix.popover.isShown()
        responder = fix.field.window().firstResponder()
        assert responder == fix.field or responder == fix.field.currentEditor()
        fix.popover.performClose_(None)
    finally:
        shell.close()
    assert not shell.is_open


def key_down(code: int) -> Any:  # Returns an NSEvent that is never posted.
    return AppKit.NSEvent.keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode_(  # noqa: E501
        AppKit.NSEventTypeKeyDown, (0, 0), 0, 0, 0, None, "\x7f", "\x7f", False, code
    )


@dataclass
class Asked:
    """Answer the delete alert without showing it."""

    choose: bool
    windows: list[Any] = field(default_factory=list)

    def __call__(self, window: Any, then: Callable[[], None]) -> None:
        self.windows.append(window)
        if self.choose:
            then()


THREE = [
    record("a", "oldest words", NOW - timedelta(minutes=2)),
    record("b", f"middle {SENTINEL}", NOW - timedelta(minutes=1)),
    record("c", "newest words"),
]


def test_the_delete_key_asks_then_deletes_the_dictation_everywhere_and_selects_the_next(tmp_path: Path) -> None:
    asked = Asked(choose=True)
    s = stand(tmp_path, THREE, ask=asked)
    page = s.page
    page.model.selected = "b"
    page.redraw()
    reader(tmp_path).add_correction(Correction("b", 0, 6, "middle", "center"))
    page.table.keyDown_(key_down(ui_history.DELETE_KEYS[0]))
    assert asked.windows == [page.table.window()]
    assert [r["id"] for r in support.records_in(tmp_path)] == ["a", "c"]
    assert reader(tmp_path).corrections().items == ()
    assert s.recent.find("b") is None
    assert [item.id for item in page.model.items] == ["c", "a"]
    assert page.model.selected == "a"  # The row below is selected.
    assert s.shell.window.subtitle() == "2 dictations"
    assert s.log.lines == [("info", "ui.history_delete", {"dictation_id": "b", "found": True})]
    no_sentinel_in_lines(s.log)


def test_cancel_deletes_nothing(tmp_path: Path) -> None:
    asked = Asked(choose=False)
    s = stand(tmp_path, THREE, ask=asked)
    s.page.table.keyDown_(key_down(ui_history.DELETE_KEYS[1]))
    assert len(asked.windows) == 1
    assert [r["id"] for r in support.records_in(tmp_path)] == ["a", "b", "c"]
    assert [item.id for item in s.page.model.items] == ["c", "b", "a"]
    assert s.recent.find("c") is not None
    assert s.log.lines == []


def test_the_row_menu_copies_or_deletes_the_clicked_row(tmp_path: Path) -> None:
    asked = Asked(choose=True)
    s = stand(tmp_path, THREE, ask=asked)
    page = s.page
    menu = page.table.menu()
    assert [str(i.title()) for i in menu.itemArray()] == [ui_history.COPY_TITLE, "Delete…"]
    page.target.copyRowClicked_(None)
    page.target.deleteClicked_(None)
    assert s.copied == ["newest words"]
    assert [item.id for item in page.model.items] == ["b", "a"]
    assert page.model.selected == "b"


def test_the_last_dictation_deleted_leaves_the_empty_page(tmp_path: Path) -> None:
    s = stand(tmp_path, ask=Asked(choose=True))
    s.page.ask_delete()
    assert s.page.model.state is State.EMPTY
    assert s.recent.last() is None


def test_a_delete_that_fails_says_so_keeps_the_row_and_logs_only_the_type(tmp_path: Path) -> None:
    s = stand(tmp_path, THREE, writer=lambda _w, done: done(OSError(SENTINEL)), ask=Asked(choose=True))
    s.page.ask_delete()
    assert str(s.page.status.stringValue()) == ui_history.NOT_DELETED
    assert len(s.page.model.items) == 3
    assert s.log.lines[-1] == ("error", "ui.error", {"where": "history.delete", "error_type": "OSError"})
    no_sentinel_in_lines(s.log)


def test_the_delete_alert_names_what_goes_and_cancel_is_the_default(tmp_path: Path) -> None:
    alert = ui_history.delete_alert()  # Built but never shown.
    assert (str(alert.messageText()), str(alert.informativeText())) == (
        "Delete this dictation?",
        "Its text and audio are removed from this Mac.",
    )
    delete, cancel = alert.buttons()
    assert (str(delete.title()), str(cancel.title())) == ("Delete", "Cancel")
    assert delete.hasDestructiveAction()
    assert (str(delete.keyEquivalent()), str(cancel.keyEquivalent())) == ("", "\r")


def test_a_delete_closes_the_fix_popover_on_that_dictation(tmp_path: Path) -> None:
    s = stand(tmp_path, ask=Asked(choose=True))
    s.page.shown(focus=True)
    select_words(s.page, "former IM")
    s.page.add_to_dictionary()
    assert s.page.fix is not None
    s.page.ask_delete()
    assert s.page.fix is None


def test_a_delete_the_history_refuses_still_takes_the_dictation_out_of_paste_last(tmp_path: Path) -> None:
    write_records(tmp_path, [record("d-1", SENTINEL)])
    recent = history.Recent()
    recent.seed(reader(tmp_path))

    class Refusing(Reader):
        @override
        def delete_dictation(self, dictation_id: str) -> bool:
            raise OSError(dictation_id)

    with pytest.raises(OSError):
        ui_history.delete_dictation(Refusing(tmp_path, support.TEST_KEY), None, recent, "d-1")
    assert recent.find("d-1") is None


def test_a_delete_lets_an_unsaved_dictation_go_so_a_later_retry_never_writes_it(tmp_path: Path) -> None:
    saver = support.history_in(tmp_path)
    (tmp_path / store.DB_FILE).chmod(0o400)
    assert saver.save(record("u", SENTINEL), None) is not None  # Held in memory.
    for path in tmp_path.glob(f"{store.DB_FILE}*"):  # The -wal and -shm took the read-only mode too.
        path.chmod(0o600)
    assert ui_history.delete_dictation(reader(tmp_path), saver, None, "u")
    assert saver.close() == 0
    assert support.records_in(tmp_path) == []
