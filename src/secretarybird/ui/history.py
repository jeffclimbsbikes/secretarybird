"""The History page, which lists dictations by day and offers search, copy, delete and Fix.

Fix teaches the dictionary a term that the model misheard.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, override

import AppKit

from secretarybird import dictionary, history, logs, store
from secretarybird.dictionary import FIX_MAX_WORDS, WORD, DictionaryError, Term
from secretarybird.logs import log
from secretarybird.macos import timers
from secretarybird.store import Correction
from secretarybird.ui import design
from secretarybird.ui.design import MARGIN, SPACE_L, SPACE_M, SPACE_S, SPACE_XS, Style
from secretarybird.ui.shell import Page

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from secretarybird.history import Dictation, Fixed
    from secretarybird.keys import KeyName
    from secretarybird.macos.runloop import Submit
    from secretarybird.ui.shell import PageFactory, Shell


LOADING_SPINNER_DELAY_S = 0.5  # This delay keeps a quick read from flashing the spinner.
COPIED_CHECK_S = 1.0
MATCH_DEBOUNCE_S = 0.25  # Recount matches this long after the last keystroke.
MATCHES_SHOWN = 5
MATCH_CONTEXT_CHARS = 24  # Characters shown on either side of the change.
READ_THREAD = "history read"
LIST_MIN_PT = 296.0  # With DETAIL_MIN_PT and the divider, this fits 560 pt of content.
DETAIL_MIN_PT = 260.0
GROUP_ROW_PT = 28.0
COPY_BUTTON_PT = 28.0
PREVIEW_LINES = 2
POPOVER_FIELD_PT = 220.0
WRITING_TOOLS_NONE = -1  # NSWritingToolsBehaviorNone
RETURN_KEYS = (36, 76)  # Return and the keypad's Enter.
DELETE_KEYS = (51, 117)  # Delete and Forward Delete.
ROW_TIME_FORMAT = "%H:%M"
DETAIL_DAY_FORMAT = "%a %-d %b"  # For example, "Tue 24 Nov".

EMPTY_SYMBOL = "waveform"
NOTHING_HEARD = "Nothing heard"
PASTED_INTO = "Pasted into {app}"
EMPTY_TITLE = "No dictations yet"
EMPTY_BEFORE_KEY = "Hold"
EMPTY_AFTER_KEY = "in any app to dictate."
NO_MATCH_TITLE = "No dictation matches"
NO_MATCH_LINE = "Try other words, or clear the search."
UNREADABLE_TITLE = "Dictations could not be read"
COPY_TITLE = "Copy"
COPY_SYMBOL = "doc.on.doc"
COPIED_SYMBOL = "checkmark"
FIX_TITLE = "Add to Dictionary…"
FIX_HINT = "Select the wrong words, then click Add to Dictionary."
FIX_SAVE = "Add to Dictionary"
CANCEL = "Cancel"
HEARD = "Heard as"
WRITTEN_AS = "Written as"
GUARD_HEARD = "Also replace these common words"
GUARD_CASING = "Also change this word everywhere"
SHOW_MATCHES = "(show)"
MATCHES_TIP = "Past dictations stay as they were."
COUNTING = "Counting past dictations…"
TOO_MANY_WORDS = "Select the few words that were misheard."
CROSSES_TERM = "Select within one term."
NOT_SAVED = "The term could not be added."
NOT_COPIED = "The text could not be copied."
COPIED_LINE = "Copied: ⌘V to paste"
NOT_READ = "The dictations could not be read."
DELETE_TITLE = "Delete"
DELETE_QUESTION = "Delete this dictation?"
DELETE_LINE = "Its text and audio are removed from this Mac."
NOT_DELETED = "The dictation could not be deleted."
DICTIONARY_REFUSED = "The dictionary was not changed: {why}"
BADGES = {"copied": "Copied", "empty": "No text", "failed": "Failed", "cancelled": "Cancelled"}
# These outcomes are not problems, so they get no SIGNAL colour.
BADGE_SYMBOLS = {"copied": "doc.on.doc", "empty": "waveform.slash", "cancelled": "xmark.circle"}
OUTCOME_WORDS = {"pasted": "Pasted", **BADGES}


class State(StrEnum):
    LOADING = "loading"
    LIST = "list"
    EMPTY = "empty"
    NO_MATCH = "no match"
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class Item:
    """One dictation as the page shows it, with the case-folded text that search reads."""

    dictation: Dictation
    fixed: Fixed
    day: str
    folded: str = field(repr=False)

    @property
    def id(self) -> str:
        return self.dictation.id

    @property
    def words(self) -> int:
        return len(self.fixed.text.split())


def make_item(dictation: Dictation, fixes: Iterable[Correction], day: str) -> Item:
    fixed = history.fixed(dictation, fixes)
    folded = f"{fixed.text}\n{dictation.text}\n{dictation.app}".casefold()
    return Item(dictation, fixed, day, folded)


@dataclass(frozen=True)
class Header:
    """A floating group row for one day."""

    label: str


@dataclass(frozen=True)
class Loaded:
    """Hold the items newest first, the corrections by dictation, and the lines that could not be used."""

    items: tuple[Item, ...] = ()
    fixes: dict[str, list[Correction]] = field(default_factory=dict)
    problems: tuple[str, ...] = ()


def load(reader: history.Reader, today: date) -> Loaded:
    """Read the history into items, newest first in day groups. Run this off the main thread."""
    read, fixes = reader.dictations(), reader.corrections()
    by_id = history.by_dictation(fixes.items)
    items = tuple(
        make_item(d, by_id.get(d.id, ()), label)
        for label, group in history.group_by_day(read.items, today)
        for d in group
    )
    return Loaded(items, by_id, (*read.problems, *fixes.problems))


class HistoryModel:
    """Model the page in plain Python, including its items, search, table rows, selection and state."""

    def __init__(self, today: Callable[[], date] = date.today) -> None:
        self.today = today
        self.state = State.LOADING
        self.items: list[Item] = []
        self.fixes: dict[str, list[Correction]] = {}
        self.problems: tuple[str, ...] = ()
        self.query = ""
        self.rows: list[Header | Item] = []
        self.selected: str | None = None

    def loaded(self, loaded: Loaded, pending: Iterable[Dictation] = ()) -> None:
        """Show a read, with the dictations that finished while it ran."""
        self.items, self.fixes, self.problems = list(loaded.items), dict(loaded.fixes), loaded.problems
        self.state = State.LIST
        seen = {item.id for item in self.items}
        for dictation in pending:
            if dictation.id not in seen:
                self._insert(dictation)
        self._refilter()

    def drop(self) -> None:
        """Forget every text so that the next show reads the history again."""
        self.items, self.fixes, self.problems, self.rows = [], {}, (), []
        self.selected, self.query, self.state = None, "", State.LOADING

    def dictated(self, dictation: Dictation) -> None:
        self._insert(dictation)
        self._refilter()

    def _insert(self, dictation: Dictation) -> None:
        day = history.day_label(history.local_day(dictation.time), self.today())
        self.items.insert(0, make_item(dictation, (), day))

    def deleted(self, ident: str) -> None:
        """Drop a deleted dictation and move the selection to the row below, or to the row above if there is none."""
        shown = [row.id for row in self.rows if isinstance(row, Item)]
        if self.selected == ident and ident in shown:
            n = shown.index(ident)
            self.selected = shown[n + 1] if n + 1 < len(shown) else shown[n - 1] if n else None
        self.items = [item for item in self.items if item.id != ident]
        self.fixes.pop(ident, None)
        self._refilter()

    def corrected(self, fix: Correction) -> Item | None:
        """Apply a saved fix and return the changed item, or None if the item is not shown."""
        self.fixes.setdefault(fix.id, []).append(fix)
        for n, item in enumerate(self.items):
            if item.id == fix.id:
                self.items[n] = make_item(item.dictation, self.fixes[fix.id], item.day)
                self._refilter()
                return self.items[n]
        return None

    def search(self, query: str) -> None:
        self.query = query
        self._refilter()

    def _refilter(self) -> None:
        needle = self.query.strip().casefold()
        visible = [item for item in self.items if needle in item.folded] if needle else list(self.items)
        rows: list[Header | Item] = []
        for item in visible:
            if not rows or (isinstance(rows[-1], Item) and rows[-1].day != item.day):
                rows.append(Header(item.day))
            rows.append(item)
        self.rows = rows
        if self.state is not State.LOADING:
            if not self.items:
                self.state = State.UNREADABLE if self.problems else State.EMPTY
            else:
                self.state = State.LIST if visible else State.NO_MATCH
        if self.selected not in {item.id for item in visible}:
            self.selected = visible[0].id if visible else None

    def item(self, ident: str | None) -> Item | None:
        return next((i for i in self.items if i.id == ident), None) if ident is not None else None

    def selected_item(self) -> Item | None:
        return self.item(self.selected)

    def row_of(self, ident: str | None) -> int:
        return next((n for n, row in enumerate(self.rows) if isinstance(row, Item) and row.id == ident), -1)

    def select_row(self, row: int) -> None:
        if 0 <= row < len(self.rows) and isinstance(found := self.rows[row], Item):
            self.selected = found.id

    def subtitle(self) -> str:
        if self.state is State.LOADING:
            return ""
        total = len(self.items)
        noun = "dictation" if total == 1 else "dictations"
        if self.query.strip():
            return f"{sum(isinstance(r, Item) for r in self.rows)} of {total} {noun}"
        return f"{total} {noun}"

    def problem_line(self) -> str:
        """Return the first unusable line and how many more there are.

        The problems give line numbers and never what a line holds.
        """
        if not self.problems:
            return ""
        more = len(self.problems) - 1
        return self.problems[0] + (f" (and {more} more)" if more else "")


def row_time(moment: datetime | None) -> str:
    """Return the local time, such as "10:42", or "" when there is no time."""
    if moment is None:
        return ""
    return (moment.astimezone() if moment.tzinfo is not None else moment).strftime(ROW_TIME_FORMAT)


def badge(item: Item) -> str:
    """Return the outcome badge, or "" for a pasted dictation."""
    outcome = item.dictation.outcome
    return BADGES.get(outcome, outcome.capitalize() if outcome and outcome != "pasted" else "")


def detail_header(item: Item) -> tuple[str, str]:
    """Return the app, then the day, time and word count, such as ("Xcode", "Tue 24 Nov, 10:29 · 10 words")."""
    moment = item.dictation.time
    when = ""
    if moment is not None:
        local = moment.astimezone() if moment.tzinfo is not None else moment
        when = f"{local.strftime(DETAIL_DAY_FORMAT)}, {row_time(moment)}"
    return item.dictation.app, " · ".join(part for part in (when, design.word_count(item.words)) if part)


def meta_line(item: Item) -> str:
    """Return the outcome and its reason, such as "Copied: the app changed."."""
    d = item.dictation
    if d.outcome == "pasted" and not d.reason and d.app:
        return PASTED_INTO.format(app=d.app)
    outcome = OUTCOME_WORDS.get(d.outcome, d.outcome.capitalize())
    return f"{outcome}: {d.reason}." if d.reason else f"{outcome}." if outcome else ""


def to_utf16(text: str, index: int) -> int:
    return len(text[:index].encode("utf-16-le")) // 2


def from_utf16(text: str, offset: int) -> int:
    """Convert a UTF-16 offset to a str index. An offset inside a surrogate pair rounds up."""
    units = 0
    for index, char in enumerate(text):
        if units >= offset:
            return index
        units += 2 if ord(char) > 0xFFFF else 1
    return len(text)


@dataclass(frozen=True)
class Target:
    """The words to fix, as offsets into the shown (fixed) text and into the model's text."""

    dictation_id: str
    shown_start: int
    shown_end: int
    start: int
    end: int
    heard: str = field(repr=False)


@dataclass(frozen=True)
class Refused:
    """Explain why Cmd-D does not open the popover. `why` is "" when nothing is selected."""

    why: str = ""


def fix_target(item: Item, start: int, end: int) -> Target | Refused:
    """Snap the selection out to whole words and return it as a fix of the model's text, or say why it cannot be."""
    shown = item.fixed.text
    touched = [(m.start(), m.end()) for m in WORD.finditer(shown) if m.start() < end and start < m.end()]
    if not touched or end <= start:
        return Refused()
    snap_start, snap_end = touched[0][0], touched[-1][1]
    if len(dictionary.words(shown[snap_start:snap_end])) > FIX_MAX_WORDS:
        return Refused(TOO_MANY_WORDS)
    if any(span.start < snap_end and snap_start < span.end for span in item.fixed.spans):
        return Refused(CROSSES_TERM)

    def to_model(offset: int) -> int:
        return offset - sum((s.end - s.start) - len(s.heard) for s in item.fixed.spans if s.end <= offset)

    model_start, model_end = to_model(snap_start), to_model(snap_end)
    heard = item.dictation.text[model_start:model_end]
    if heard != shown[snap_start:snap_end]:
        raise ValueError("the shown text and the model's text disagree outside the corrections")
    return Target(item.id, snap_start, snap_end, model_start, model_end, heard)


def tidy(text: str) -> str:
    """Collapse whitespace the same way the dictionary does when it keeps a written form."""
    return " ".join(text.split())


def edit_size(heard: str, wanted: str) -> int:
    """Return the Levenshtein distance between `heard` and `wanted`."""
    previous: list[int] = list(range(len(wanted) + 1))
    for i, a in enumerate(heard, start=1):
        current: list[int] = [i]
        for j, b in enumerate(wanted, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + int(a != b)))
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class Match:
    """An excerpt of a past dictation that the entry would change, taken around the first change."""

    before: str = field(repr=False)
    after: str = field(repr=False)


@dataclass(frozen=True)
class Matches:
    count: int
    shown: tuple[Match, ...] = ()


def _excerpt(text: str, start: int, end: int) -> str:
    low, high = max(0, start - MATCH_CONTEXT_CHARS), min(len(text), end + MATCH_CONTEXT_CHARS)
    return (design.ELLIPSIS if low else "") + text[low:high] + (design.ELLIPSIS if high < len(text) else "")


def matches(term: Term, texts: Iterable[str]) -> Matches:
    """Count how many of the model's `texts` the entry alone would change, and keep the first few."""
    alone = dictionary.check([term])
    count, shown = 0, []
    for text in texts:
        applied = dictionary.apply(alone, text)
        if not applied.changes:
            continue
        count += 1
        if len(shown) < MATCHES_SHOWN:
            first = applied.changes[0]
            after_end = first.start + len(first.written)
            shown.append(Match(_excerpt(text, first.start, first.end), _excerpt(applied.text, first.start, after_end)))
    return Matches(count, tuple(shown))


def matches_line(count: int) -> str:
    return f"Matches {count} past dictation" + ("" if count == 1 else "s")


@dataclass
class FixDraft:
    """One open Fix popover."""

    target: Target
    typed: str
    opened_at: float
    replace_common: bool = False

    @property
    def written(self) -> str:
        return tidy(self.typed)

    @property
    def casing_only(self) -> bool:
        """Return whether the written words differ from the heard ones only in case and spaces."""
        return "".join(dictionary.words(self.target.heard)) == "".join(dictionary.words(self.written))

    def entry(self, current: dictionary.Dictionary) -> Term:
        """Return the term as it would be after the save."""
        existing = current.find(self.written)
        forms = existing.heard if existing is not None else ()
        if not self.casing_only and self.target.heard not in forms:
            forms = (*forms, tidy(self.target.heard))
        replace_common = self.replace_common or (existing is not None and existing.replace_common)
        return Term(self.written, forms, replace_common=replace_common)

    def guard_title(self, current: dictionary.Dictionary) -> str:
        """Return the guard box's title when the guard would hold back the entry, or "" when there is no box."""
        if not self.written or self.problem():
            return ""
        existing = current.find(self.written)
        if existing is not None and existing.replace_common:
            return ""
        if not dictionary.guarded(self.entry(current)):
            return ""
        heard = dictionary.words(self.target.heard)
        one_ordinary_word = self.casing_only and len(heard) == 1 and dictionary.ordinary(heard)
        return GUARD_CASING if one_ordinary_word else GUARD_HEARD

    def problem(self) -> str:
        """Return why the entry cannot be saved without naming any text, or "" when it can be."""
        if not self.written or self.written == tidy(self.target.heard):
            return ""
        try:
            dictionary.check([Term(self.written)])
        except DictionaryError as error:
            return str(error).removeprefix("term 1: ").capitalize()
        return ""

    def can_save(self) -> bool:
        return bool(self.written) and self.written != tidy(self.target.heard) and not self.problem()

    def base_term(self, current: dictionary.Dictionary) -> Term:
        """Return the entry alone, for `matches`."""
        return self.entry(current)

    def change(self, current: dictionary.Dictionary) -> dictionary.Dictionary:
        """Return the dictionary as it would be after the save."""
        if self.casing_only:
            return dictionary.add_term(current, self.written, replace_common=self.replace_common)
        changed = dictionary.add_heard(current, self.written, self.target.heard)
        return (
            dictionary.set_replace_common(changed, self.written, replace_common=True)
            if self.replace_common
            else changed
        )

    def correction(self) -> Correction:
        target = self.target
        return Correction(target.dictation_id, target.start, target.end, target.heard, self.written)


def save_fix(terms: dictionary.DictionaryFile, reader: history.Reader, text: str, draft: FixDraft) -> bool:
    """Save the dictionary, then the correction, on the file writer. Return True when the term was new."""
    fix = draft.correction()
    store.check(text, fix)  # Check before any write so that a bad fix changes neither file.
    made: list[bool] = []

    def change(current: dictionary.Dictionary) -> dictionary.Dictionary:
        made.append(current.find(draft.written) is None)
        return draft.change(current)

    terms.save(change)
    reader.add_correction(fix)
    return made[-1]


def delete_dictation(
    reader: history.Reader, saver: store.Saver | None, recent: history.Recent | None, dictation_id: str
) -> bool:
    """Delete a dictation from memory and from the history, so that neither a retry nor Paste last brings it back.

    Return whether the dictation was there.
    """
    # Forget it in `recent` first, so that a failed delete cannot leave it in Paste last.
    if recent is not None:
        recent.forget(dictation_id)
    held = saver.forget(dictation_id) if saver is not None else False
    return reader.delete_dictation(dictation_id) or held


def delete_alert() -> Any:
    alert = AppKit.NSAlert.alloc().init()
    alert.setMessageText_(DELETE_QUESTION)
    alert.setInformativeText_(DELETE_LINE)
    delete = alert.addButtonWithTitle_(DELETE_TITLE)
    cancel = alert.addButtonWithTitle_(CANCEL)
    delete.setHasDestructiveAction_(True)
    delete.setKeyEquivalent_("")
    cancel.setKeyEquivalent_("\r")  # Return chooses Cancel.
    return alert


def ask_in_sheet(window: Any, then: Callable[[], None]) -> None:
    """Show the delete alert as a sheet on `window`, and call `then` once Delete is chosen."""

    def answered(response: int) -> None:
        if int(response) == AppKit.NSAlertFirstButtonReturn:
            then()

    delete_alert().beginSheetModalForWindow_completionHandler_(window, answered)


@dataclass(frozen=True)
class Parts:
    """Hold what the page needs from the app or the demo."""

    reader: history.Reader
    store: dictionary.DictionaryFile  # Use only on the file writer's thread.
    writer: Submit  # The single file writer.
    run: Submit  # Runs each read on its own short-lived worker.
    copy: Callable[[str], object]  # Copies text to the clipboard.
    key: KeyName
    recent: history.Recent | None = None  # Told of each fix and delete, so that Paste last pastes the right text.
    saver: store.Saver | None = None  # Holds unsaved dictations, which a delete releases.
    ask: Callable[[Any, Callable[[], None]], None] = ask_in_sheet
    clock: Callable[[], float] = time.monotonic
    today: Callable[[], date] = date.today


def factory(parts: Parts) -> PageFactory:
    return lambda shell: HistoryPage(parts, shell)


class SBHistoryTarget(AppKit.NSObject):
    """Act as data source, delegate and target for the table, text view, buttons and popover."""

    page: HistoryPage

    def numberOfRowsInTableView_(self, _table: object) -> int:
        return len(self.page.model.rows)

    def tableView_isGroupRow_(self, _table: object, row: int) -> bool:
        return self.page.is_header(row)

    def tableView_shouldSelectRow_(self, _table: object, row: int) -> bool:
        return not self.page.is_header(row)

    def tableView_rowViewForRow_(self, _table: object, row: int) -> Any:
        return SBDayRowView.alloc().init() if self.page.is_header(row) else None

    def tableView_heightOfRow_(self, _table: object, row: int) -> float:
        return GROUP_ROW_PT if self.page.is_header(row) else design.ROW_HISTORY_PT

    def tableView_viewForTableColumn_row_(self, table: Any, _column: object, row: int) -> Any:
        return self.page.cell(table, row)

    def tableViewSelectionDidChange_(self, note: Any) -> None:
        row = int(note.object().selectedRow())
        self.page.guard("history.select", lambda: self.page.table_selected(row))

    def textViewDidChangeSelection_(self, _note: object) -> None:
        self.page.guard("history.text_selection", self.page.draw_buttons)

    def copyClicked_(self, _sender: object) -> None:
        self.page.guard("history.copy", self.page.copy_selected)

    def rowCopyClicked_(self, sender: Any) -> None:
        self.page.guard("history.row_copy", lambda: self.page.copy_row(sender))

    def copyRowClicked_(self, _sender: object) -> None:
        self.page.guard("history.copy", lambda: self.page.menu_chose(self.page.copy_selected, words=False))

    def deleteClicked_(self, _sender: object) -> None:
        self.page.guard("history.delete_ask", lambda: self.page.menu_chose(self.page.ask_delete))

    def fixClicked_(self, _sender: object) -> None:
        self.page.guard("history.fix_open", self.page.add_to_dictionary)

    def saveFix_(self, _sender: object) -> None:
        self.page.guard("history.fix_save", self.page.save_fix)

    def cancelFix_(self, _sender: object) -> None:
        self.page.guard("history.fix_cancel", self.page.close_fix)

    def guardToggled_(self, sender: Any) -> None:
        on = bool(sender.state() == AppKit.NSControlStateValueOn)
        self.page.guard("history.fix_guard", lambda: self.page.fix_replace_common(on=on))

    def showMatches_(self, _sender: object) -> None:
        self.page.guard("history.fix_matches", self.page.show_matches)

    def controlTextDidChange_(self, note: Any) -> None:
        text = str(note.object().stringValue())
        self.page.guard("history.fix_type", lambda: self.page.fix_typed(text))

    def popoverDidClose_(self, _note: object) -> None:
        self.page.guard("history.fix_closed", self.page.fix_closed)


class SBHistoryTable(AppKit.NSTableView):
    """Show the list of dictations.

    Return focuses the detail text, Delete asks to delete, and Cmd-C copies the selected dictation.
    """

    page: HistoryPage

    def keyDown_(self, event: Any) -> None:
        code = int(event.keyCode())
        if code in RETURN_KEYS and self.page.model.selected_item() is not None:
            self.page.guard("history.return", self.page.focus_detail)
            return
        if code in DELETE_KEYS and self.page.model.selected_item() is not None:
            self.page.guard("history.delete_ask", self.page.ask_delete)
            return
        AppKit.NSTableView.keyDown_(self, event)  # Call the superclass method, as PyObjC requires.

    def copy_(self, _sender: object) -> None:
        self.page.guard("history.copy", lambda: self.page.copy_selected(words=False))

    def validateMenuItem_(self, item: Any) -> bool:
        if str(item.action()) == "copy:":
            return self.page.model.selected_item() is not None
        return True  # NSTableView has no validateMenuItem: of its own to call.


class SBDetailText(AppKit.NSTextView):
    """Show the dictation's text, which is selectable but not editable, with only Copy and Add to Dictionary."""

    page: HistoryPage

    def copy_(self, _sender: object) -> None:
        self.page.guard("history.copy", self.page.copy_selected)

    def validateMenuItem_(self, item: Any) -> bool:
        action = str(item.action())
        if action == "copy:":
            return self.page.model.selected_item() is not None
        if action == "addToDictionary:":
            return self.page.can_fix
        return bool(AppKit.NSTextView.validateMenuItem_(self, item))

    def menuForEvent_(self, _event: object) -> Any:
        return self.page.context_menu()


class SBDayRowView(AppKit.NSTableRowView):
    """Draw a floating day row with no rule. It is opaque so that rows scroll under it."""

    def drawBackgroundInRect_(self, rect: Any) -> None:
        AppKit.NSColor.windowBackgroundColor().setFill()
        AppKit.NSRectFill(rect)

    def drawSeparatorInRect_(self, _rect: Any) -> None:
        return


class SBHistoryCell(AppKit.NSTableCellView):
    """Show a row with the time, app, badge, two lines of text, and a copy button on hover."""

    badge: Any
    badge_symbol: Any
    copy_button: Any
    signal = False  # For Failed, tint the badge with SIGNAL.

    def setBackgroundStyle_(self, style: int) -> None:
        AppKit.NSTableCellView.setBackgroundStyle_(self, style)
        if getattr(self, "badge", None) is not None:
            self.tint_badge(emphasized=style == AppKit.NSBackgroundStyleEmphasized)

    def tint_badge(self, *, emphasized: bool) -> None:
        if emphasized:
            tint = AppKit.NSColor.alternateSelectedControlTextColor()
        else:
            tint = design.color(design.SIGNAL) if self.signal else AppKit.NSColor.secondaryLabelColor()
        self.badge.setTextColor_(tint)
        self.badge_symbol.setContentTintColor_(tint)

    def updateTrackingAreas(self) -> None:
        for area in list(self.trackingAreas()):
            self.removeTrackingArea_(area)
        options = (
            AppKit.NSTrackingMouseEnteredAndExited | AppKit.NSTrackingActiveInKeyWindow | AppKit.NSTrackingInVisibleRect
        )
        self.addTrackingArea_(
            AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(self.bounds(), options, self, None)
        )
        AppKit.NSTableCellView.updateTrackingAreas(self)

    def mouseEntered_(self, _event: object) -> None:
        if getattr(self, "copy_button", None) is not None:
            self.copy_button.setHidden_(False)

    def mouseExited_(self, _event: object) -> None:
        if getattr(self, "copy_button", None) is not None:
            self.copy_button.setHidden_(True)


class SBCopyButton(AppKit.NSButton):
    """A row's copy button. It uses an image view for the symbol, because only an NSImageView animates one."""

    symbol: Any


@dataclass
class _Fix:
    """Hold the open Fix popover and its controls."""

    draft: FixDraft
    popover: Any
    view: Any
    field: Any
    guard_box: Any
    matches_label: Any
    show_button: Any
    message: Any
    examples: Any
    save: Any
    current: dictionary.Dictionary
    counted: Matches | None = None
    generation: int = 0
    timer: timers.Timer | None = None


class HistoryPage(Page):
    """Show the list and the detail. The views are built on the first call to `view()`."""

    searchable = True
    can_add = False

    def __init__(self, parts: Parts, shell: Shell) -> None:
        self.parts, self.shell = parts, shell
        self.model = HistoryModel(parts.today)
        self.target: Any = SBHistoryTarget.alloc().init()
        self.target.page = self
        self.display = design.read_display()
        self.fix: _Fix | None = None
        self.message = ""
        self._generation = 0  # The page uses this to ignore a stale read.
        self._reading = False
        self._pending: list[Dictation] = []
        self._focus_pending = False
        self._spinner_timer: timers.Timer | None = None
        self._check_timers: list[timers.Timer] = []
        self._view: Any = None
        self.table: Any = None
        self.text: Any = None
        self.split: Any = None
        self.problem: Any = None
        self.header: Any = None
        self.when: Any = None
        self.meta: Any = None
        self.status: Any = None
        self.copy_button: Any = None
        self.fix_button: Any = None
        self.fix_hint: Any = None
        self.state_views: dict[State, Any] = {}
        self.spinner: Any = None
        self._unreadable_line: Any = None
        self._drawing = False

    def guard(self, where: str, work: Callable[[], object]) -> bool:
        return logs.guarded(where, work)

    def later(self, where: str, work: Callable[[], object]) -> Callable[[], None]:
        def run() -> None:
            self.guard(where, work)

        return run

    def answer(self, where: str, done: Callable[[object], object]) -> Callable[[object], None]:
        def run(result: object) -> None:
            self.guard(where, lambda: done(result))

        return run

    @override
    def view(self) -> Any:
        if self._view is None:
            self._view = self._build()
        return self._view

    @override
    def subtitle(self) -> str:
        return self.model.subtitle()

    @override
    def shown(self, *, focus: bool) -> None:
        self.display = design.read_display()
        if self.model.state is State.LOADING:
            self._focus_pending = self._focus_pending or focus
            self._read()
            return
        if focus:
            self.open_newest()

    @override
    def hidden(self) -> None:
        """Drop every text. A read that is still running is ignored."""
        self.close_fix()
        self._generation += 1
        self._reading, self._pending, self._focus_pending, self.message = False, [], False, ""
        for timer in (self._spinner_timer, *self._check_timers):
            if timer is not None:
                timer.cancel()
        self._spinner_timer, self._check_timers = None, []
        self.model.drop()
        self.redraw()

    @override
    def search(self, text: str) -> None:
        self.model.search(text)
        self.redraw()

    @override
    def add_to_dictionary(self) -> None:
        """Handle Cmd-D by opening the Fix popover for the selected words, or by saying why it cannot open."""
        item = self.model.selected_item()
        if item is None or self.text is None:
            return
        start, end = self._selection(item)
        found = fix_target(item, start, end)
        if isinstance(found, Refused):
            if found.why:
                self.say(found.why)
            return
        self.text.setSelectedRange_(
            (
                to_utf16(item.fixed.text, found.shown_start),
                to_utf16(item.fixed.text, found.shown_end) - to_utf16(item.fixed.text, found.shown_start),
            )
        )
        self.open_fix(item, found)

    @property
    @override
    def can_fix(self) -> bool:
        """Return whether at least one word of the shown dictation is selected."""
        item = self.model.selected_item()
        if item is None or self.text is None:
            return False
        start, end = self._selection(item)
        return not (isinstance(found := fix_target(item, start, end), Refused) and not found.why)

    def dictated(self, dictation: Dictation) -> None:
        """Add a dictation that the loop finished, or hold it while a read is running."""
        if self._reading:
            self._pending.append(dictation)
        elif self.model.state is not State.LOADING:
            self.model.dictated(dictation)
            self.redraw()

    def _read(self) -> None:
        if self._reading:
            return
        self._reading = True
        self._generation += 1
        generation = self._generation
        self._spinner_timer = timers.after(LOADING_SPINNER_DELAY_S, self.later("history.spinner", self._spin))
        self.redraw()
        reader, today = self.parts.reader, self.parts.today()
        self.parts.run(
            lambda: load(reader, today),
            self.answer("history.read", lambda result: self._read_done(generation, result)),
        )
        store = self.parts.store

        def warm() -> object:
            dictionary.ordinary_words()  # Load these off the main thread.
            return store.reload()

        self.parts.writer(
            warm, self.answer("history.dictionary_read", lambda result: self._store_done(generation, result))
        )

    def _read_done(self, generation: int, result: object) -> None:
        if generation != self._generation:
            return
        self._reading = False
        if self._spinner_timer is not None:
            self._spinner_timer.cancel()
            self._spinner_timer = None
        if isinstance(result, BaseException):
            logs.report_error("history.read", result)
            self.model.loaded(Loaded(problems=(NOT_READ,)))
        elif isinstance(result, Loaded):
            self.model.loaded(result, self._pending)
        self._pending = []
        self.redraw()
        if self._focus_pending:
            self._focus_pending = False
            self.open_newest()

    def _store_done(self, generation: int, result: object) -> None:
        if generation == self._generation and isinstance(result, BaseException):
            logs.report_error("history.dictionary_read", result)

    def _spin(self) -> None:
        self._spinner_timer = None
        if self.spinner is not None and self.model.state is State.LOADING:
            self.spinner.setHidden_(False)
            self.spinner.startAnimation_(None)

    def open_newest(self) -> None:
        """Select the newest dictation and focus its text, ready for a selection and Cmd-D."""
        if self.model.state is not State.LIST:
            return
        first = next((row for row in self.model.rows if isinstance(row, Item)), None)
        if first is not None:
            self.model.selected = first.id
            self.redraw()
        self.focus_detail()

    def focus_detail(self) -> None:
        if self.text is not None and self.text.window() is not None:
            self.text.window().makeFirstResponder_(self.text)

    def table_selected(self, row: int) -> None:
        if self._drawing:
            return
        before = self.model.selected
        self.model.select_row(row)
        if self.model.selected != before:
            self.close_fix()
            self.message = ""
            self._draw_detail()

    def menu_chose(self, then: Callable[..., object], **given: object) -> None:
        """Run a row menu item on the clicked row, selecting that row first."""
        clicked = int(self.table.clickedRow())
        if clicked >= 0 and not self.is_header(clicked) and clicked != self.model.row_of(self.model.selected):
            self.table_selected(clicked)
            self.redraw()
        then(**given)

    def is_header(self, row: int) -> bool:
        return 0 <= row < len(self.model.rows) and isinstance(self.model.rows[row], Header)

    def _selection(self, item: Item) -> tuple[int, int]:
        location, length = self.text.selectedRange()
        shown = item.fixed.text
        return from_utf16(shown, int(location)), from_utf16(shown, int(location + length))

    def copy_selected(self, *, words: bool = True) -> None:
        """Copy the selected words, or the whole fixed text.

        From the list, where `words` is False, always copy the whole text.
        """
        item = self.model.selected_item()
        if item is None:
            return
        text = item.fixed.text
        if words and self.text is not None:
            start, end = self._selection(item)
            if end > start:
                text = text[start:end]
        self._copy(text)

    def copy_row(self, sender: Any) -> None:
        item = self.model.item(str(sender.identifier()))
        if item is None:
            return
        if self._copy(item.fixed.text):
            self._checkmark(sender)

    def _copy(self, text: str) -> bool:
        try:
            self.parts.copy(text)
        except Exception as error:
            logs.report_error("history.copy", error)
            self.say(NOT_COPIED)
            return False
        self.say(COPIED_LINE)
        return True

    def _checkmark(self, button: Any) -> None:
        self._swap_symbol(button.symbol, COPIED_SYMBOL, BADGES["copied"])
        back = self.later("history.checkmark", lambda: self._swap_symbol(button.symbol, COPY_SYMBOL, COPY_TITLE))
        self._check_timers.append(timers.after(COPIED_CHECK_S, back))

    def _swap_symbol(self, view: Any, name: str, description: str) -> None:
        design.set_symbol(view, design.symbol(name, description), animate=not self.display.reduce_motion)

    def say(self, line: str) -> None:
        """Show a line under the detail's buttons. The line is cleared when the selection changes."""
        self.message = line
        if self.status is not None:
            self.status.setStringValue_(line)
            self.status.setHidden_(not line)

    def open_fix(self, item: Item, found: Target) -> None:
        self.close_fix()
        draft = FixDraft(found, found.heard, self.parts.clock())
        current = self.parts.store.dictionary
        fix = self._fix_view(draft, current)
        self.fix = fix
        self._draw_fix()
        self._count_soon()
        if self.text.window() is not None and self.text.window().isVisible():
            fix.popover.showRelativeToRect_ofView_preferredEdge_(
                self._rect_of(item, found), self.text, AppKit.NSRectEdgeMaxY
            )
            fix.field.window().makeFirstResponder_(fix.field)
            fix.field.selectText_(None)

    def _rect_of(self, item: Item, found: Target) -> Any:
        """Return the rectangle of `found` in the text view's coordinates."""
        start = to_utf16(item.fixed.text, found.shown_start)
        length = to_utf16(item.fixed.text, found.shown_end) - start
        manager, container = self.text.layoutManager(), self.text.textContainer()
        glyphs, _actual = manager.glyphRangeForCharacterRange_actualCharacterRange_((start, length), None)
        rect = manager.boundingRectForGlyphRange_inTextContainer_(glyphs, container)
        origin = self.text.textContainerOrigin()
        return ((rect.origin.x + origin.x, rect.origin.y + origin.y), (rect.size.width, rect.size.height))

    def fix_typed(self, text: str) -> None:
        if self.fix is None:
            return
        self.fix.draft.typed = text
        self._draw_fix()
        self._count_soon()

    def fix_replace_common(self, *, on: bool) -> None:
        if self.fix is None:
            return
        self.fix.draft.replace_common = on
        self._draw_fix()
        self._count_soon()

    def _count_soon(self) -> None:
        fix = self.fix
        if fix is None:
            return
        if fix.timer is not None:
            fix.timer.cancel()
        fix.generation += 1
        fix.counted = None
        fix.matches_label.setStringValue_(COUNTING)
        fix.show_button.setHidden_(True)
        fix.examples.setHidden_(True)
        fix.timer = timers.after(MATCH_DEBOUNCE_S, self.later("history.fix_count", self._count))

    def _count(self) -> None:
        fix = self.fix
        if fix is None:
            return
        fix.timer = None
        draft, generation = fix.draft, fix.generation
        if not draft.can_save():
            fix.matches_label.setStringValue_("")
            return
        term = draft.base_term(fix.current)
        texts = tuple(item.dictation.text for item in self.model.items)
        self.parts.run(
            lambda: matches(term, texts),
            self.answer("history.fix_counted", lambda result: self._counted(generation, result)),
        )

    def _counted(self, generation: int, result: object) -> None:
        fix = self.fix
        if fix is None or generation != fix.generation:
            return
        if isinstance(result, BaseException):
            logs.report_error("history.fix_count", result)
            fix.matches_label.setStringValue_("")
            return
        if isinstance(result, Matches):
            fix.counted = result
            fix.matches_label.setStringValue_(matches_line(result.count))
            fix.show_button.setHidden_(not result.shown)

    def show_matches(self) -> None:
        fix = self.fix
        if fix is None or fix.counted is None:
            return
        lines = [f"{m.before}\n→ {m.after}" for m in fix.counted.shown]
        fix.examples.setStringValue_("\n\n".join(lines))
        fix.examples.setHidden_(False)
        fix.show_button.setHidden_(True)

    def save_fix(self) -> None:
        """Handle Return in the popover by saving on the file writer."""
        fix = self.fix
        item = self.model.item(fix.draft.target.dictation_id) if fix is not None else None
        if fix is None or item is None or not fix.draft.can_save():
            return
        draft = replace(fix.draft)
        fix.save.setEnabled_(False)  # Allow one save per popover.
        terms, reader, text = self.parts.store, self.parts.reader, item.dictation.text
        self.parts.writer(
            lambda: save_fix(terms, reader, text, draft),
            self.answer("history.fix_saved", lambda result: self._saved(draft, result)),
        )

    def _saved(self, draft: FixDraft, result: object) -> None:
        if isinstance(result, BaseException):
            logs.report_error("history.fix_save", result)
            why = DICTIONARY_REFUSED.format(why=result) if isinstance(result, DictionaryError) else NOT_SAVED
            if self.fix is not None and self.fix.draft.target == draft.target:
                self.fix.message.setStringValue_(why)
                self.fix.message.setHidden_(False)
                self.fix.save.setEnabled_(True)
            else:
                self.say(why)
            return
        fix = draft.correction()
        log.info(
            "ui.history_fix",
            dictation_id=fix.id,
            chars=edit_size(fix.heard, fix.written),
            new_term=bool(result),
            seconds=round(self.parts.clock() - draft.opened_at, 1),
        )
        item = self.model.corrected(fix)
        if item is not None and self.parts.recent is not None:
            self.parts.recent.correct(fix.id, history.recent_entry(item.dictation, self.model.fixes[fix.id]))
        self.close_fix()
        self.redraw()

    def close_fix(self) -> None:
        fix, self.fix = self.fix, None
        if fix is None:
            return
        if fix.timer is not None:
            fix.timer.cancel()
        fix.generation += 1
        if fix.popover.isShown():
            fix.popover.performClose_(None)

    def fix_closed(self) -> None:
        if self.fix is not None and not self.fix.popover.isShown():
            self.close_fix()

    def ask_delete(self) -> None:
        """Handle Delete or the row menu by showing the in-app alert, then deleting."""
        item = self.model.selected_item()
        window = self.table.window() if self.table is not None else None
        if item is None or window is None:
            return
        ident = item.id
        self.parts.ask(window, self.later("history.delete", lambda: self.delete(ident)))

    def delete(self, ident: str) -> None:
        """Delete on the file writer, after any fix that the writer is saving."""
        reader, saver, recent = self.parts.reader, self.parts.saver, self.parts.recent
        self.parts.writer(
            lambda: delete_dictation(reader, saver, recent, ident),
            self.answer("history.deleted", lambda result: self._deleted(ident, result)),
        )

    def _deleted(self, ident: str, result: object) -> None:
        if isinstance(result, BaseException):
            logs.report_error("history.delete", result)
            self.say(NOT_DELETED)
            return
        log.info("ui.history_delete", dictation_id=ident, found=bool(result))
        if self.fix is not None and self.fix.draft.target.dictation_id == ident:
            self.close_fix()
        self.message = ""
        self.model.deleted(ident)
        self.redraw()

    def context_menu(self) -> Any:
        menu = AppKit.NSMenu.alloc().initWithTitle_("")
        copy = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(COPY_TITLE, "copyClicked:", "")
        fix = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(FIX_TITLE, "fixClicked:", "")
        for entry in (copy, fix):
            entry.setTarget_(self.target)
            menu.addItem_(entry)
        menu.setAutoenablesItems_(False)
        fix.setEnabled_(self.can_fix)
        return menu

    def _build(self) -> Any:
        root = AppKit.NSView.alloc().init()
        split = AppKit.NSSplitView.alloc().init()
        split.setVertical_(True)
        split.setDividerStyle_(AppKit.NSSplitViewDividerStyleThin)
        split.setArrangesAllSubviews_(True)
        list_pane, detail_pane = self._list_pane(), self._detail_pane()
        split.addArrangedSubview_(list_pane)
        split.addArrangedSubview_(detail_pane)
        list_pane.widthAnchor().constraintGreaterThanOrEqualToConstant_(LIST_MIN_PT).setActive_(True)
        detail_pane.widthAnchor().constraintGreaterThanOrEqualToConstant_(DETAIL_MIN_PT).setActive_(True)
        split.setHoldingPriority_forSubviewAtIndex_(AppKit.NSLayoutPriorityDefaultLow + 1, 0)
        root.addSubview_(split)
        design.pin(split, root)
        self.split = split
        for state, view in self._state_views().items():
            root.addSubview_(view)
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            view.centerXAnchor().constraintEqualToAnchor_(root.centerXAnchor()).setActive_(True)
            view.centerYAnchor().constraintEqualToAnchor_(root.centerYAnchor()).setActive_(True)
            view.widthAnchor().constraintLessThanOrEqualToAnchor_constant_(root.widthAnchor(), -2 * MARGIN).setActive_(
                True
            )
            self.state_views[state] = view
        self.redraw()
        return root

    def _list_pane(self) -> Any:
        table = SBHistoryTable.alloc().init()
        table.page = self
        table.setStyle_(AppKit.NSTableViewStyleInset)
        table.setHeaderView_(None)
        table.setFloatsGroupRows_(True)
        table.setRowHeight_(design.ROW_HISTORY_PT)
        table.setUsesAutomaticRowHeights_(False)
        table.addTableColumn_(AppKit.NSTableColumn.alloc().initWithIdentifier_("dictation"))
        table.setColumnAutoresizingStyle_(AppKit.NSTableViewUniformColumnAutoresizingStyle)
        table.setMenu_(self._row_menu())
        table.setDataSource_(self.target)
        table.setDelegate_(self.target)
        table.setAccessibilityLabel_("Dictations")
        scroll = AppKit.NSScrollView.alloc().init()
        scroll.setDocumentView_(table)
        scroll.setHasVerticalScroller_(True)
        scroll.setDrawsBackground_(False)
        self.table = table
        problem = design.label("", Style.CALLOUT, secondary=True, wrapping=True)
        problem.setSelectable_(True)  # Let the user copy a line number.
        self.problem = problem
        pane = design.vertical([problem, scroll], spacing=SPACE_S)
        pane.setEdgeInsets_(AppKit.NSEdgeInsets(0.0, 0.0, 0.0, 0.0))
        for view in (problem, scroll):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
        problem.leadingAnchor().constraintEqualToAnchor_constant_(pane.leadingAnchor(), MARGIN).setActive_(True)
        problem.trailingAnchor().constraintEqualToAnchor_constant_(pane.trailingAnchor(), -MARGIN).setActive_(True)
        scroll.widthAnchor().constraintEqualToAnchor_(pane.widthAnchor()).setActive_(True)
        return pane

    def _row_menu(self) -> Any:
        menu = AppKit.NSMenu.alloc().initWithTitle_("Dictation")
        for title, action in ((COPY_TITLE, "copyRowClicked:"), (DELETE_TITLE + design.ELLIPSIS, "deleteClicked:")):
            entry = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, "")
            entry.setTarget_(self.target)
            menu.addItem_(entry)
        return menu

    def _detail_pane(self) -> Any:
        header = design.label("", Style.HEADLINE)
        when = design.label("", Style.SUBHEADLINE, secondary=True)
        when.setFont_(self._digits(Style.SUBHEADLINE))
        self.when = when
        text = SBDetailText.alloc().initWithFrame_(((0, 0), (DETAIL_MIN_PT, DETAIL_MIN_PT)))
        text.page = self
        text.setEditable_(False)
        text.setSelectable_(True)
        text.setRichText_(False)
        text.setDrawsBackground_(False)
        text.setUsesFindBar_(False)
        text.setUsesFindPanel_(False)  # Turn off Find, including Use Selection for Find.
        text.setAllowsUndo_(False)
        if text.respondsToSelector_(b"setWritingToolsBehavior:"):
            text.setWritingToolsBehavior_(WRITING_TOOLS_NONE)
        text.setDelegate_(self.target)
        text.setTextContainerInset_((0.0, 0.0))
        text.textContainer().setLineFragmentPadding_(0.0)
        text.setVerticallyResizable_(True)
        text.setHorizontallyResizable_(False)
        text.setAutoresizingMask_(AppKit.NSViewWidthSizable)
        text.textContainer().setWidthTracksTextView_(True)
        text.setAccessibilityLabel_("Dictated text")
        scroll = AppKit.NSScrollView.alloc().init()
        scroll.setDocumentView_(text)
        scroll.setHasVerticalScroller_(True)
        scroll.setDrawsBackground_(False)
        self.text, self.header = text, header
        meta = design.label("", Style.CALLOUT, secondary=True, wrapping=True)
        self.meta = meta
        self.copy_button = design.button(COPY_TITLE, self.target, "copyClicked:")
        self.fix_button = design.button(FIX_TITLE, self.target, "fixClicked:")
        buttons = design.horizontal([self.copy_button, self.fix_button], spacing=SPACE_S)
        self.fix_hint = design.wrapping(design.label(FIX_HINT, Style.CALLOUT, secondary=True, wrapping=True))
        status = design.label("", Style.CALLOUT, secondary=True, wrapping=True)
        status.setHidden_(True)
        self.status = status
        pane = design.vertical([header, when, scroll, meta, buttons, self.fix_hint, status], spacing=SPACE_M)
        pane.setCustomSpacing_afterView_(SPACE_S, buttons)
        pane.setCustomSpacing_afterView_(2.0, header)
        pane.setEdgeInsets_(AppKit.NSEdgeInsets(MARGIN, MARGIN, MARGIN, MARGIN))
        for view in (header, when, scroll, meta, self.fix_hint, status):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            view.widthAnchor().constraintEqualToAnchor_constant_(pane.widthAnchor(), -2 * MARGIN).setActive_(True)
        scroll.setContentHuggingPriority_forOrientation_(1.0, AppKit.NSLayoutConstraintOrientationVertical)
        scroll.setContentCompressionResistancePriority_forOrientation_(
            1.0, AppKit.NSLayoutConstraintOrientationVertical
        )
        return pane

    def _state_views(self) -> dict[State, Any]:
        spinner = AppKit.NSProgressIndicator.alloc().init()
        spinner.setStyle_(AppKit.NSProgressIndicatorStyleSpinning)
        spinner.setDisplayedWhenStopped_(False)
        spinner.setHidden_(True)  # Shown only after LOADING_SPINNER_DELAY_S.
        spinner.setAccessibilityLabel_("Loading the dictations")
        self.spinner = spinner
        key_line = design.horizontal(
            [
                design.label(EMPTY_BEFORE_KEY, secondary=True),
                design.keycap(self.parts.key.symbol, self.parts.key.spoken).view,
                design.label(EMPTY_AFTER_KEY, secondary=True),
            ],
            spacing=SPACE_XS,
        )
        empty = design.empty_state(EMPTY_SYMBOL, EMPTY_TITLE, "")
        last = empty.arrangedSubviews()[-1]
        empty.removeArrangedSubview_(last)
        last.removeFromSuperview()
        empty.addArrangedSubview_(key_line)
        unreadable = design.empty_state(EMPTY_SYMBOL, UNREADABLE_TITLE, "")
        self._unreadable_line = unreadable.arrangedSubviews()[-1]
        self._unreadable_line.setSelectable_(True)
        return {
            State.LOADING: spinner,
            State.EMPTY: empty,
            State.NO_MATCH: design.empty_state(EMPTY_SYMBOL, NO_MATCH_TITLE, NO_MATCH_LINE),
            State.UNREADABLE: unreadable,
        }

    def _fix_view(self, draft: FixDraft, current: dictionary.Dictionary) -> _Fix:
        field_ = AppKit.NSTextField.textFieldWithString_(draft.typed)
        field_.setDelegate_(self.target)
        field_.setFont_(design.font(Style.BODY))
        field_.setAccessibilityLabel_(WRITTEN_AS)
        field_.widthAnchor().constraintEqualToConstant_(POPOVER_FIELD_PT).setActive_(True)
        heard = design.label(draft.target.heard, Style.BODY)
        heard.setSelectable_(True)
        grid = AppKit.NSGridView.gridViewWithViews_(
            [
                [design.label(HEARD, Style.CALLOUT, secondary=True), heard],
                [design.label(WRITTEN_AS, Style.CALLOUT, secondary=True), field_],
            ]
        )
        grid.setRowSpacing_(SPACE_S)
        grid.setColumnSpacing_(SPACE_M)
        grid.cellForView_(field_).setYPlacement_(AppKit.NSGridCellPlacementCenter)
        grid.columnAtIndex_(0).setXPlacement_(AppKit.NSGridCellPlacementTrailing)
        guard_box = AppKit.NSButton.checkboxWithTitle_target_action_(GUARD_HEARD, self.target, "guardToggled:")
        guard_box.setFont_(design.font(Style.CALLOUT))
        matches_label = design.label(COUNTING, Style.CALLOUT, secondary=True)
        matches_label.setToolTip_(MATCHES_TIP)
        show = design.button(SHOW_MATCHES, self.target, "showMatches:")
        show.setBordered_(False)
        show.setFont_(design.font(Style.CALLOUT))
        show.setContentTintColor_(AppKit.NSColor.linkColor())
        show.setHidden_(True)
        examples = design.label("", Style.CALLOUT, secondary=True, wrapping=True)
        examples.setHidden_(True)
        message = design.label("", Style.CALLOUT, wrapping=True)
        message.setTextColor_(design.color(design.SIGNAL))
        message.setHidden_(True)
        cancel = design.button(CANCEL, self.target, "cancelFix:", "\x1b")
        save = design.button(FIX_SAVE, self.target, "saveFix:", "\r")
        buttons = design.horizontal([], spacing=SPACE_S)
        for button in (cancel, save):
            buttons.addView_inGravity_(button, AppKit.NSStackViewGravityTrailing)
        stack = design.vertical(
            [
                grid,
                guard_box,
                design.horizontal([matches_label, show], spacing=SPACE_XS),
                examples,
                message,
                buttons,
            ],
            spacing=SPACE_M,
        )
        stack.setEdgeInsets_(AppKit.NSEdgeInsets(SPACE_L, SPACE_L, SPACE_L, SPACE_L))
        stack.setCustomSpacing_afterView_(SPACE_L, message)
        for view in (examples, message):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            view.widthAnchor().constraintLessThanOrEqualToAnchor_constant_(
                stack.widthAnchor(), -2 * SPACE_L
            ).setActive_(True)
        buttons.setTranslatesAutoresizingMaskIntoConstraints_(False)
        buttons.widthAnchor().constraintEqualToAnchor_constant_(stack.widthAnchor(), -2 * SPACE_L).setActive_(True)
        controller = AppKit.NSViewController.alloc().init()
        controller.setView_(stack)
        popover = AppKit.NSPopover.alloc().init()
        popover.setContentViewController_(controller)
        popover.setBehavior_(AppKit.NSPopoverBehaviorTransient)
        popover.setDelegate_(self.target)
        return _Fix(draft, popover, stack, field_, guard_box, matches_label, show, message, examples, save, current)

    def redraw(self) -> None:
        if self._view is None:
            self.shell.refresh_subtitle()
            return
        state = self.model.state
        self.split.setHidden_(state is not State.LIST)
        for name, view in self.state_views.items():
            view.setHidden_(name is not state or (name is State.LOADING and self._spinner_timer is not None))
        if state is not State.LOADING and self.spinner is not None:
            self.spinner.stopAnimation_(None)
        self._unreadable_line.setStringValue_(self.model.problem_line())
        line = self.model.problem_line() if state is State.LIST else ""
        self.problem.setStringValue_(line)
        self.problem.setHidden_(not line)
        self._drawing = True
        try:
            self.table.reloadData()
            row = self.model.row_of(self.model.selected)
            if row >= 0:
                self.table.selectRowIndexes_byExtendingSelection_(AppKit.NSIndexSet.indexSetWithIndex_(row), False)
                self.table.scrollRowToVisible_(row)
            else:
                self.table.deselectAll_(None)
        finally:
            self._drawing = False
        self._draw_detail()
        self.shell.refresh_subtitle()

    def _draw_detail(self) -> None:
        if self.text is None:
            return
        item = self.model.selected_item()
        storage = self.text.textStorage()
        if item is None:
            storage.setAttributedString_(AppKit.NSAttributedString.alloc().initWithString_(""))
            self.header.setStringValue_("")
            self.when.setStringValue_("")
            self.meta.setStringValue_("")
        else:
            storage.setAttributedString_(self._styled(item.fixed))
            app, when = detail_header(item)
            self.header.setStringValue_(app)
            self.when.setStringValue_(when)
            self.meta.setStringValue_(meta_line(item))
            self.text.setSelectedRange_((0, 0))
        self.say(self.message)
        self.draw_buttons()

    def draw_buttons(self) -> None:
        if self.copy_button is None:
            return
        self.copy_button.setEnabled_(self.model.selected_item() is not None)
        self.fix_button.setEnabled_(self.can_fix)
        # Show the hint while no word is selected.
        item = self.model.selected_item()
        start, end = self._selection(item) if item is not None and self.text is not None else (0, 1)
        self.fix_hint.setHidden_(start != end)

    def _styled(self, fixed: Fixed) -> Any:
        paragraph = AppKit.NSMutableParagraphStyle.alloc().init()
        paragraph.setLineHeightMultiple_(design.DICTATED_LINE_HEIGHT)
        base = {
            AppKit.NSFontAttributeName: design.font(Style.BODY),
            AppKit.NSForegroundColorAttributeName: AppKit.NSColor.labelColor(),
            AppKit.NSParagraphStyleAttributeName: paragraph,
        }
        styled = AppKit.NSMutableAttributedString.alloc().initWithString_attributes_(fixed.text, base)
        for span in fixed.spans:
            start = to_utf16(fixed.text, span.start)
            length = to_utf16(fixed.text, span.end) - start
            styled.addAttributes_range_(
                {
                    AppKit.NSUnderlineStyleAttributeName: AppKit.NSUnderlineStyleSingle,
                    AppKit.NSUnderlineColorAttributeName: design.color(design.ACCENT),
                    AppKit.NSToolTipAttributeName: f"{HEARD}: {span.heard}",
                },
                (start, length),
            )
        return styled

    def _draw_fix(self) -> None:
        fix = self.fix
        if fix is None:
            return
        draft = fix.draft
        words = draft.guard_title(fix.current)
        fix.guard_box.setHidden_(not words)
        if words:
            fix.guard_box.setTitle_(words)
        fix.guard_box.setState_(AppKit.NSControlStateValueOn if draft.replace_common else AppKit.NSControlStateValueOff)
        problem = draft.problem()
        fix.message.setStringValue_(problem)
        fix.message.setHidden_(not problem)
        fix.save.setEnabled_(draft.can_save())

    def _digits(self, style: Style) -> Any:
        weight = AppKit.NSFontWeightSemibold if style is Style.HEADLINE else AppKit.NSFontWeightRegular
        return design.digits(style, weight)

    def cell(self, table: Any, row: int) -> Any:
        found = self.model.rows[row]
        if isinstance(found, Header):
            header = table.makeViewWithIdentifier_owner_("day", None)
            if header is None:
                header = AppKit.NSTableCellView.alloc().init()
                header.setIdentifier_("day")
                label = design.label("", Style.HEADLINE)
                header.addSubview_(label)
                header.setTextField_(label)
                label.setTranslatesAutoresizingMaskIntoConstraints_(False)
                label.leadingAnchor().constraintEqualToAnchor_constant_(header.leadingAnchor(), SPACE_XS).setActive_(
                    True
                )
                label.centerYAnchor().constraintEqualToAnchor_(header.centerYAnchor()).setActive_(True)
            header.textField().setStringValue_(found.label)
            return header
        cell = table.makeViewWithIdentifier_owner_("row", None)
        if cell is None:
            cell = self._row_cell()
        item = found
        time_text = row_time(item.dictation.time)
        cell.time_label.setStringValue_(time_text)
        cell.app_label.setStringValue_(item.dictation.app)
        marked = badge(item)
        cell.badge.setStringValue_(marked)
        cell.badge.setHidden_(not marked)
        outcome = item.dictation.outcome
        symbol_name = BADGE_SYMBOLS.get(outcome)
        if symbol_name is not None:
            cell.badge_symbol.setImage_(design.symbol(symbol_name, marked))
        cell.badge_symbol.setHidden_(symbol_name is None)
        cell.signal = bool(marked) and symbol_name is None
        cell.tint_badge(emphasized=cell.backgroundStyle() == AppKit.NSBackgroundStyleEmphasized)
        heard = bool(item.fixed.text)
        cell.textField().setStringValue_(item.fixed.text if heard else NOTHING_HEARD)
        cell.textField().setTextColor_(AppKit.NSColor.labelColor() if heard else AppKit.NSColor.tertiaryLabelColor())
        cell.copy_button.setIdentifier_(item.id)
        cell.copy_button.setHidden_(True)  # The button shows on hover.
        cell.setAccessibilityLabel_(", ".join(p for p in (time_text, item.dictation.app, marked, item.fixed.text) if p))
        return cell

    def _row_cell(self) -> Any:
        cell = SBHistoryCell.alloc().init()
        cell.setIdentifier_("row")
        time_label = design.label("", Style.SUBHEADLINE, secondary=True)
        time_label.setFont_(self._digits(Style.SUBHEADLINE))
        app_label = design.label("", Style.SUBHEADLINE, secondary=True)
        app_label.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        marked = design.label("", Style.SUBHEADLINE)
        badge_symbol = AppKit.NSImageView.alloc().init()
        badge_symbol.setSymbolConfiguration_(
            AppKit.NSImageSymbolConfiguration.configurationWithTextStyle_scale_(
                AppKit.NSFontTextStyleSubheadline, AppKit.NSImageSymbolScaleSmall
            )
        )
        badge_symbol.setAccessibilityElement_(False)  # The badge's word already says it.
        top = design.horizontal([time_label, app_label, badge_symbol, marked], spacing=SPACE_S)
        top.setCustomSpacing_afterView_(SPACE_XS / 2, badge_symbol)
        app_label.setContentCompressionResistancePriority_forOrientation_(
            AppKit.NSLayoutPriorityDefaultLow, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        text = design.label("", Style.BODY, wrapping=True)
        text.setMaximumNumberOfLines_(PREVIEW_LINES)
        text.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        text.cell().setTruncatesLastVisibleLine_(True)  # The second line ends in an ellipsis.
        text.setContentCompressionResistancePriority_forOrientation_(
            AppKit.NSLayoutPriorityDefaultLow, AppKit.NSLayoutConstraintOrientationHorizontal
        )
        copy = SBCopyButton.buttonWithTitle_target_action_("", self.target, "rowCopyClicked:")
        copy.setBordered_(False)
        copy.setToolTip_(COPY_TITLE)
        copy.setAccessibilityLabel_(COPY_TITLE)
        copy.setHidden_(True)
        symbol = AppKit.NSImageView.imageViewWithImage_(design.symbol(COPY_SYMBOL, COPY_TITLE))
        symbol.setContentTintColor_(AppKit.NSColor.secondaryLabelColor())
        copy.addSubview_(symbol)
        symbol.setTranslatesAutoresizingMaskIntoConstraints_(False)
        symbol.centerXAnchor().constraintEqualToAnchor_(copy.centerXAnchor()).setActive_(True)
        symbol.centerYAnchor().constraintEqualToAnchor_(copy.centerYAnchor()).setActive_(True)
        copy.symbol = symbol
        for view in (top, text, copy):
            view.setTranslatesAutoresizingMaskIntoConstraints_(False)
            cell.addSubview_(view)
        for constraint in (
            top.topAnchor().constraintEqualToAnchor_constant_(cell.topAnchor(), SPACE_S),
            top.leadingAnchor().constraintEqualToAnchor_constant_(cell.leadingAnchor(), SPACE_XS),
            top.trailingAnchor().constraintLessThanOrEqualToAnchor_constant_(copy.leadingAnchor(), -SPACE_XS),
            text.topAnchor().constraintEqualToAnchor_constant_(top.bottomAnchor(), SPACE_XS),
            text.leadingAnchor().constraintEqualToAnchor_(top.leadingAnchor()),
            text.trailingAnchor().constraintEqualToAnchor_constant_(copy.leadingAnchor(), -SPACE_XS),
            copy.trailingAnchor().constraintEqualToAnchor_constant_(cell.trailingAnchor(), -SPACE_XS),
            copy.centerYAnchor().constraintEqualToAnchor_(cell.centerYAnchor()),
            copy.widthAnchor().constraintEqualToConstant_(COPY_BUTTON_PT),
            copy.heightAnchor().constraintEqualToConstant_(COPY_BUTTON_PT),
        ):
            constraint.setActive_(True)
        cell.setTextField_(text)
        cell.time_label, cell.app_label, cell.badge, cell.copy_button = time_label, app_label, marked, copy
        cell.badge_symbol = badge_symbol
        return cell
