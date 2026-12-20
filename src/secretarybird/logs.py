"""Write every log line: console lines in the terminal and JSON lines in the app's log."""

from __future__ import annotations

import json
import logging
import sys
import threading
import traceback
from contextlib import suppress
from typing import TYPE_CHECKING, Any, override

import structlog
from structlog.contextvars import merge_contextvars
from structlog.processors import ExceptionRenderer, JSONRenderer, TimeStamper, add_log_level, format_exc_info
from structlog.tracebacks import ExceptionDictTransformer

from secretarybird.stamp import Mode

if TYPE_CHECKING:
    from collections.abc import Callable, MutableMapping
    from types import TracebackType

    from structlog.typing import FilteringBoundLogger, Processor

LOG_LEVEL = logging.INFO  # Nothing logs at `debug`.
LIBRARY_LEVEL = logging.WARNING  # This level applies in app mode.
SCRUB_MIN_CHARS = 4  # Shorter texts are not scrubbed, so a dictated "ok" does not blank common words.
SCRUBBED = "<text>"
WRITE_ERRORS = "backslashreplace"
DEFAULT_ENCODING = "utf-8"
TEXT_INDENT = "  "
MAIN_THREAD = "main"
HIDDEN = frozenset({"event", "level", "timestamp", "exception"})  # A plain line leaves these fields out.

log: FilteringBoundLogger = structlog.get_logger()


class Scrub:
    """Blank the dictated texts in flight in every line, so the log never holds dictated text."""

    def __init__(self) -> None:
        # This is not a contextvar because merge_contextvars would write it into each line.
        self.texts: tuple[str, ...] = ()

    def __call__(self, line: str) -> str:
        forms = {
            form
            for text in self.texts
            if len(text) >= SCRUB_MIN_CHARS
            for form in (text, json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1], repr(text)[1:-1])
        }
        # Replace the longest first, because one text may contain another.
        for form in sorted(forms, key=len, reverse=True):
            line = line.replace(form, SCRUBBED)
        return line


scrub = Scrub()


class Lines:
    """Act as structlog's logger, writing each scrubbed line in one write under one lock.

    `sys.stdout` is looked up again at each write.
    """

    def __init__(self) -> None:
        self.mode = Mode.TERMINAL
        self._lock = threading.Lock()

    def msg(self, line: str) -> None:
        if not line:  # A QUIET line is not written.
            return
        with suppress(Exception):  # Never raise, because logging runs in finally blocks and on watchdogs.
            self._write(scrub(line))

    debug = info = warning = warn = error = critical = exception = fatal = failure = log = msg

    def show_text(self, text: str) -> None:
        """Write the unscrubbed text of a dictation that was not pasted under its line, in the terminal only."""
        if self.mode is Mode.APP:
            return
        with suppress(Exception):
            self._write(f"{TEXT_INDENT}{text}")

    def _write(self, line: str) -> None:
        stream = sys.stdout
        encoding = getattr(stream, "encoding", None) or DEFAULT_ENCODING
        whole = line.encode(encoding, WRITE_ERRORS).decode(encoding) + "\n"
        with self._lock:
            stream.write(whole)
            stream.flush()


WRITER = Lines()


TIMINGS = (
    ("duration_ms", "rec"),
    ("pause_media", "pause"),
    ("down_to_first_frame", "first frame"),
    ("release_to_captured", "captured"),
    ("encode", "encode"),
    ("warm_wait", "warm wait"),
    ("transcription", "model"),
    ("release_to_text", "text"),
    ("release_to_paste", "paste"),
    ("resume_media", "resume"),
)  # Each pair is (field, short name), in the order the dictation passes through them.


def dictation_line(event: MutableMapping[str, Any]) -> str:
    """Return a dictation's line, with its outcome and reason followed by its timings."""
    outcome, reason = str(event["outcome"]), str(event.get("reason") or "")
    head = f"{outcome}: {reason}" if reason else outcome
    if outcome == "copied":
        head = f"copied: press Cmd+V ({reason})"
    t = {"duration_ms": event.get("duration_ms"), **(event.get("timings_ms") or {})}
    timings = ", ".join(f"{label} {t[name]:.0f}" for name, label in TIMINGS if t.get(name) is not None)
    return f"{head}  [{timings} ms]" if timings else head


def summary_line(event: MutableMapping[str, Any]) -> str:
    def spread(p50: float | None, p90: float | None) -> str:
        if p50 is None or p90 is None:
            return "none"
        return f"p50 {p50:.0f} ms, p90 {p90:.0f} ms"

    text = spread(event["text_p50_ms"], event["text_p90_ms"])
    paste = spread(event["paste_p50_ms"], event["paste_p90_ms"])
    return f"{event['dictations']} dictations; release to text {text}; release to paste {paste}"


def refused_line(event: MutableMapping[str, Any]) -> str:
    if event["why"] == "limit":
        return (
            f"relaunch refused: {event['recent']} relaunches in the last {event['window_s']:.0f} s "
            f"(limit {event['limit']})"
        )
    return "relaunch refused: not running as an app"


PRESS_DROPPED = {
    "busy": "ignored a press made while the last dictation was being finished: hold the key again",
    "paused": "ignored a press while paused: resume from the menu bar",
    "loading": "ignored a press while the model loads: try again in a moment",
    "recovery": "ignored a press while the recovery key is shown: save it first, or close the window",
}  # The keys are `loop.Why` values.

QUIET = ""  # The writer skips an empty console line.


def indented(text: str) -> str:
    return f"{TEXT_INDENT}{text}"


def restored_line(event: MutableMapping[str, Any]) -> str:
    """Return a clipboard restore's line, or QUIET when the clipboard was restored."""
    result = event["result"]
    if result == "changed":
        return "the clipboard changed after the paste, so the new contents are kept"
    if result == "unread":
        return f"the clipboard was left as it is (its state could not be read: {event['error_type']})"
    if result == "failed":
        return f"the earlier clipboard could not be put back ({event['error_type']}); the text is left on it"
    return QUIET  # The clipboard was restored, or it was emptied and `clipboard.left_empty` reports that.


def left_empty_line(event: MutableMapping[str, Any]) -> str:
    second = f", then {event['second_error_type']}" if event.get("second_error_type") else ""
    return f"the clipboard is left empty: the {event['after']} failed ({event['error_type']}{second})"


REQUEST_OUTCOMES = {
    "pasted": "pasted",
    "copied": "copied: press Cmd+V",
    "dropped": "dropped: a dictation was in flight",
    "refused": "refused: too old for the hot key, paste it from the menu",
    "none": "nothing to paste yet",
    "failed": "failed: the clipboard could not be written",
}


def request_line(what: str, event: MutableMapping[str, Any]) -> str:
    """Return the line for a Paste last, Copy last or Recent request."""
    outcome = REQUEST_OUTCOMES.get(event["outcome"], event["outcome"])
    why = f" ({event['copied_why']})" if event.get("copied_why") else ""
    return f"{what}: {outcome}{why}"


def decided_line(event: MutableMapping[str, Any]) -> str:
    steps = ", ".join(f"{name} {ms:g}" for name, ms in event["steps_ms"].items())
    cap = "; waited to the limit" if event["capped"] else ""
    return (
        f"media: {event['outcome']}; output running: {event['bundles'] or 'none'}; "
        f"before the key {event['before_key']}, after {event['after_key']} dBFS"
        f"{f'; {steps} ms' if steps else ''}{cap}"
    )


def crash_line(event: MutableMapping[str, Any]) -> str:
    return f"an uncaught error ended the {event['thread']} thread"


LINES: dict[str, Callable[[MutableMapping[str, Any]], str]] = {
    "dictation": dictation_line,
    "microphone.slow_start": lambda e: (
        f"warning: the microphone took {e['down_to_first_frame_ms']:.0f} ms to start; the first word may be clipped"
    ),
    "press.dropped": lambda e: PRESS_DROPPED.get(e["why"], f"ignored a press ({e['why']})"),
    "press.ignored_settings": lambda _e: "ignored a press made in Secretarybird's own Settings page",
    "clipboard.restored": restored_line,
    "clipboard.left_empty": left_empty_line,
    "clipboard.busy": lambda e: (
        f"the clipboard was not given back: a clipboard call was still running after {e['waited_s']:g} s"
    ),
    "clipboard.count_failed": lambda e: (
        f"the clipboard's change count could not be read ({e['error_type']}); it is saved afresh"
    ),
    "clipboard.access_failed": lambda e: (
        f"the clipboard's access setting could not be read ({e['error_type']}); it is read as allowed"
    ),
    "paste.layout_unread": lambda e: (
        f"the keyboard layout could not be read ({e['error_type']}); the paste uses the US position of V"
    ),
    "microphone.refreshed": lambda e: (
        f"the input devices changed: PortAudio restarted in {e['portaudio_refresh_ms']:.0f} ms"
    ),
    "microphone.list_failed": lambda e: (
        f"the microphone list could not be read ({e['error_type']}); the last one stays"
    ),
    "microphone.refresh_failed": lambda e: (
        f"the input devices changed, but PortAudio did not restart ({e['error_type']}); it tries again"
    ),
    "media.resumed": lambda e: f"resumed what was playing ({e['mode']})",
    "media.decided": decided_line,
    "media.unavailable": lambda e: "media cannot be paused: no sound can be heard (System Audio Recording is off)",
    "media.wrong_target": lambda e: (
        f"media key reached another app ({e['bundles'] or 'unknown'}) and was pressed again to undo it"
    ),
    "media.fade_unavailable": lambda _e: "the output's volume cannot be set, so the media is paused without a fade",
    "media.failed": lambda e: f"the media {e['what']} failed ({e['error_type']}); dictating goes on",
    "media.slow": lambda e: f"the media {e['what']} took more than {e['limit_s']:g} s; dictating did not wait for it",
    "media.busy": lambda e: f"the volume was not put back: a volume change was still running after {e['waited_s']:g} s",
    "ui.paste_last": lambda e: request_line("paste last", e),
    "ui.copy_last": lambda e: request_line("copy last", e),
    "ui.recent_paste": lambda e: request_line("a recent dictation", e),
    "dictionary.refused": lambda e: f"the dictionary did not load; the last good one is in use: {e['why']}",
    "dictionary.failed": lambda e: f"the dictionary failed ({e['error_type']}); the model's text was used",
    "history.write_failed": lambda e: (
        f"the dictation was not saved to History ({e['error_type']}: {e['error_name']}); it is kept in memory"
    ),
    "history.dropped": lambda e: f"a dictation that was not saved was let go ({e['why']}): {e['dictation']}",
    "history.lost": lambda e: f"{e['count']} dictations were not saved to History before the quit",
    "dbkey.created": lambda _e: "a new encryption key for the history was made and kept in the Keychain",
    "dbkey.unconfirmed": lambda _e: "Open Secretarybird.app once to save the recovery key.",
    "dbkey.confirmed": lambda _e: "the recovery key was saved and confirmed",
    "dbkey.shown": lambda e: f"show the recovery key: {e['result']}",
    "dbkey.promoted": lambda _e: "the history's new key, left by a rotation, is now the key in the Keychain",
    "dbkey.pending_clear_failed": lambda e: f"a rotation's leftover key could not be deleted ({e['error_type']})",
    "dbkey.start_failed": lambda e: "\n".join(
        [f"the history could not be opened: an error in the app ({e['error_type']})", *map(indented, e["frames"])]
    ),
    "history.set_aside": lambda e: f"the history's {e['files']} files were set aside, not deleted: it starts empty",
    "dbkey.restored": lambda e: (
        f"recovery key: {e['result']}" + (f" ({e['error_type']})" if e.get("error_type") else "")
    ),
    "hang": lambda e: (
        f"{e['what']} did not return within {e['limit_s']:.0f} s; exiting so it cannot stall every later dictation"
    ),
    "run.ready": lambda e: (
        f"ready in {e['seconds']:.1f} s: hold {str(e['dictation_key']).replace('_', ' ')}, speak, release; "
        f"{e['how_to_stop']}"
    ),
    "run.summary": summary_line,
    "setup.stopped": lambda e: "\n".join(e["lines"]),
    "setup.warning": lambda e: "\n".join(e["lines"]),
    "model.downloaded": lambda e: (
        f"the speech model was downloaded and checked: {e['gb']:.1f} GB in {e['seconds']:.0f} s"
    ),
    "model.download_failed": lambda e: f"the speech model's download stopped: {e['why']}",
    "model.load_hung": lambda e: f"loading the model did not finish within {e['limit_s']:.0f} s; exiting",
    "pill.start_failed": lambda e: f"the pill could not start and is off for this run: {e['error_type']}",
    "pill.failed": lambda e: f"the pill failed and is off for the rest of this run: {e['error_type']}",
    "sounds.failed": lambda e: f"the sounds failed and are off for the rest of this run: {e['error_type']}",
    "relaunch.refused": refused_line,
    "relaunch.arranged": lambda e: (
        f"relaunching {e['app']} once this process exits ({e['count']} of {e['limit']} in {e['window_s']:.0f} s)"
    ),
    "microphone.answered": lambda e: (
        "microphone: allowed"
        if e["granted"]
        else "microphone: not allowed; System Settings > Privacy & Security > Microphone turns it on"
    ),
    "system_audio.answered": lambda e: (
        "system audio recording: allowed; relaunch to use it"
        if e["granted"]
        else "system audio recording: not allowed; media is never paused until it is turned on in System Settings"
    ),
    "tap.refused": lambda e: (
        f"the key tap did not start again after a wake or a user switch; trying again in {e['retry_s']:.0f} s"
    ),
    "tap.lost": lambda e: (
        f"the key tap did not start after {e['attempts']} tries: the key is not heard until the next wake; "
        "check Input Monitoring"
    ),
    "tap.rebuilt": lambda _e: "the key tap started again: the key is heard",
    "app.error": lambda e: f"an error in the app ({e['where']}); it goes on",
    "ui.error": lambda e: f"an error in a window ({e['where']}: {e['error_type']}); it goes on",
    "ui.history_fix": lambda e: (
        f"a fix saved in History: {e['chars']} characters changed, "
        f"{'a new term' if e['new_term'] else 'an existing term'}, {e['seconds']:.1f} s from Cmd-D"
    ),
    "ui.history_delete": lambda e: (
        f"a dictation deleted in History: {e['dictation_id']}" + ("" if e["found"] else " (it was already gone)")
    ),
    "ui.settings_changed": lambda e: f"settings: {e['setting']} is now {e['value']}",
    "ui.login_item_failed": lambda e: (
        f"open at login: {'turning it on' if e['action'] == 'register' else 'turning it off'} failed (code {e['code']})"
    ),
    "ui.hotkey_unavailable": lambda e: (
        f"the {e['shortcut']} hot key could not be registered (status {e['status']}): its menu item shows no key"
    ),
    "ui.pause": lambda e: f"dictation {'paused' if e['paused'] else 'resumed'} from the menu bar",
    "ui.microphone_chosen": lambda e: (
        f"microphone chosen: {'the system default' if e['default'] else 'a device'} ({e['kind']})"
    ),
    "ui.onboarding_step": lambda e: (
        f"onboarding: {e['screen']} {e['how']} after {e['seconds']:.1f} s"
        + (", with the recovery lines" if e["recovery"] else "")
    ),
    "ui.onboarding_done": lambda e: f"onboarding done ({e['how']}) in {e['seconds']:.1f} s",
    "file_writer.close_timed_out": lambda e: (
        f"a file write was still running after {e['limit_s']:.0f} s; the quit goes on"
    ),
    "quit.cleanup_failed": lambda e: f"the clean-up before the quit failed ({e['error_type']}); the app quits anyway",
    "crash": crash_line,
    "library.log": lambda e: f"{e['logger']}: {e['message']}",
    "check.result": lambda e: f"{e['name']:<13} {'PASS' if e['passed'] else 'FAIL'}  {e['value']}",
    "check.total": lambda e: f"total {e['seconds']:.1f} s",
    "check.verdict": lambda e: "CHECK PASS" if not e["failures"] else f"CHECK FAIL ({e['failures']} failed)",
    "demo.started": lambda _e: "the pill is on the display that holds the pointer; Ctrl-C stops the demo",
}


def shown(value: object) -> str:
    """Show a value in a plain line.

    Scalars, and lists and dicts of them, are shown as they are. Anything else is shown by its type name.
    """
    if isinstance(value, str | int | float | bool | type(None)):
        return str(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(shown(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{shown(key)}: {shown(item)}" for key, item in value.items()) + "}"
    return type(value).__name__


def plain(event: MutableMapping[str, Any]) -> str:
    """Render an event that has no line as `event key=value ...`, without ever calling repr."""
    try:
        words = [shown(event.get("event")), *(f"{key}={shown(v)}" for key, v in event.items() if key not in HIDDEN)]
        return " ".join(words)
    except Exception:
        return "a log line could not be rendered"


def console(event: str, **fields: object) -> str:
    """Return an event's console line, for a caller that also shows it elsewhere."""
    try:
        return LINES[event](dict(fields, event=event))
    except Exception:
        return plain(dict(fields, event=event))


def human(_logger: object, _method: str, event: MutableMapping[str, Any]) -> str:
    """Render an event for the terminal as its line followed by the exception's text."""
    try:
        line = LINES[event["event"]](event) if event.get("event") in LINES else plain(event)
    except Exception:  # A field is missing or has the wrong type.
        line = plain(event)
    exception = event.get("exception")
    if isinstance(exception, str) and exception:
        line = f"{line}\n{exception.rstrip()}"
    return line


def type_name(value: object) -> str:
    """Serve as JSON's fallback for other values, returning the type name and never the repr."""
    return type(value).__name__


JSON = JSONRenderer(default=type_name)


def json_line(logger: object, method: str, event: MutableMapping[str, Any]) -> str:
    try:
        return str(JSON(logger, method, event))
    except Exception as error:  # The event has a key that JSON cannot encode.
        return json.dumps(
            {key: shown(event.get(key)) for key in ("event", "level", "timestamp")} | {"render_error": type_name(error)}
        )


def never_raises(step: Processor) -> Processor:
    """Wrap a processor so a failure drops the exception being rendered instead of raising."""

    def run(logger: Any, method: str, event: MutableMapping[str, Any]) -> Any:
        try:
            return step(logger, method, event)
        except Exception as error:
            event.pop("exc_info", None)
            event.pop("exception", None)
            event["render_error"] = type_name(error)
            return event

    return run


def crashed(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
    """Log an uncaught exception on the main thread. This is installed as `sys.excepthook`."""
    log.error("crash", thread=MAIN_THREAD, exc_info=(kind, error, trace))


def crashed_thread(args: threading.ExceptHookArgs) -> None:
    """Log an uncaught exception on another thread. This is installed as `threading.excepthook`.

    SystemExit is not logged, as in Python's own hook.
    """
    if args.exc_type is SystemExit:
        return
    name = args.thread.name if args.thread is not None else "unknown"
    log.error("crash", thread=name, exc_info=(args.exc_type, args.exc_value, args.exc_traceback))


class Forward(logging.Handler):
    """Forward standard-library log records as `library.log` events in app mode."""

    @override
    def emit(self, record: logging.LogRecord) -> None:
        with suppress(Exception):
            log.log(record.levelno, "library.log", logger=record.name, message=record.getMessage())


FORWARD = Forward()


def library_output(mode: Mode) -> None:
    """Route library logging and warnings to the log in app mode, and leave them raw on stderr in terminal mode."""
    root = logging.getLogger()
    root.removeHandler(FORWARD)
    if mode is Mode.APP:
        root.addHandler(FORWARD)
        root.setLevel(LIBRARY_LEVEL)
    logging.captureWarnings(mode is Mode.APP)


def without_messages(_logger: Any, _method: str, event: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """Drop each exception's message and notes in app mode, because they could quote text.

    The type and frames are kept.
    """
    _blank(event.get("exception"))
    return event


def _blank(stacks: object) -> None:
    """Blank the messages in a list of stacks, and in the members of each exception group among them."""
    if not isinstance(stacks, list):
        return
    for stack in stacks:
        if not isinstance(stack, dict):
            continue
        stack["exc_value"], stack["exc_notes"] = "", []
        # A syntax error carries the line that failed to parse, which could be text given to a parser.
        if isinstance(syntax := stack.get("syntax_error"), dict):
            syntax["line"], syntax["msg"] = "", ""
        # Each member of an exception group is its own list of stacks.
        for member in stack.get("exceptions") or ():
            _blank(member)


def configure(mode: Mode) -> None:
    WRITER.mode = mode
    if mode is Mode.APP:
        # Locals are left out because they could hold dictated text.
        exceptions = ExceptionRenderer(ExceptionDictTransformer(show_locals=False, use_rich=False))
        render: Processor = json_line
        scrubs: list[Processor] = [never_raises(without_messages)]
    else:
        exceptions, render, scrubs = format_exc_info, human, []
    structlog.configure(
        processors=[
            merge_contextvars,
            add_log_level,
            TimeStamper(fmt="iso", utc=True),
            never_raises(exceptions),
            *scrubs,
            render,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(LOG_LEVEL),
        logger_factory=lambda *_args: WRITER,
        cache_logger_on_first_use=False,  # Caching stays off so that a test can configure again.
    )
    sys.excepthook = crashed
    threading.excepthook = crashed_thread
    library_output(mode)


# Configure at import, because structlog's default renderer would write a traceback's locals.
configure(Mode.TERMINAL)


def frames(error: BaseException) -> list[str]:
    """Return where a caught error was raised, as one `file:line in function` per frame, outermost first.

    This gives a caught error a stack in both modes without its message, which could quote text.
    """
    return [
        f"{frame.f_code.co_filename}:{line} in {frame.f_code.co_name}"
        for frame, line in traceback.walk_tb(error.__traceback__)
    ]


def report_error(where: str, error: BaseException) -> None:
    """Log a view's caught error by its type only.

    This avoids `log.exception`, whose message could quote text.
    """
    log.error("ui.error", where=where, error_type=type(error).__name__)


def guarded(where: str, work: Callable[[], object]) -> bool:
    """Run `work` and report an error instead of letting it reach AppKit. Return whether it succeeded."""
    try:
        work()
    except Exception as error:  # A view must outlive a failed callback.
        report_error(where, error)
        return False
    return True
