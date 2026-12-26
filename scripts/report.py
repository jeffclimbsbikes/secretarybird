"""Print a usage report from the dictation records and the app's JSON log, without the dictated text.

Usage: pixi run python scripts/report.py [--data-folder DIR] [--log FILE ...] [--since DATE] [--compare A B]

A dictation is warm when the idle gap since the last press ended is under IDLE_THRESHOLD_S, else cold.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from secretarybird import dbkey, store
from secretarybird.macos import keychain as login_keychain

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

NO_HISTORY = "History: none yet (Secretarybird.app makes it at its first start)."
LOG_FILES = (
    Path("~/Library/Logs/Secretarybird/secretarybird.log").expanduser(),
    Path("~/Library/Logs/Secretarybird/secretarybird.log.1").expanduser(),  # The launcher keeps one rotated copy.
)
DROPPED_KEY = "text"  # The dictated text is dropped as each JSON object is built and is never kept or printed.
UNSTAMPED = "unstamped"  # Version label for a record from before the run stamp.
SHORT_COMMIT = 7
SPAN_ENDS = 2  # A span is a (start, end) pair.

IDLE_THRESHOLD_S = 20.0  # After 20 s of quiet, the model's memory leaves residency.
FLOW_LIMIT_MS = 1000.0  # The service level is the share of release-to-paste times under this.
RING_DELAY_S = 0.5
RING_FLOOR_S = 0.5
RING_STEP_MS = 50.0
LONG_HOLD_MS = 20_000.0
REDICTATION_S = 15.0  # A dictation into the same app this soon after the previous one is a re-dictation.
WORDS_PER = 100

Z_95 = 1.959964
CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_CHUNK = 1_000  # Resample in chunks so a large arm does not need one huge array.
BOOTSTRAP_SEED = 0  # A fixed seed gives the same intervals for the same data.
QUANTILE_METHOD = "inverted_cdf"  # Nearest rank, as in dictation.summary.
P50, P90, P95 = 0.5, 0.9, 0.95

XMR_FACTOR = 2.66  # The limits are the centre +/- this many mean moving ranges.
XMR_RUN = 8  # This many points in a row on one side of the centre flag a shift.
XMR_MIN_POINTS = 2
XMR_LISTED = 5

# Reasons that `dictation` events give for a press that was not a dictation (see dictation.hold).
TAP_REASON = "too short to be a dictation"
CHORD_REASON = "another key was pressed with it"
IGNORED = "ignored"
PASTED = "pasted"
OUTCOMES = ("pasted", "copied", "empty", "failed", "cancelled")
DROPPED_EVENT = "press.dropped"
UI_USES = ("ui.paste_last", "ui.copy_last", "ui.recent_paste")
HISTORY_FIX = "ui.history_fix"
WARM, COLD, ALL = "warm", "cold", "all"


def without_text(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON object hook that drops every `text` key, at any depth."""
    return {key: value for key, value in pairs if key != DROPPED_KEY}


def parse(line: str) -> dict[str, Any] | None:
    try:
        found = json.loads(line, object_pairs_hook=without_text)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def moment(value: object) -> datetime | None:
    """Parse an ISO time as an aware datetime, or return None. A naive time is taken as local time."""
    if not isinstance(value, str):
        return None
    try:
        found = datetime.fromisoformat(value)
    except ValueError:
        return None
    return found if found.tzinfo is not None else found.astimezone()


def numbers(value: object) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    return {str(k): float(v) for k, v in value.items() if isinstance(v, int | float) and not isinstance(v, bool)}


@dataclass(frozen=True)
class Record:
    id: str
    down: datetime  # Time of the key-down, to the second.
    outcome: str
    version: str
    commit: str | None
    app_version: str | None
    app: str  # Bundle id or name, or empty when unknown.
    duration_ms: float  # Length of the audio.
    timings: dict[str, float]
    span_end_ms: float | None  # End of the last span, measured from the key-down.
    words: int | None

    @property
    def end(self) -> datetime:
        if self.span_end_ms is not None:
            return self.down + timedelta(milliseconds=self.span_end_ms)
        t = self.timings
        after = t.get("release_to_paste", t.get("release_to_text", t.get("release_to_captured", 0.0)))
        return self.down + timedelta(milliseconds=self.duration_ms + after)


def string(value: object) -> str | None:
    return str(value) if isinstance(value, str) and value else None


def version_label(version: object) -> tuple[str, str | None, str | None]:
    """Return (label, commit, app version) for a record's version stamp."""
    if not isinstance(version, dict):
        return UNSTAMPED, None, None
    commit, app = string(version.get("commit")), string(version.get("app"))
    if commit is None and app is None:
        return UNSTAMPED, None, None
    label = "no-commit" if commit is None else commit[:SHORT_COMMIT]
    if version.get("dirty") is True:
        label += "-dirty"
    if app is not None:
        label = f"app {app} ({label})"
    return label, commit, app


def to_record(found: dict[str, Any]) -> Record | None:
    """Build a Record from a parsed line, or return None if it has no id or no readable time."""
    down = moment(found.get("time"))
    if down is None or not isinstance(found.get("id"), str):
        return None
    label, commit, app_version = version_label(found.get("version"))
    app = found.get("app")
    app_id = str(app.get("bundle_id") or app.get("name") or "") if isinstance(app, dict) else ""
    spans = found.get("spans_ms")
    pairs = spans.values() if isinstance(spans, dict) else []
    ends = [float(s[-1]) for s in pairs if isinstance(s, list) and len(s) == SPAN_ENDS]
    words, duration = found.get("words"), found.get("duration_ms")
    return Record(
        id=found["id"],
        down=down,
        outcome=str(found.get("outcome") or ""),
        version=label,
        commit=commit,
        app_version=app_version,
        app=app_id,
        duration_ms=float(duration) if isinstance(duration, int | float) and not isinstance(duration, bool) else 0.0,
        timings=numbers(found.get("timings_ms")),
        span_end_ms=max(ends) if ends else None,
        words=words if isinstance(words, int) and not isinstance(words, bool) else None,
    )


@dataclass(frozen=True)
class Event:
    name: str
    at: datetime
    outcome: str = ""
    reason: str = ""
    seconds: float | None = None


def to_event(found: dict[str, Any]) -> Event | None:
    at = moment(found.get("timestamp"))
    if at is None or not isinstance(found.get("event"), str):
        return None
    seconds = found.get("seconds")
    return Event(
        name=found["event"],
        at=at,
        outcome=str(found.get("outcome") or ""),
        reason=str(found.get("reason") or ""),
        seconds=float(seconds) if isinstance(seconds, int | float) and not isinstance(seconds, bool) else None,
    )


@dataclass
class Read:
    records: list[Record] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    bad_records: int = 0
    log_lines: int = 0
    log_skipped: int = 0
    log_files: list[Path] = field(default_factory=list)


def read(records: Iterable[Mapping[str, Any]], log_files: Iterable[Path]) -> Read:
    """Read the records and the log files. A missing log file counts as having no lines."""
    got = Read()
    for kept in records:
        found = parse(json.dumps(kept))  # Pass the record through the same hook so its text is dropped too.
        record = to_record(found) if found is not None else None
        if record is None:
            got.bad_records += 1
        else:
            got.records.append(record)
    for path in log_files:
        if not path.exists():
            continue
        got.log_files.append(path)
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            found = parse(line)
            event = to_event(found) if found is not None else None
            if event is None:
                got.log_skipped += 1
            else:
                got.log_lines += 1
                got.events.append(event)
    got.records.sort(key=lambda r: r.down)
    got.events.sort(key=lambda e: e.at)
    return got


def idle_gaps(records: Sequence[Record], events: Sequence[Event]) -> dict[str, float | None]:
    """Return each record's idle gap in seconds since the last press ended, or None for the first record."""
    ends = sorted([r.end for r in records] + [e.at for e in events if e.name == "dictation"])
    gaps: dict[str, float | None] = {}
    before: datetime | None = None
    i = 0
    for record in records:  # Records and ends are both in time order.
        while i < len(ends) and ends[i] < record.down:
            before = ends[i]
            i += 1
        gaps[record.id] = None if before is None else (record.down - before).total_seconds()
    return gaps


def stratum(gap: float | None) -> str:
    return WARM if gap is not None and gap < IDLE_THRESHOLD_S else COLD


def quantile(values: Sequence[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q, method=QUANTILE_METHOD))


def wilson(hits: int, n: int) -> tuple[float, float]:
    """Return the 95% Wilson score interval."""
    p = hits / n
    centre = (p + Z_95**2 / (2 * n)) / (1 + Z_95**2 / n)
    half = Z_95 * math.sqrt(p * (1 - p) / n + Z_95**2 / (4 * n * n)) / (1 + Z_95**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def share_under(limit: float) -> Callable[[np.ndarray], np.ndarray]:
    """Return a statistic that gives each row's share of values under `limit`."""
    return lambda rows: (rows < limit).mean(axis=1)


def quantile_of(q: float) -> Callable[[np.ndarray], np.ndarray]:
    """Return a statistic that gives each row's q quantile."""
    return lambda rows: np.quantile(rows, q, axis=1, method=QUANTILE_METHOD)


def resampled(
    values: Sequence[float], statistic: Callable[[np.ndarray], np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Compute the statistic over BOOTSTRAP_RESAMPLES resamples with replacement."""
    data = np.asarray(values, dtype=float)
    out = [
        statistic(rng.choice(data, size=(min(BOOTSTRAP_CHUNK, BOOTSTRAP_RESAMPLES - done), len(data))))
        for done in range(0, BOOTSTRAP_RESAMPLES, BOOTSTRAP_CHUNK)
    ]
    return np.concatenate(out)


def interval(samples: np.ndarray) -> tuple[float, float]:
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return float(low), float(high)


def bootstrap(values: Sequence[float], statistic: Callable[[np.ndarray], np.ndarray]) -> tuple[float, float]:
    return interval(resampled(values, statistic, np.random.default_rng(BOOTSTRAP_SEED)))


def bootstrap_difference(
    a: Sequence[float], b: Sequence[float], statistic: Callable[[np.ndarray], np.ndarray]
) -> tuple[float, float]:
    """Return the interval of statistic(B) - statistic(A), resampling each arm on its own."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return interval(resampled(b, statistic, rng) - resampled(a, statistic, rng))


@dataclass(frozen=True)
class Chart:
    """XmR chart computed on log milliseconds, with the limits converted back to milliseconds."""

    centre_ms: float
    lower_ms: float
    upper_ms: float
    outside: list[str]  # Ids of the points outside the limits.
    runs: int  # Number of runs of XMR_RUN points on one side of the centre.


def xmr(points: Sequence[tuple[str, float]]) -> Chart | None:
    """Build the chart for (id, ms) points in time order, or return None if there are too few."""
    if len(points) < XMR_MIN_POINTS:
        return None
    x = np.log(np.asarray([max(ms, 1.0) for _, ms in points]))  # Count 0 ms as 1 ms so the log is defined.
    centre = float(x.mean())
    spread = XMR_FACTOR * float(np.abs(np.diff(x)).mean())
    lower, upper = centre - spread, centre + spread
    outside = [pid for (pid, _), v in zip(points, x, strict=True) if v < lower or v > upper]
    runs, length, side = 0, 0, 0.0
    for now in np.sign(x - centre).tolist():  # A point on the centre ends a run.
        length = length + 1 if now == side else 1
        side = now
        if now != 0 and length == XMR_RUN:
            runs += 1
    return Chart(math.exp(centre), math.exp(lower), math.exp(upper), outside, runs)


def suggested_ring_delay(warm_p90_ms: float) -> float:
    """Round the warm p90 up to RING_STEP_MS and return it in seconds, but at least RING_FLOOR_S."""
    return max(RING_FLOOR_S, math.ceil(warm_p90_ms / RING_STEP_MS) * RING_STEP_MS / 1000)


def day(value: str) -> date | None:
    return date.fromisoformat(value) if value else None


def selector(token: str) -> Callable[[Record], bool]:
    """Return the filter for a --compare arm.

    An arm is `START..END` (inclusive, either end open), `unstamped`, a commit prefix or an app version.
    """
    if ".." in token:
        start, end = (day(part) for part in token.split("..", 1))
        return lambda r: (start is None or r.down.date() >= start) and (end is None or r.down.date() <= end)
    if token == UNSTAMPED:
        return lambda r: r.version == UNSTAMPED
    return lambda r: (r.commit is not None and r.commit.startswith(token)) or r.app_version == token


def since_time(value: str) -> datetime:
    """Parse --since, which is a date (counted from its local midnight) or a time."""
    found = moment(value if "T" in value else f"{value}T00:00:00")
    if found is None:
        raise argparse.ArgumentTypeError(f"not an ISO date or time: {value!r}")
    return found


def ms(value: float) -> str:
    return f"{value:.0f} ms"


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def paste_times(records: Iterable[Record]) -> list[tuple[str, float]]:
    """Return (id, release to paste) for each pasted dictation that has the timing."""
    return [
        (r.id, r.timings["release_to_paste"])
        for r in records
        if r.outcome == PASTED and "release_to_paste" in r.timings
    ]


def latency_line(name: str, values: Sequence[float]) -> str:
    n = len(values)
    if not n:
        return f"  {name:<5} n 0"
    hits = sum(v < FLOW_LIMIT_MS for v in values)
    low, high = wilson(hits, n)
    p50, p90 = quantile(values, P50), quantile(values, P90)
    p50_ci, p90_ci = bootstrap(values, quantile_of(P50)), bootstrap(values, quantile_of(P90))
    ring = sum(v > RING_DELAY_S * 1000 for v in values) / n
    return (
        f"  {name:<5} n {n:>4}  under 1 s {pct(hits / n)} [{pct(low)}, {pct(high)}]"
        f"  p50 {ms(p50)} [{p50_ci[0]:.0f}, {p50_ci[1]:.0f}]  p90 {ms(p90)} [{p90_ci[0]:.0f}, {p90_ci[1]:.0f}]"
        f"  ring {pct(ring)}"
    )


def by_stratum(times: Sequence[tuple[str, float]], gaps: dict[str, float | None]) -> dict[str, list[tuple[str, float]]]:
    split: dict[str, list[tuple[str, float]]] = {WARM: [], COLD: [], ALL: list(times)}
    for pid, value in times:
        split[stratum(gaps[pid])].append((pid, value))
    return split


def latency_section(split: dict[str, list[tuple[str, float]]]) -> list[str]:
    lines = [
        (
            f"Release to paste, pasted dictations (warm: under {IDLE_THRESHOLD_S:g} s idle before the key-down;"
            f" ring: over {RING_DELAY_S:g} s; 95% Wilson and {BOOTSTRAP_RESAMPLES:,}-resample bootstrap intervals)"
        )
    ]
    lines += [latency_line(name, [v for _, v in split[name]]) for name in (WARM, COLD, ALL)]
    warm = [v for _, v in split[WARM]]
    if warm:
        p90 = quantile(warm, P90)
        lines.append(
            f"Suggested RING_DELAY_S: {suggested_ring_delay(p90):.2f} s (warm p90 {ms(p90)},"
            f" rounded up to {RING_STEP_MS:g} ms, floor {RING_FLOOR_S:g} s)"
        )
    else:
        lines.append(f"Suggested RING_DELAY_S: no warm dictations yet; keep {RING_FLOOR_S:g} s")
    return lines


def other_latencies(records: Sequence[Record]) -> list[str]:
    lines = ["Other latencies"]
    for timing, q in (("release_to_drawn", P95), ("down_to_drawn", P90), ("down_to_first_frame", P90)):
        values = [r.timings[timing] for r in records if timing in r.timings]
        shown = f"p{100 * q:.0f} {ms(quantile(values, q))}" if values else "not recorded"
        lines.append(f"  {timing:<24} n {len(values):>4}  {shown}")
    return lines


def outcome_section(records: Sequence[Record]) -> list[str]:
    counts = Counter(r.outcome for r in records)
    n = len(records)
    named = ", ".join(f"{name} {counts[name]}" for name in OUTCOMES)
    others = ", ".join(f"{name or 'none'} {c}" for name, c in sorted(counts.items()) if name not in OUTCOMES)
    rate = f"{100 * (n - counts[PASTED]) / n:.1f}" if n else "none"
    return [f"Outcomes: {named}{'; ' + others if others else ''}; not pasted per 100 dictations {rate}"]


def corrections_section(records: Sequence[Record], events: Sequence[Event]) -> list[str]:
    redictations = sum(
        1
        for before, record in itertools.pairwise(records)
        if record.app and record.app == before.app and (record.down - before.end).total_seconds() <= REDICTATION_S
    )
    fixes = [e for e in events if e.name == HISTORY_FIX]
    worded = [r.words for r in records if r.words is not None]
    if worded and sum(worded):
        rate = f"{WORDS_PER * (redictations + len(fixes)) / sum(worded):.2f} per {WORDS_PER} words"
    else:
        rate = "no word counts in the records yet"
    seconds = [e.seconds for e in fixes if e.seconds is not None]
    fix_time = f"; fix time p50 {quantile(seconds, P50):.1f} s" if seconds else ""
    return [
        (
            f"Corrections: {rate} (re-dictations {redictations}, same app within {REDICTATION_S:g} s;"
            f" history fixes {len(fixes)}{fix_time}; words {sum(worded) if worded else 'not recorded'})"
        )
    ]


def uses_section(events: Sequence[Event]) -> list[str]:
    counts = Counter(e.name for e in events)
    return ["UI uses: " + ", ".join(f"{name.removeprefix('ui.')} {counts[name]}" for name in UI_USES)]


def week(at: datetime) -> str:
    year, number, _ = at.astimezone().isocalendar()
    return f"{year}-W{number:02d}"


def weekly_section(records: Sequence[Record], events: Sequence[Event]) -> list[str]:
    rows: dict[str, Counter[str]] = {}
    for r in records:
        row = rows.setdefault(week(r.down), Counter())
        row["dictations"] += 1
        row["long holds"] += r.duration_ms > LONG_HOLD_MS
    for e in events:
        is_tap = e.name == "dictation" and e.outcome == IGNORED and e.reason.startswith(TAP_REASON)
        is_chord = e.name == "dictation" and e.outcome == IGNORED and e.reason.startswith(CHORD_REASON)
        is_dropped = e.name == DROPPED_EVENT
        if is_tap or is_chord or is_dropped:
            row = rows.setdefault(week(e.at), Counter())
            row["taps"] += is_tap
            row["chords"] += is_chord
            row["dropped"] += is_dropped
    columns = ("dictations", "long holds", "taps", "chords", "dropped")
    lines = [f"Weekly (long holds over {LONG_HOLD_MS / 1000:g} s)", "  week     " + "  ".join(columns)]
    lines += [f"  {name}  " + "  ".join(f"{row[c]:>{len(c)}}" for c in columns) for name, row in sorted(rows.items())]
    return lines


def chart_section(split: dict[str, list[tuple[str, float]]]) -> list[str]:
    lines = [f"Control chart, release to paste on log ms (XmR; runs of {XMR_RUN} on one side flag a shift)"]
    for name in (WARM, COLD):
        chart = xmr(split[name])
        if chart is None:
            lines.append(f"  {name:<5} too few points")
            continue
        listed = ", ".join(chart.outside[-XMR_LISTED:])
        lines.append(
            f"  {name:<5} centre {ms(chart.centre_ms)}, limits {ms(chart.lower_ms)} to {ms(chart.upper_ms)};"
            f" outside {len(chart.outside)}{' (latest ' + listed + ')' if listed else ''}; runs {chart.runs}"
        )
    return lines


def difference_line(name: str, a: Sequence[float], b: Sequence[float]) -> list[str]:
    if not a or not b:
        return [f"  {name:<5} n A {len(a)}, B {len(b)}: too few to compare"]
    lines = [f"  {name:<5} n A {len(a)}, B {len(b)}"]
    for label, statistic, scale, unit in (
        ("under 1 s", share_under(FLOW_LIMIT_MS), 100, " points"),
        ("p50", quantile_of(P50), 1, " ms"),
        ("p90", quantile_of(P90), 1, " ms"),
    ):
        value_a, value_b = (float(statistic(np.asarray(arm, dtype=float).reshape(1, -1))[0]) for arm in (a, b))
        low, high = bootstrap_difference(a, b, statistic)
        lines.append(
            f"    {label:<9} A {value_a * scale:.1f}, B {value_b * scale:.1f}, B - A {(value_b - value_a) * scale:+.1f}"
            f"{unit} [{low * scale:+.1f}, {high * scale:+.1f}]"
        )
    return lines


def compare_section(records: Sequence[Record], gaps: dict[str, float | None], arms: tuple[str, str]) -> list[str]:
    picked = [[r for r in records if selector(token)(r)] for token in arms]
    splits = [by_stratum(paste_times(chosen), gaps) for chosen in picked]
    lines = [f"Compare A = {arms[0]} ({len(picked[0])} records) with B = {arms[1]} ({len(picked[1])} records)"]
    for name in (WARM, COLD, ALL):
        lines += difference_line(name, [v for _, v in splits[0][name]], [v for _, v in splits[1][name]])
    return lines


def report(got: Read, since: datetime | None = None, compare: tuple[str, str] | None = None) -> str:
    """Return every section as text. The strata come from all records, before the --since cut."""
    gaps = idle_gaps(got.records, got.events)
    records = [r for r in got.records if since is None or r.down >= since]
    events = [e for e in got.events if since is None or e.at >= since]
    versions = Counter(r.version for r in records)
    split = by_stratum(paste_times(records), gaps)
    lines = [
        (
            f"Records: {len(records)} in the window ({len(got.records)} read, {got.bad_records} unreadable)"
            f"{'; since ' + since.isoformat() if since else ''}"
        ),
        (
            f"Log: {len(events)} events in the window ({got.log_lines} JSON lines read, {got.log_skipped} other lines"
            f" skipped) from {', '.join(str(p) for p in got.log_files) or 'no log file'}"
        ),
        "Versions: " + (", ".join(f"{name} {n}" for name, n in versions.most_common()) or "none"),
        "",
        *latency_section(split),
        "",
        *other_latencies(records),
        "",
        *outcome_section(records),
        *corrections_section(records, events),
        *uses_section(events),
        "",
        *weekly_section(records, events),
        "",
        *chart_section(split),
    ]
    if compare is not None:
        lines += ["", *compare_section(got.records, gaps, compare)]
    return "\n".join(lines)


def history(folder: Path, keychain: dbkey.Keychain) -> list[dict[str, Any]] | str:
    """Read the history records read-only and without the text.

    Return a str with the reason instead if they cannot be read.
    """
    if not store.db_path(folder).exists():
        return []
    started = dbkey.start(folder, keychain, app=False)
    if started.outcome is not dbkey.Outcome.OPEN or started.key is None:
        return started.reason
    db = store.connect(folder, started.key, write=False)
    try:
        return store.records(db, text=False)
    finally:
        db.close()


def main(argv: Sequence[str] | None = None, keychain: dbkey.Keychain = login_keychain) -> int:
    parser = argparse.ArgumentParser(
        description="Print the usage metrics from the records and the log; never the text."
    )
    parser.add_argument("--data-folder", type=Path, default=store.DATA_FOLDER, help="the folder with the history")
    parser.add_argument(
        "--log", type=Path, action="append", help="a JSON log file (repeat for more); default the app's"
    )
    parser.add_argument("--since", type=since_time, help="only records and events from this ISO date or time on")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("A", "B"),
        help="compare two arms: a commit prefix, an app version, 'unstamped', or a date window START..END",
    )
    args = parser.parse_args(argv)
    folder = args.data_folder.expanduser()
    records = history(folder, keychain)
    if isinstance(records, str):
        print(f"report.py: {records}", file=sys.stderr)
        return 1
    got = read(records, args.log or LOG_FILES)
    if not store.db_path(folder).exists():
        print(NO_HISTORY)
    print(report(got, args.since, tuple(args.compare) if args.compare else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
