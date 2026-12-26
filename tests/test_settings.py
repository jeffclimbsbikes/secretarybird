from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args, get_origin

import pytest

from secretarybird import settings, tomlfile
from secretarybird.settings import Settings, SettingsError, load, parse
from tools import settings_schema

if TYPE_CHECKING:
    from collections.abc import Callable

DOCS = Path(__file__).resolve().parents[1] / "docs" / "SETTINGS.md"


@pytest.fixture(autouse=True)
def _no_default_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "DEFAULT_FILE", tmp_path / "absent.toml")


def test_the_file_over_the_defaults(tmp_path: Path) -> None:
    file = tmp_path / "settings.toml"
    file.write_text('dictation_key = "right_command"\nrelease_tail_s = 0.5\n')
    assert load(file) == Settings(dictation_key="right_command", release_tail_s=0.5)


def test_a_file_that_is_not_utf8_is_a_settings_error_that_quotes_none_of_it(tmp_path: Path) -> None:
    file = tmp_path / "settings.toml"
    file.write_bytes(b"# caf\xe9\npill = false\n")
    with pytest.raises(SettingsError) as raised:
        load(file)
    assert str(raised.value) == f"{file}: not UTF-8 text"
    assert raised.value.__context__ is None or raised.value.__suppress_context__


def test_media_is_left_alone_unless_asked_and_only_through_the_speakers() -> None:
    assert (Settings().pause_media, Settings().pause_media_when) == ("off", "speakers")
    chosen = parse('pause_media = "pause"\npause_media_when = "always"')
    assert (chosen.pause_media, chosen.pause_media_when) == ("pause", "always")


def test_another_key_in_a_hold_keeps_recording_and_pastes_unless_asked() -> None:
    assert Settings().stray_keys == "paste"
    assert parse('stray_keys = "copy"').stray_keys == "copy"


def test_the_data_folder_is_no_setting(tmp_path: Path) -> None:
    file = tmp_path / "settings.toml"
    file.write_text('data_folder = "~/elsewhere"\n')
    with pytest.raises(SettingsError, match="data_folder"):
        load(file)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('trigger = "terminal"', "unknown setting trigger"),
        ('dictation_key = "caps_lock"', "dictation_key: must be one of 'fn'"),
        ('precision = "float16"', "precision"),
        ('precision = "int2"', "precision"),
        ('release_tail_s = "0.4"', "release_tail_s: must be a number"),
        ("release_tail_s = true", "release_tail_s: must be a number"),
        ("max_recording_s = 0", "between 1 and 3600 seconds"),
        ("max_recording_s = nan", "max_recording_s: must be a finite number"),
        ("typing_wpm = 900", "typing_wpm: must be between 5 and 250 words per minute"),
        ('pause_media = "loud"', "pause_media: must be one of 'off'"),
        ("pause_media = true", "pause_media: must be one of 'off'"),
        ('pause_media_when = "sometimes"', "pause_media_when: must be one of 'speakers'"),
        ('stray_keys = "drop"', "stray_keys: must be one of 'paste'"),
        ('pill = "no"', "pill: must be true or false"),
        ("pill = 1", "pill: must be true or false"),
        ("microphone = 3", "microphone: must be a string"),
        (
            'dictation_key = "caps_lock"\ntyping_wpm = "40"',
            "dictation_key: must be one of .*; typing_wpm: must be a number",
        ),
    ],
)
def test_a_bad_setting_is_refused_with_its_name(text: str, message: str) -> None:
    with pytest.raises(SettingsError, match=message):
        parse(text)


@pytest.mark.parametrize(
    "text",
    [
        'microphone = ["Alex’s AirPods"]',  # noqa: RUF001
        'microphone = 7\npill = 8\ndictation_key = "Alex’s AirPods"',  # noqa: RUF001
        'Alex = "Alex’s AirPods"',  # noqa: RUF001
    ],
)
def test_no_error_shows_a_value(text: str) -> None:
    with pytest.raises(SettingsError) as raised:
        parse(text)
    assert "Alex’s" not in str(raised.value)  # noqa: RUF001
    assert "AirPods" not in str(raised.value)
    assert raised.value.__context__ is None  # No ValidationError is chained, because it would hold the values.


def test_the_pill_is_on_and_recent_previews_off_unless_the_file_turns_them_over(tmp_path: Path) -> None:
    file = tmp_path / "settings.toml"
    file.write_text("pill = false\nmenu_previews = true\n")
    assert load(settings.DEFAULT_FILE).pill
    assert not load(settings.DEFAULT_FILE).menu_previews
    assert not load(file).pill
    assert load(file).menu_previews


def test_parse_is_the_files_loader_without_the_default_file() -> None:
    assert parse('dictation_key = "fn"\npill = false\n') == Settings(dictation_key="fn", pill=False)
    assert parse("") == Settings()
    with pytest.raises(SettingsError, match="not TOML"):
        parse("dictation_key = \n")
    with pytest.raises(SettingsError, match="unknown setting colour"):
        parse('colour = "red"\n')


def saved(file: Path, changes: dict[str, object]) -> tuple[settings.SettingsFile, list[object]]:
    """Save `changes` through the real writer and run its answers."""
    answers: list[Callable[[], None]] = []
    writer = tomlfile.Writer(answers.append)
    store = settings.SettingsFile(file, writer.submit)
    results: list[object] = []
    store.save(changes, results.append, {"typing_wpm": 0})
    writer.close()
    for answer in answers:
        answer()
    return store, results


def test_a_save_through_the_real_writer_reaches_the_file_and_the_live_value(tmp_path: Path) -> None:
    file = tmp_path / "settings.toml"
    file.write_text("# mine\npill = true\n")
    store, results = saved(file, {"typing_wpm": 55.0, "pill": False, "microphone": "Mic #2"})
    assert results == [tomlfile.Outcome.WRITTEN]
    assert store.current() == load(file) == Settings(typing_wpm=55.0, pill=False, microphone="Mic #2")
    assert file.read_text().startswith("# mine\n")


def test_a_bad_save_never_reaches_the_file_or_the_live_value(tmp_path: Path) -> None:
    file = tmp_path / "settings.toml"
    file.write_text("pill = true\n")
    store, results = saved(file, {"typing_wpm": 900.0})
    assert isinstance(results[0], tomlfile.TomlFileError)
    assert store.current() == Settings()
    assert file.read_text() == "pill = true\n"


def test_no_copy_of_the_settings_skips_validation() -> None:
    src = Path(settings.__file__).parent
    assert not [p for p in src.rglob("*.py") if "model_copy(update=" in p.read_text(encoding="utf-8")]


def test_the_committed_schema_is_the_models() -> None:
    assert settings_schema.FILE.read_text(encoding="utf-8") == settings_schema.text(), "run: pixi run schema"


def toml(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:g}"
    return json.dumps(value)


def values(name: str) -> str:
    annotation = Settings.model_fields[name].annotation
    if get_origin(annotation) is Literal:
        return ", ".join(f"`{toml(choice)}`" for choice in get_args(annotation))
    if annotation is bool:
        return "`true` or `false`"
    if annotation is str:
        return "text"
    low, high = settings.bounds(name)
    return f"{low:g} to {high:g}"


def test_the_settings_table_in_the_docs_is_the_models() -> None:
    expected = [
        f"| `{name}` | `{toml(field.default)}` | {values(name)} | {field.description} |"
        for name, field in Settings.model_fields.items()
    ]
    rows = [line for line in DOCS.read_text(encoding="utf-8").splitlines() if line.startswith("| `")]
    missing = [row for row in expected if row not in rows]
    assert not missing, "add or fix these rows in docs/SETTINGS.md:\n" + "\n".join(missing)
    assert rows == expected, "docs/SETTINGS.md: keep one row per setting, in the model's order"
