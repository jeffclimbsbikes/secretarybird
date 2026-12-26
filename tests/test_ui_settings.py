from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import AppKit
import pytest
import Quartz

from secretarybird import engine, keys, settings, store, tomlfile
from secretarybird.audio_devices import Device
from secretarybird.macos import runloop
from secretarybird.macos.login_item import Result, Status, Switch
from secretarybird.sounds import Cue
from secretarybird.ui import settings as ui_settings
from secretarybird.ui import shell as ui_window
from secretarybird.ui.settings import (
    LOGIN,
    Devices,
    Parts,
    SettingsModel,
    SettingsPage,
)
from secretarybird.ui.shell import SETTINGS, Actions, Shell
from tests import support

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


_files = support.only_tmp_files
SCREEN_S = 0.5
WAIT_S = 5.0  # A real writer's answer arrives well within this time.

HAND_WRITTEN = """\
# My settings: comments and order stay.
dictation_key = "right_option"   # the key
release_tail_s = 0.3

pill = true
"""
APOSTROPHE_NAME = "Alex\u2019s AirPods Pro"  # A curly apostrophe, as device names have.
BUILT_IN = Device("BuiltInMicrophoneDevice", "MacBook Pro Microphone", "bltn", 1)
AIRPODS = Device("airpods-uid", APOSTROPHE_NAME, "blue", 1)
DEVICES = Devices((BUILT_IN, AIRPODS), BUILT_IN.uid)


@dataclass
class StandInLogin:
    value: Status = Status.NOT_FOUND
    fail: bool = False
    approval: bool = False
    calls: list[str] = field(default_factory=list)

    def status(self) -> Status:
        return self.value

    def turn_on(self) -> Result:
        self.calls.append("on")
        if self.fail:
            return Result(self.value, "SMAppServiceErrorDomain", 1)
        self.value = Status.REQUIRES_APPROVAL if self.approval else Status.ENABLED
        return Result(self.value)

    def turn_off(self) -> Result:
        self.calls.append("off")
        self.value = Status.NOT_REGISTERED
        return Result(self.value)


@dataclass
class StandInKeys:
    handler: Callable[[int, int], None] | None = None
    starts: int = 0

    def start(self, handler: Callable[[int, int], None]) -> None:
        self.handler, self.starts = handler, self.starts + 1

    def stop(self) -> None:
        self.handler = None

    def press(self, name: keys.Modifier, *, down: bool = True) -> None:
        key = keys.DICTATION_KEYS[name]
        assert self.handler is not None
        self.handler(key.keycode, (key.mask | key.poll_mask) if down else 0)


@dataclass
class StandInPlayer:
    played: list[Cue] = field(default_factory=list)
    fail: bool = False

    def play(self, cue: Cue) -> None:
        if self.fail:
            raise OSError("SENTINEL")
        self.played.append(cue)


@dataclass
class Stand:
    model: SettingsModel
    writer: support.QueueWriter
    login: StandInLogin
    keys: StandInKeys
    player: StandInPlayer
    log: support.Logged
    settings_file: Path
    revealed: list[Path]
    opened: list[str]
    live: settings.Live[settings.Settings]
    page_shown: settings.Live[bool]
    asked: list[str] = field(default_factory=list)  # One entry per ask for System Audio Recording.

    def settle(self) -> None:
        self.writer.run()

    def text(self) -> str:
        return self.settings_file.read_text(encoding="utf-8")


def sync_worker(job: Callable[[], object], done: Callable[[object], None]) -> None:
    try:
        result = job()
    except Exception as error:  # Pass the exception on, as the real worker does.
        result = error
    done(result)


def stand(
    tmp_path: Path,
    text: str | None = HAND_WRITTEN,
    running: settings.Settings | None = None,
    devices: Devices = DEVICES,
    login: StandInLogin | None = None,
) -> Stand:
    folder = tmp_path / "config"
    folder.mkdir(exist_ok=True)
    settings_file = folder / "settings.toml"
    if text is not None:
        settings_file.write_text(text, encoding="utf-8")
    writer, keys_in, player, log = support.QueueWriter(), StandInKeys(), StandInPlayer(), support.Logged()
    revealed: list[Path] = []
    opened: list[str] = []
    store, page_shown = settings.SettingsFile(settings_file, writer.submit), settings.Live(False)
    store.launched = running or settings.parse(text or "")
    login = login or StandInLogin()
    asked: list[str] = []
    parts = Parts(
        ask_system_audio=lambda: asked.append("system audio"),
        settings=store,
        login=login,
        worker=sync_worker,
        player=player,
        keys=keys_in,
        devices=lambda: devices,
        reveal=lambda path: revealed.append(path) or True,
        open_url=lambda url: opened.append(url) or True,
        page_shown=page_shown,
    )
    model = SettingsModel(parts)
    return Stand(
        model, writer, login, keys_in, player, log, settings_file, revealed, opened, store.live, page_shown, asked
    )


def shown(tmp_path: Path, **kwargs: Any) -> Stand:
    s = stand(tmp_path, **kwargs)
    s.model.shown()
    s.settle()
    return s


def test_showing_reads_the_file_the_devices_and_the_login_item(tmp_path: Path) -> None:
    s = stand(tmp_path)
    s.model.shown()
    assert s.model.files is None  # The read waits on the writer's worker, behind any write.
    assert not s.model.enabled("dictation_key")
    s.settle()
    assert s.model.file_settings == settings.parse(HAND_WRITTEN)
    assert s.model.devices == DEVICES
    assert s.model.login == Switch(on=False, needs_approval=False)
    assert s.model.enabled("dictation_key")
    assert s.model.problem() == ""


def test_a_missing_file_is_the_defaults_and_nothing_is_created_by_reading(tmp_path: Path) -> None:
    s = shown(tmp_path, text=None)
    assert s.model.file_settings == settings.Settings()
    assert not s.settings_file.exists()


@pytest.mark.parametrize(
    "text",
    ["dictation_key = 'caps_lock'\n", "this is not toml\n", "volume = 3\n"],
    ids=["bad value", "not toml", "unknown"],
)
def test_a_settings_file_that_does_not_load_turns_its_controls_off_and_is_never_written(
    tmp_path: Path, text: str
) -> None:
    s = shown(tmp_path, text=text, running=settings.Settings())
    before = s.settings_file.read_bytes()
    assert s.model.file_settings is None
    assert "cannot be used, so it is not changed" in s.model.problem()
    for name in ui_settings.SETTINGS_EDITED:
        assert not s.model.enabled(name)
    s.model.set_setting("pill", False)
    s.model.choose_key("fn")
    s.keys.press("fn")
    s.settle()
    assert s.settings_file.read_bytes() == before
    assert not s.model.enabled("sounds")  # The app settings are in the same file, so they wait for it too.
    assert s.model.enabled(LOGIN)


def test_the_live_values_follow_the_file(tmp_path: Path) -> None:
    s = shown(tmp_path, text=HAND_WRITTEN + "sounds = true\n")
    assert s.live.get().sounds is True


def test_the_typing_speed_is_written_live_with_no_relaunch(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_setting("typing_wpm", 55.0)
    s.settle()
    assert settings.parse(s.text()).typing_wpm == 55.0
    assert s.live.get().typing_wpm == 55.0
    assert not s.model.after_relaunch("typing_wpm")
    s.model.set_setting("typing_wpm", 9999.0)
    s.settle()
    assert settings.parse(s.text()).typing_wpm == settings.bounds("typing_wpm")[1] == 250.0
    with pytest.raises(settings.SettingsError, match="typing_wpm"):
        settings.parse("typing_wpm = 0\n")


def test_choosing_a_key_writes_nothing_until_it_is_seen_held(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.choose_key("fn")
    s.settle()
    assert s.text() == HAND_WRITTEN
    assert s.model.key_prompt() == ui_settings.PRESS_TO_CONFIRM
    assert s.model.fn_line() == ui_settings.FN_LINE
    s.keys.press("right_option")  # Pressing the old key needs no confirmation.
    s.keys.press("left_option")
    s.settle()
    assert s.text() == HAND_WRITTEN
    s.keys.press("fn")
    assert s.model.held
    assert not s.model.enabled("dictation_key")  # Disabled until the write answers.
    s.settle()
    assert 'dictation_key = "fn"   # the key\n' in s.text()
    assert s.text().startswith("# My settings: comments and order stay.\n")
    assert s.model.candidate is None
    assert s.model.after_relaunch("dictation_key")
    assert ("info", "ui.settings_changed", {"setting": "dictation_key", "value": "fn"}) in s.log.lines


def test_the_keycap_lights_while_held_and_goes_out_on_release(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.keys.press("right_option")
    assert s.model.held
    s.keys.press("right_option", down=False)
    assert not s.model.held
    s.settle()
    assert s.text() == HAND_WRITTEN  # Trying the current key writes nothing.


def test_another_modifier_while_held_keeps_it_held_until_its_side_blind_flag_clears(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.keys.press("right_option")
    shift = keys.DICTATION_KEYS["left_shift"]
    option = keys.DICTATION_KEYS["right_option"]
    assert s.keys.handler is not None
    s.keys.handler(shift.keycode, shift.mask | shift.poll_mask | option.mask | option.poll_mask)
    assert s.model.held
    s.keys.handler(shift.keycode, 0)
    assert not s.model.held


def test_choosing_the_files_key_again_drops_the_unconfirmed_choice(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.choose_key("fn")
    s.model.choose_key("right_option")
    assert s.model.candidate is None
    assert s.model.key_prompt() == ui_settings.PRESS_TO_TRY


def test_hiding_the_page_drops_an_unconfirmed_key_and_stops_the_test(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.choose_key("fn")
    s.model.hidden()
    assert s.model.candidate is None
    assert s.keys.handler is None
    s.settle()
    assert s.text() == HAND_WRITTEN


def test_an_unknown_key_is_refused() -> None:
    with pytest.raises(ValueError, match="no key named caps_lock"):
        SettingsModel.choose_key(SettingsModel.__new__(SettingsModel), "caps_lock")


def test_the_settings_page_shown_flag_is_set_while_it_shows(tmp_path: Path) -> None:
    s = stand(tmp_path)
    assert s.page_shown.get() is False
    s.model.shown()
    assert s.page_shown.get() is True
    s.model.hidden()
    assert s.page_shown.get() is False


def test_a_stepper_value_is_written_with_its_decimals_and_comments_stay(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_setting("release_tail_s", 0.1 + 0.05)  # A 0.05 stepper gives 0.15000000000000002.
    s.settle()
    assert "release_tail_s = 0.15\n" in s.text()
    assert s.model.after_relaunch("release_tail_s")
    assert s.model.pending() == ["release_tail_s"]
    assert ("info", "ui.settings_changed", {"setting": "release_tail_s", "value": 0.15}) in s.log.lines


def test_a_stepper_value_is_kept_in_the_files_range(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_setting("max_recording_s", 99999.0)
    s.settle()
    s.model.set_setting("mic_start_warning_s", -3.0)
    s.settle()
    loaded = settings.parse(s.text())
    assert loaded.max_recording_s == ui_settings.LONGEST.maximum
    assert loaded.mic_start_warning_s == 0.0


def test_the_pill_and_the_precision_are_written_and_wait_for_a_relaunch(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_setting("pill", False)
    s.settle()
    s.model.set_setting("precision", "bfloat16")
    s.settle()
    loaded = settings.parse(s.text())
    assert (loaded.pill, loaded.precision) == (False, "bfloat16")
    assert s.model.pending() == ["precision", "pill"]
    assert ui_settings.pending_line(s.model.pending()) == (
        "The precision and the pill apply after a relaunch (it reloads the model)."
    )


def test_the_same_value_again_writes_nothing(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_setting("pill", True)
    s.model.set_sounds(on=False)
    assert s.writer.jobs == []


def test_the_page_edits_no_restore_delay_and_refuses_a_name_it_does_not_edit(tmp_path: Path) -> None:
    s = shown(tmp_path)
    assert "restore_delay_s" not in ui_settings.SETTINGS_EDITED
    assert "restore_delay_s" not in {stepper.name for stepper in ui_settings.STEPPERS}
    for name in ("restore_delay_s", "data_folder", "key"):
        with pytest.raises(ValueError, match="does not edit"):
            s.model.set_setting(name, 0.5)


def test_a_hand_edited_restore_delay_shows_in_the_pending_line(tmp_path: Path) -> None:
    s = shown(tmp_path, running=settings.Settings())
    s.settings_file.write_text(HAND_WRITTEN + "restore_delay_s = 2.0\n", encoding="utf-8")
    s.model.reload()
    s.settle()
    assert s.model.pending() == ["restore_delay_s"]


def test_a_control_stays_disabled_until_its_write_answers(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_setting("pill", False)
    assert not s.model.enabled("pill")
    s.model.set_setting("pill", True)  # A second click while it waits is dropped.
    assert len(s.writer.jobs) == 1
    s.settle()
    assert s.model.enabled("pill")
    assert settings.parse(s.text()).pill is False


def test_a_file_changed_outside_says_reloaded(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.writer.answer = tomlfile.Outcome.RELOADED
    s.model.set_setting("pill", False)
    s.settle()
    assert s.model.message == ui_settings.RELOADED_LINE


def test_a_refused_write_says_why_on_the_page_and_logs_the_type_only(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.writer.answer = tomlfile.TomlFileError(tomlfile.CANNOT_EDIT)
    s.model.set_setting("pill", False)
    s.settle()
    assert s.model.message == tomlfile.CANNOT_EDIT
    assert s.model.enabled("pill")
    assert s.log.lines[-1] == ("error", "ui.error", {"where": "settings.write.pill", "error_type": "TomlFileError"})


def test_a_form_the_line_edit_cannot_handle_is_refused_and_left_byte_for_byte(tmp_path: Path) -> None:
    text = 'dictation_key = """\nright_option"""\n'  # a value over two lines
    s = shown(tmp_path, text=text)
    s.model.choose_key("fn")
    s.keys.press("fn")
    s.settle()
    assert s.text() == text
    assert s.model.message == tomlfile.CANNOT_EDIT
    assert s.model.candidate is None


def test_an_older_checkout_reads_every_file_the_page_writes(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.choose_key("left_command")
    s.keys.press("left_command")
    s.settle()
    for name, value in (("pill", False), ("precision", "bfloat16"), ("max_recording_s", 120.0)):
        s.model.set_setting(name, value)
        s.settle()
    for stepper in ui_settings.STEPPERS:
        s.model.set_setting(stepper.name, stepper.minimum + stepper.step)
        s.settle()
    loaded = settings.load(s.settings_file)  # The loader that every checkout has.
    assert loaded.dictation_key == "left_command"
    assert loaded.release_tail_s == ui_settings.TAIL.step


def test_the_file_written_is_private(tmp_path: Path) -> None:
    s = shown(tmp_path, text=None)
    s.model.set_setting("pill", False)
    s.settle()
    assert s.settings_file.stat().st_mode & 0o777 == 0o600


def test_turning_sounds_on_plays_the_start_cue_once_and_off_plays_nothing(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_sounds(on=True)
    assert s.player.played == []  # The cue plays only once the switch is saved.
    s.settle()
    assert s.player.played == [Cue.START]
    assert settings.parse(s.text()).sounds is True
    assert s.live.get().sounds is True
    s.model.set_sounds(on=False)
    s.settle()
    assert s.player.played == [Cue.START]
    assert s.live.get().sounds is False


def test_a_cue_that_cannot_play_is_logged_by_type_and_the_switch_stays_on(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.player.fail = True
    s.model.set_sounds(on=True)
    s.settle()
    assert settings.parse(s.text()).sounds is True
    assert ("error", "ui.error", {"where": "settings.sounds_cue", "error_type": "OSError"}) in s.log.lines


def test_the_previews_switch_writes_its_one_line(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_previews(on=True)
    s.settle()
    assert settings.parse(s.text()).menu_previews is True
    assert s.text() == HAND_WRITTEN + "menu_previews = true\n"


def test_the_microphone_is_stored_by_uid_with_its_exact_name_kept_apart_and_logged_by_kind(tmp_path: Path) -> None:
    s = shown(tmp_path)
    names: list[str] = []
    s.model.parts = replace(s.model.parts, name_microphone=names.append)
    s.model.choose_microphone(AIRPODS.uid)
    s.settle()
    assert (settings.parse(s.text()).microphone, names) == (AIRPODS.uid, [APOSTROPHE_NAME])
    assert APOSTROPHE_NAME not in s.text()
    assert ("info", "ui.settings_changed", {"setting": "microphone", "value": "bluetooth"}) in s.log.lines
    s.model.choose_microphone("")
    s.settle()
    assert (settings.parse(s.text()).microphone, names) == ("", [APOSTROPHE_NAME, ""])
    assert s.log.lines[-1][2] == {"setting": "microphone", "value": "default"}


def test_the_microphone_list_puts_the_default_first_and_keeps_a_missing_choice(tmp_path: Path) -> None:
    chosen = f'microphone = "{AIRPODS.uid}"\n'
    s = shown(tmp_path, text=HAND_WRITTEN + chosen, devices=Devices((BUILT_IN,), BUILT_IN.uid))
    s.model.parts = replace(s.model.parts, microphone_name=lambda: APOSTROPHE_NAME)
    assert s.model.microphone_choices() == [
        ("System Default (MacBook Pro Microphone)", ""),
        (BUILT_IN.name, BUILT_IN.uid),
        (f"{APOSTROPHE_NAME} (not connected)", AIRPODS.uid),
    ]
    s.model.choose_microphone("no-such-uid")
    assert s.writer.jobs == []


def test_a_device_read_that_fails_leaves_the_system_default_only(tmp_path: Path) -> None:
    def broken() -> Devices:
        raise OSError("SENTINEL")

    s = stand(tmp_path)
    s.model.parts = replace(s.model.parts, devices=broken)
    s.model.shown()
    s.settle()
    assert s.model.microphone_choices() == [("System Default", "")]
    assert ("error", "ui.error", {"where": "settings.devices", "error_type": "OSError"}) in s.log.lines


def test_turning_open_at_login_on_and_off_goes_through_the_login_item(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.set_login(on=True)
    assert s.login.calls == ["on"]
    assert s.model.login == Switch(on=True, needs_approval=False)
    assert ("info", "ui.settings_changed", {"setting": LOGIN, "value": True}) in s.log.lines
    s.model.set_login(on=False)
    assert s.model.login == Switch(on=False, needs_approval=False)
    assert s.text() == HAND_WRITTEN  # Login is not a setting in a file.


def test_a_login_item_waiting_for_approval_shows_its_line_and_the_pane(tmp_path: Path) -> None:
    s = shown(tmp_path, login=StandInLogin(approval=True))
    s.model.set_login(on=True)
    assert s.model.login == Switch(on=False, needs_approval=True)
    assert s.model.login_line == ui_settings.APPROVAL_LINE
    assert s.model.show_login_line_button()
    s.model.open_login_items()
    assert s.opened == ["x-apple.systempreferences:com.apple.LoginItems-Settings.extension"]


def test_a_failed_register_turns_the_switch_back_and_logs_its_code(tmp_path: Path) -> None:
    s = shown(tmp_path, login=StandInLogin(fail=True))
    s.model.set_login(on=True)
    assert s.model.login == Switch(on=False, needs_approval=False)
    assert s.model.login_line.startswith(ui_settings.LOGIN_FAILED_LINE)
    assert ui_settings.LOGIN_FIRST_LINE in s.model.login_line
    assert ("warning", "ui.login_item_failed", {"action": "register", "code": 1}) in s.log.lines


def test_the_login_switch_waits_for_the_status_before_it_can_be_used(tmp_path: Path) -> None:
    s = stand(tmp_path)
    s.model.files = ui_settings.read_files(s.settings_file)
    assert not s.model.enabled(LOGIN)
    s.model.set_login(on=True)
    assert s.login.calls == []


def test_show_in_finder_reveals_the_settings_file_and_the_data_folder(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.reveal_settings()
    s.model.reveal_data_folder()
    assert s.revealed == [s.settings_file, store.DATA_FOLDER]


def test_no_event_carries_a_path_or_a_device_name(tmp_path: Path) -> None:
    s = shown(tmp_path)
    s.model.choose_microphone(AIRPODS.uid)
    s.settle()
    s.writer.answer = tomlfile.TomlFileError(f"{s.settings_file} SENTINEL")
    s.model.set_setting("pill", False)
    s.settle()
    for _, _, logged in s.log.lines:
        for value in logged.values():
            assert isinstance(value, bool | int | float | str)
            assert "SENTINEL" not in str(value)
            assert APOSTROPHE_NAME not in str(value)
            assert str(tmp_path) not in str(value)


def test_every_precision_has_a_name_and_a_size() -> None:
    assert set(ui_settings.PRECISION_CHOICES) == set(engine.PRECISIONS)


def test_the_precision_popup_offers_the_four_precisions_with_their_words(tmp_path: Path) -> None:
    page, _s, shell, _ = built(tmp_path)
    try:
        popup = page.controls["precision"]
        assert [(str(item.title()), str(item.representedObject())) for item in popup.itemArray()] == [
            ("Full · 2.5 GB", "float32"),
            ("Less memory · 1.8 GB", "bfloat16"),
            ("Small · 1.0 GB", "int8"),
            ("Smallest · 0.8 GB, may miss rare words", "int4"),
        ]
    finally:
        shell.close()


def test_the_pause_media_popups_offer_their_words_and_the_second_is_off_while_the_first_is() -> None:
    assert ui_settings.PAUSE_MEDIA_TITLE == "Pause media while dictating"
    assert [title for title, _ in ui_settings.PAUSE_MEDIA_CHOICES] == ["Off", "Pause"]
    assert [title for title, _ in ui_settings.PAUSE_WHEN_CHOICES] == [
        "Only through the Mac's speakers",
        "On any output",
    ]


def test_pause_media_is_written_without_waiting_for_a_relaunch_and_its_second_choice_needs_the_first(
    tmp_path: Path,
) -> None:
    s = shown(tmp_path)
    assert not s.model.enabled("pause_media_when")
    s.model.set_setting("pause_media_when", "always")  # Refused: the page keeps it off while pausing is off.
    s.settle()
    assert settings.parse(s.text()).pause_media_when == "speakers"
    s.model.set_setting("pause_media", "pause")
    s.settle()
    assert s.model.enabled("pause_media_when")
    s.model.set_setting("pause_media_when", "always")
    s.settle()
    loaded = settings.parse(s.text())
    assert (loaded.pause_media, loaded.pause_media_when) == ("pause", "always")
    assert s.model.pending() == []  # The next dictation uses them.
    with pytest.raises(ValueError, match="pause_media"):
        s.model.set_setting("pause_media", "loud")


def test_every_name_the_page_edits_is_a_field_of_its_file() -> None:
    names = set(settings.Settings.model_fields)
    assert set(ui_settings.SETTINGS_EDITED) | set(ui_settings.AFTER_START) <= names


def test_the_pending_line_names_each_setting_once() -> None:
    assert ui_settings.pending_line([]) == ""
    assert ui_settings.pending_line(["dictation_key"]) == "The dictation key applies after a relaunch."
    assert ui_settings.pending_line(["dictation_key", "pill", "precision"]) == (
        "The dictation key, the pill and the precision apply after a relaunch (it reloads the model)."
    )


def test_with_the_real_writer_a_change_is_written_off_the_main_thread_and_answers_on_it(tmp_path: Path) -> None:
    import threading  # Only this test looks at threads.

    answered: list[Callable[[], None]] = []
    writer = tomlfile.Writer(answered.append, name="test-writer")
    s = stand(tmp_path)
    s.model.parts = replace(s.model.parts, settings=settings.SettingsFile(s.settings_file, writer.submit))
    seen: list[str] = []
    real_parse = settings.parse_values

    def parse(text: str) -> dict[str, Any]:
        seen.append(threading.current_thread().name)
        return real_parse(text)

    try:
        s.model.shown()
        deadline = time.monotonic() + WAIT_S
        while s.model.files is None and time.monotonic() < deadline:
            while answered:
                answered.pop(0)()
        writer.submit(lambda: tomlfile.write(s.settings_file, {"pill": False}, parse), lambda _r: None)
        s.model.set_setting("release_tail_s", 0.25)
        while s.model.busy and time.monotonic() < deadline:
            while answered:
                answered.pop(0)()
    finally:
        writer.close()
    assert seen
    assert set(seen) == {"test-writer"}
    assert settings.parse(s.text()).release_tail_s == 0.25  # The value set above.


def stand_in_shell(page_factory: Callable[[Shell], ui_window.Page]) -> tuple[Shell, list[str]]:
    """Return a shell with only this page, and a list that Relaunch and Open Log record into."""
    said: list[str] = []
    actions = Actions(
        relaunch=lambda: said.append("relaunch") or "",
        open_log=lambda: said.append("open log") or "",
        show_log=lambda: said.append("show log") or "",
    )
    return Shell({SETTINGS.name: page_factory}, actions), said


def built(tmp_path: Path, **kwargs: Any) -> tuple[SettingsPage, Stand, Shell, list[str]]:
    s = stand(tmp_path, **kwargs)
    shell, said = stand_in_shell(lambda sh: SettingsPage(s.model, sh))
    shell.prepare(SETTINGS.name)
    s.settle()
    page = shell.page()
    assert isinstance(page, SettingsPage)
    return page, s, shell, said


def test_the_page_builds_offscreen_with_five_visible_controls_and_advanced_folded(tmp_path: Path) -> None:
    page, _s, shell, _ = built(tmp_path)
    try:
        assert page.view() is shell.content_view.subviews()[0]
        visible = ["dictation_key", "microphone", "sounds", LOGIN, "menu_previews"]
        for name in visible:
            assert not page.controls[name].isHiddenOrHasHiddenAncestor(), name
        assert page.advanced.isHidden()
        for name in ("pill", "precision"):
            assert page.controls[name].isHiddenOrHasHiddenAncestor()
        assert "restore_delay_s" not in page.controls
        assert "restore_delay_s" not in page.numbers
        assert page.pending_row.isHidden()
    finally:
        shell.close()


def test_the_page_shows_both_pause_media_popups_and_the_second_is_disabled_while_the_first_is_off(
    tmp_path: Path,
) -> None:
    page, s, shell, _ = built(tmp_path)
    try:
        first, second = page.controls["pause_media"], page.controls["pause_media_when"]
        assert not first.isHiddenOrHasHiddenAncestor()
        assert not second.isHiddenOrHasHiddenAncestor()
        assert [str(item.title()) for item in first.itemArray()] == ["Off", "Pause"]
        assert [str(item.title()) for item in second.itemArray()] == [
            "Only through the Mac's speakers",
            "On any output",
        ]
        assert str(first.titleOfSelectedItem()) == "Off"
        assert first.isEnabled()
        assert not second.isEnabled()
        page.target.pauseMediaChosen_(first)  # The selection is still Off, so nothing is written.
        first.selectItemAtIndex_(1)
        page.target.pauseMediaChosen_(first)
        s.settle()
        assert second.isEnabled()
        assert str(first.titleOfSelectedItem()) == "Pause"
        assert page.lines["pause_media_pending"].stringValue() == ""  # The next dictation uses it.
        second.selectItemAtIndex_(1)
        page.target.pauseWhenChosen_(second)
        s.settle()
        assert settings.parse(s.text()).pause_media_when == "always"
        assert str(second.titleOfSelectedItem()) == "On any output"
    finally:
        shell.close()


def test_a_redraw_keeps_the_microphone_popups_items_until_the_devices_change(tmp_path: Path) -> None:
    page, s, shell, _ = built(tmp_path)
    try:
        popup = page.controls["microphone"]
        before = list(popup.itemArray())
        for _ in range(100):  # A burst of key presses in the key test redraws the page each time.
            s.keys.press("right_option")
            s.keys.press("right_option", down=False)
        assert list(popup.itemArray()) == before  # The same items, so no menu is rebuilt per redraw.
        s.model.devices = Devices((BUILT_IN,), BUILT_IN.uid)
        page.draw()
        assert len(popup.itemArray()) == len(before) - 1
    finally:
        shell.close()


def test_every_control_fits_at_the_minimum_window_with_advanced_open(tmp_path: Path) -> None:
    page, s, shell, _ = built(tmp_path)
    try:
        s.model.toggle_advanced()
        page.draw()
        shell.window.setContentSize_(ui_window.WINDOW_MIN)
        shell.window.contentViewController().splitView().setPosition_ofDividerAtIndex_(ui_window.SIDEBAR_MAX_PT, 0)
        shell.window.contentView().layoutSubtreeIfNeeded()
        column = page.view().documentView()
        width = column.frame().size.width
        for name, control in page.controls.items():
            if control.isHiddenOrHasHiddenAncestor():
                continue
            frame = control.convertRect_toView_(control.bounds(), column)
            assert frame.origin.x >= 0, name
            assert frame.origin.x + frame.size.width <= width + 0.5, name  # Not cut off at the column's edge.
            assert control.intrinsicContentSize().width <= frame.size.width + 1, name
    finally:
        shell.close()


def test_the_shortcuts_group_shows_the_key_and_the_chords_from_the_key_table(tmp_path: Path) -> None:
    s = stand(tmp_path)
    s.model.parts = replace(s.model.parts, unavailable=lambda: frozenset({keys.COPY_LAST.name}))
    shell, _ = stand_in_shell(lambda sh: SettingsPage(s.model, sh))
    shell.prepare(SETTINGS.name)
    s.settle()
    page = shell.page()
    assert isinstance(page, SettingsPage)
    try:
        views = support.views_under(page.view())
        group = next(v for v in views if v.isAccessibilityElement() and v.accessibilityLabel() == "Shortcuts")
        labels = [str(v.accessibilityLabel()) for v in support.views_under(group)]
        caps = [label for label in labels if label.endswith(" key")]
        assert caps == ["Right Option key", "Control Option V key", "Control Option X key"]
        texts = [str(v.stringValue()) for v in support.views_under(group) if v.isKindOfClass_(AppKit.NSTextField)]
        assert [t for t in texts if t in {"⌃⌥V", "⌃⌥X", "Right ⌥"}] == ["Right ⌥", "⌃⌥V", "⌃⌥X"]
        assert page.shortcut_lines[keys.COPY_LAST.name].isHiddenOrHasHiddenAncestor() is False
        assert page.shortcut_lines[keys.PASTE_LAST.name].isHidden()
    finally:
        shell.close()


def test_settings_words_are_the_users_not_the_codes(tmp_path: Path) -> None:
    page, s, shell, _ = built(tmp_path)
    try:
        s.model.toggle_advanced()
        page.draw()
        shown: list[str] = []
        for view in support.views_under(page.view()):
            if view.isKindOfClass_(AppKit.NSPopUpButton):
                shown += [str(item.title()) for item in view.itemArray()]
            elif view.isKindOfClass_(AppKit.NSButton):
                shown.append(str(view.title()))
            elif view.isKindOfClass_(AppKit.NSTextField):
                shown.append(str(view.stringValue()))
        words = " ".join(shown)
        for code in ("float32", "bfloat16", "tail", "Rotate", "Recent Dictations"):
            assert code not in words, code
        for title in ("Keep listening after you let go", "Show Settings File", "Full", "Show text in Paste Recent"):
            assert title in words, title
    finally:
        shell.close()


def test_the_keycap_says_the_keys_words_and_shows_a_tick_and_held_while_it_is_down(tmp_path: Path) -> None:
    page, s, shell, _ = built(tmp_path)
    try:
        assert page.keycap is not None
        assert str(page.keycap.caption.stringValue()) == "Right ⌥"
        assert str(page.keycap.view.accessibilityLabel()) == "Right Option key"
        assert page.lines["tick"].isHidden()
        s.keys.press("right_option")
        assert str(page.keycap.view.accessibilityLabel()) == "Right Option key, held"
        assert not page.lines["tick"].isHidden()
        s.keys.press("right_option", down=False)
        assert str(page.keycap.view.accessibilityLabel()) == "Right Option key"
        assert page.lines["tick"].isHidden()
    finally:
        shell.close()


def test_the_security_box_shows_the_keys_state_and_age_and_its_one_button_acts(tmp_path: Path) -> None:
    s = stand(tmp_path)
    acted: list[str] = []
    confirmed = [False]
    s.model.parts = replace(
        s.model.parts,
        security=ui_settings.Security(
            confirmed=lambda: confirmed[0],
            since=lambda: datetime(2026, 11, 27, 12, tzinfo=UTC),
            show_key=lambda: acted.append("show"),
        ),
    )
    shell, _ = stand_in_shell(lambda sh: SettingsPage(s.model, sh))
    shell.prepare(SETTINGS.name)
    s.settle()
    page = shell.page()
    assert isinstance(page, SettingsPage)
    try:
        assert str(page.lines["key_state"].stringValue()) == ui_settings.NOT_CONFIRMED
        assert not page.lines["key_warning"].isHidden()  # A triangle shows as well as the signal colour.
        assert page.lines["key_warning"].image().accessibilityDescription() == ui_settings.NOT_CONFIRMED
        assert str(page.lines["key_since"].stringValue()) == "27 Nov 2026"
        assert "rotate_key" not in page.controls
        labels = [
            str(v.stringValue()) for v in support.views_under(page.view()) if v.isKindOfClass_(AppKit.NSTextField)
        ]
        assert "Encryption key made" in labels
        page.controls["show_key"].performClick_(None)
        assert acted == ["show"]
        confirmed[0] = True
        s.model.changed()
        assert str(page.lines["key_state"].stringValue()) == ui_settings.SAVED_AND_CONFIRMED
        assert page.lines["key_warning"].isHidden()
    finally:
        shell.close()


def test_show_log_in_finder_is_beside_open_log_and_says_what_to_send_and_no_words(tmp_path: Path) -> None:
    page, _s, shell, said = built(tmp_path)
    try:
        page.controls["show_log"].performClick_(None)
        assert said == ["show log"]
        assert not page.lines["report"].isHiddenOrHasHiddenAncestor()
        assert str(page.lines["report"].stringValue()) == ui_settings.REPORT_LINE
        assert "never your dictated words" in ui_settings.REPORT_LINE
    finally:
        shell.close()


def test_without_the_security_parts_there_is_no_security_box(tmp_path: Path) -> None:
    page, _s, shell, _ = built(tmp_path)
    try:
        assert "show_key" not in page.controls
    finally:
        shell.close()


def test_the_view_draws_the_files_values(tmp_path: Path) -> None:
    text = HAND_WRITTEN.replace("pill = true", "pill = false") + 'precision = "bfloat16"\n'
    page, s, shell, _ = built(tmp_path, text=text, running=settings.Settings())
    try:
        assert str(page.controls["dictation_key"].selectedItem().representedObject()) == "right_option"
        assert page.controls["pill"].state() == 0
        assert str(page.controls["precision"].titleOfSelectedItem()) == "Less memory · 1.8 GB"
        assert page.numbers["release_tail_s"].field.stringValue() == "0.30 s"
        assert str(page.controls["microphone"].titleOfSelectedItem()) == "System Default (MacBook Pro Microphone)"
        assert not page.pending_row.isHidden()
        assert "the pill" in str(page.lines["pending"].stringValue())
        assert page.lines["pill_pending"].stringValue() == ui_settings.AFTER_RELAUNCH
        assert s.model.enabled("dictation_key")
    finally:
        shell.close()


def test_the_controls_actions_reach_the_model_and_the_shell(tmp_path: Path) -> None:
    page, s, shell, said = built(tmp_path)
    try:
        sounds = page.controls["sounds"]
        sounds.setState_(1)
        page.target.switched_(sounds)
        assert not sounds.isEnabled()  # Disabled until the write answers.
        s.settle()
        assert sounds.isEnabled()
        assert s.player.played == [Cue.START]
        stepper = page.numbers["release_tail_s"].control
        stepper.setDoubleValue_(0.35)
        page.target.stepped_(stepper)
        s.settle()
        assert settings.parse(s.text()).release_tail_s == 0.35  # The value set above.
        assert page.numbers["release_tail_s"].field.stringValue() == "0.35 s"
        page.target.advanced_(None)
        assert s.model.advanced_open
        page.target.openLog_(None)
        page.target.relaunch_(None)
        page.target.revealSettings_(None)
        assert said == ["open log", "relaunch"]
        assert s.revealed == [s.settings_file]
    finally:
        shell.close()


def test_a_settings_file_that_does_not_load_shows_why_and_turns_its_controls_off(tmp_path: Path) -> None:
    page, _s, shell, _ = built(tmp_path, text="dictation_key = 'caps_lock'\n", running=settings.Settings())
    try:
        assert not page.lines["problem"].isHidden()
        assert "cannot be used" in str(page.lines["problem"].stringValue())
        for name in ("dictation_key", "pill", "precision", "sounds"):
            assert not page.controls[name].isEnabled(), name
    finally:
        shell.close()


def test_a_view_error_is_logged_by_type_and_the_page_goes_on(tmp_path: Path) -> None:
    page, _s, shell, _ = built(tmp_path)
    try:
        log = support.Logged()
        page.target.keyChosen_(None)  # With no sender, the action raises an AttributeError.
        assert log.lines[-1] == (
            "error",
            "ui.error",
            {"where": "settings.key", "error_type": "AttributeError"},
        )
    finally:
        shell.close()


@support.screen
def test_the_settings_page_shows_on_screen_and_closes(tmp_path: Path) -> None:
    runloop.use_accessory_policy()
    s = stand(tmp_path)
    shell, _ = stand_in_shell(lambda sh: SettingsPage(s.model, sh))
    try:
        shell.show_automatically(SETTINGS.name)
        s.settle()
        end = time.monotonic() + SCREEN_S
        runloop.run_main_loop(lambda: time.monotonic() >= end)
        assert shell.is_open
        listed = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
        numbers = {w[Quartz.kCGWindowNumber] for w in listed if w[Quartz.kCGWindowOwnerPID] == os.getpid()}
        assert shell.window.windowNumber() in numbers
        assert s.page_shown.get() is True
    finally:
        shell.close()
    assert s.page_shown.get() is False
    assert s.keys.handler is None


def test_turning_pausing_on_asks_for_system_audio_recording_once_it_is_saved_and_off_or_other_settings_do_not(
    tmp_path: Path,
) -> None:
    s = shown(tmp_path)
    s.model.set_setting("pause_media", "pause")
    assert s.asked == []  # Only once it is saved.
    s.settle()
    assert s.asked == ["system audio"]
    s.model.set_setting("pause_media", "off")
    s.model.set_setting("pause_media_when", "always")
    s.model.set_setting("pill", False)
    s.settle()
    assert s.asked == ["system audio"]
    s.model.set_setting("pause_media", "pause")
    s.settle()
    assert s.asked == ["system audio", "system audio"]


def test_turning_pause_media_on_or_off_reports_the_change_once_it_is_saved(tmp_path: Path) -> None:
    s = shown(tmp_path)
    saved: list[str] = []
    report = lambda: saved.append(s.model.parts.settings.live.get().pause_media)
    object.__setattr__(s.model.parts, "pause_media_changed", report)
    s.model.set_setting("pause_media", "pause")
    assert saved == []
    s.settle()
    s.model.set_setting("pause_media", "off")
    s.settle()
    s.model.set_setting("pill", False)
    s.settle()
    assert saved == ["pause", "off"]


def test_a_request_for_system_audio_recording_that_raises_is_logged_and_the_setting_stays(tmp_path: Path) -> None:
    s = shown(tmp_path)

    def refuse() -> None:
        raise OSError("no")

    object.__setattr__(s.model.parts, "ask_system_audio", refuse)
    s.model.set_setting("pause_media", "pause")
    s.settle()
    assert settings.parse(s.text()).pause_media == "pause"


def test_the_stray_keys_popup_is_written_and_used_by_the_next_dictation(tmp_path: Path) -> None:
    page, s, shell, _ = built(tmp_path)
    try:
        popup = page.controls["stray_keys"]
        assert [str(item.title()) for item in popup.itemArray()] == [
            "Keep recording and paste",
            "Keep recording and copy",
            "Cancel and save to History",
        ]
        assert str(popup.titleOfSelectedItem()) == "Keep recording and paste"
        popup.selectItemAtIndex_(2)
        page.target.strayKeysChosen_(popup)
        s.settle()
        assert settings.parse(s.text()).stray_keys == "cancel"
        assert s.live.get().stray_keys == "cancel"
        assert s.model.pending() == []
        with pytest.raises(ValueError, match="stray_keys"):
            s.model.set_setting("stray_keys", "drop")
    finally:
        shell.close()
