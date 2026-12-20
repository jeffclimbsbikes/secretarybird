"""Set up every test with a time limit, restore terminal logging after each one, and provide `said`."""

from __future__ import annotations

import faulthandler
import os
import socket
import sys
from typing import TYPE_CHECKING

import pytest

from secretarybird import audio_devices, logs
from secretarybird.macos import audio_tap, desktop, grants, keychain, media
from secretarybird.stamp import Mode

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

TEST_TIMEOUT = "test_timeout_s"
MODEL_TEST_TIMEOUT = "model_test_timeout_s"
STACKS_FD = pytest.StashKey[int]()  # A copy of stderr made before capture, where a timed-out test's stacks go.


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(TEST_TIMEOUT, "seconds a test may run before its stacks are dumped and the run ends", default="30")
    parser.addini(MODEL_TEST_TIMEOUT, "the same limit for a test marked model", default="300")


def pytest_configure(config: pytest.Config) -> None:
    config.stash[STACKS_FD] = os.dup(sys.__stderr__.fileno() if sys.__stderr__ is not None else 2)


def pytest_unconfigure(config: pytest.Config) -> None:
    if STACKS_FD in config.stash:
        os.close(config.stash[STACKS_FD])


# A test that needs a pasteboard gives desktop a private one.
@pytest.fixture(autouse=True)
def _no_general_clipboard(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> object:
        raise AssertionError("a test reached the general clipboard")

    monkeypatch.setattr(desktop, "_board", refuse)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    connect = socket.socket.connect

    def local_only(self: socket.socket, address: object) -> None:
        if self.family != socket.AF_UNIX:
            raise AssertionError(f"a test reached the network: {address!r}")
        connect(self, address)  # ty: ignore[invalid-argument-type]

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a test looked up a host name")

    monkeypatch.setattr(socket.socket, "connect", local_only)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


# A test never posts a media key or changes the real volume, because someone may be listening.
@pytest.fixture(autouse=True)
def _no_media_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a test posted a media key or changed the real volume")

    monkeypatch.setattr(media, "post_play_pause", refuse)
    monkeypatch.setattr(media.AudioObjects, "set_main_volume", refuse)


# A test never taps real sound, because that asks for a grant. One that needs a tap gives `audio_tap.Tap` its own.
@pytest.fixture(autouse=True)
def _no_audio_taps(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a test created a real audio tap")

    monkeypatch.setattr(audio_tap, "Tap", refuse)


# A test never asks macOS for System Audio Recording, because that shows a prompt.
@pytest.fixture(autouse=True)
def _no_tcc_request(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> object:
        raise AssertionError("a test reached the TCC request")

    monkeypatch.setattr(grants, "tcc_request", refuse)


# A test that needs a Keychain gives dbkey a `support.FakeKeychain`.
@pytest.fixture(autouse=True)
def _no_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> object:
        raise AssertionError("a test reached the Keychain")

    monkeypatch.setattr(keychain, "security", refuse)


# A test that reads the real output marks itself real_core_audio, and every other test gets no Core Audio at all.
@pytest.fixture(autouse=True)
def _no_core_audio_objects(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> object:
        raise AssertionError("a test reached Core Audio")

    if request.node.get_closest_marker("real_core_audio") is None:
        monkeypatch.setattr(media, "_library", refuse)


# Act as a Mac with no audio devices, the same on every machine. A test that needs devices passes its own source.
class _NoDevices:
    def device_ids(self) -> list[int]:
        return []

    def string(self, device: int, selector: str) -> str | None:
        return None

    def u32(self, device: int, selector: str) -> int | None:
        return None

    def input_channels(self, device: int) -> int:
        return 0


@pytest.fixture(autouse=True)
def _no_core_audio(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("real_core_audio") is None:
        monkeypatch.setattr(audio_devices, "CoreAudio", _NoDevices)


@pytest.fixture(autouse=True)
def _time_limit(request: pytest.FixtureRequest) -> Generator[None]:
    config = request.config
    name = MODEL_TEST_TIMEOUT if request.node.get_closest_marker("model") else TEST_TIMEOUT
    faulthandler.dump_traceback_later(float(str(config.getini(name))), exit=True, file=config.stash[STACKS_FD])
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


# Never fall back to structlog's default, because its console renderer writes a traceback's locals.
@pytest.fixture(autouse=True)
def _terminal_logs() -> Generator[None]:
    yield
    logs.configure(Mode.TERMINAL)
    logs.scrub.texts = ()


@pytest.fixture
def said(capsys: pytest.CaptureFixture[str]) -> Callable[[], list[str]]:
    """Return the lines written to stdout so far in this test, kept across reads."""
    seen: list[str] = []

    def lines() -> list[str]:
        seen.extend(capsys.readouterr().out.splitlines())
        return seen

    return lines
