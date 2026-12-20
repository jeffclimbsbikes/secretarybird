"""Read the default output from Core Audio (through ctypes), change its volume, and post the play/pause key."""

from __future__ import annotations

import contextlib
import ctypes
import functools
import math
import os
import threading
from typing import TYPE_CHECKING

import AppKit
import Quartz

from secretarybird import audio_devices
from secretarybird.audio_devices import CORE_AUDIO, GLOBAL, SYSTEM_OBJECT, U32, code_of, four
from secretarybird.macos import audio_tap, grants
from secretarybird.pause_media import Media, PauseWhen

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from secretarybird.pause_media import Listen

DEFAULT_OUTPUT = "dOut"  # kAudioHardwarePropertyDefaultOutputDevice
PROCESSES = "prs#"  # kAudioHardwarePropertyProcessObjectList, from macOS 14.4
PROCESS_PID = "ppid"  # kAudioProcessPropertyPID
PROCESS_OUTPUT = "piro"  # kAudioProcessPropertyIsRunningOutput
DEVICE_UID = "uid "  # kAudioDevicePropertyDeviceUID
TAP_SETUP_LIMIT_S = 0.3  # How long past the listening time a tap may take to come up.
LISTEN_THREAD = "media listen"
TRANSPORT = "tran"  # kAudioDevicePropertyTransportType
DATA_SOURCE = "ssrc"  # kAudioDevicePropertyDataSource
MAIN_VOLUME = "vmvc"  # kAudioHardwareServiceDeviceProperty_VirtualMainVolume
OUTPUT = "outp"  # kAudioObjectPropertyScopeOutput
BUILT_IN = "bltn"  # kAudioDeviceTransportTypeBuiltIn
SPEAKER = "ispk"  # kIOAudioOutputPortSubTypeInternalSpeaker
# The system sound server plays alerts and cues, which are not media. Its bundle ID is the bare name on macOS 26.
SYSTEM_SOUNDS = frozenset({"systemsoundserverd", "com.apple.systemsoundserverd"})
PROCESS_BUNDLE = "pbid"  # kAudioProcessPropertyBundleID
NX_KEYTYPE_PLAY = 16
SYSTEM_DEFINED_SUBTYPE = 8  # The subtype of an NSEvent that carries a media key.
KEY_DOWN_FLAGS, KEY_UP_FLAGS = 0xA00, 0xB00


class _Address(ctypes.Structure):
    _fields_ = (("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32))


def _address(selector: str, scope: str = GLOBAL, element: int = 0) -> _Address:
    return _Address(four(selector), four(scope), element)


@functools.cache
def _library() -> ctypes.CDLL:
    audio = ctypes.CDLL(CORE_AUDIO)
    pointer, u32p, flag = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_ubyte)
    address = ctypes.POINTER(_Address)
    audio.AudioObjectGetPropertyData.argtypes = (ctypes.c_uint32, address, ctypes.c_uint32, pointer, u32p, pointer)
    audio.AudioObjectSetPropertyData.argtypes = (
        ctypes.c_uint32,
        address,
        ctypes.c_uint32,
        pointer,
        ctypes.c_uint32,
        pointer,
    )
    audio.AudioObjectGetPropertyDataSize.argtypes = (ctypes.c_uint32, address, ctypes.c_uint32, pointer, u32p)
    audio.AudioObjectHasProperty.argtypes = (ctypes.c_uint32, address)
    audio.AudioObjectHasProperty.restype = ctypes.c_ubyte
    audio.AudioObjectIsPropertySettable.argtypes = (ctypes.c_uint32, address, flag)
    for name in ("GetPropertyData", "SetPropertyData", "GetPropertyDataSize", "IsPropertySettable"):
        getattr(audio, f"AudioObject{name}").restype = ctypes.c_int32
    return audio


class AudioObjects:
    """Read Core Audio properties. Each read returns None when Core Audio errs."""

    def __init__(self) -> None:
        self._audio = _library()
        self._names: audio_devices.CoreAudio | None = None

    def has(self, obj: int, selector: str, scope: str = GLOBAL, element: int = 0) -> bool:
        return bool(self._audio.AudioObjectHasProperty(obj, ctypes.byref(_address(selector, scope, element))))

    def settable(self, obj: int, selector: str, scope: str = GLOBAL, element: int = 0) -> bool:
        flag = ctypes.c_ubyte(0)
        where = _address(selector, scope, element)
        status = self._audio.AudioObjectIsPropertySettable(obj, ctypes.byref(where), ctypes.byref(flag))
        return bool(status == 0 and flag.value)

    def u32(self, obj: int, selector: str, scope: str = GLOBAL) -> int | None:
        value, size, where = ctypes.c_uint32(0), ctypes.c_uint32(U32), _address(selector, scope)
        status = self._audio.AudioObjectGetPropertyData(
            obj, ctypes.byref(where), 0, None, ctypes.byref(size), ctypes.byref(value)
        )
        return None if status else value.value

    def objects(self, obj: int, selector: str) -> list[int] | None:
        where, size = _address(selector), ctypes.c_uint32(0)
        if self._audio.AudioObjectGetPropertyDataSize(obj, ctypes.byref(where), 0, None, ctypes.byref(size)):
            return None
        ids = (ctypes.c_uint32 * (size.value // U32))()
        if size.value and self._audio.AudioObjectGetPropertyData(
            obj, ctypes.byref(where), 0, None, ctypes.byref(size), ids
        ):
            return None
        return list(ids)

    def string(self, obj: int, selector: str) -> str | None:
        if self._names is None:
            self._names = audio_devices.CoreAudio()
        return self._names.string(obj, selector)

    def main_volume(self, obj: int) -> float | None:
        value, size = ctypes.c_float(0), ctypes.c_uint32(ctypes.sizeof(ctypes.c_float))
        where = _address(MAIN_VOLUME, OUTPUT)
        status = self._audio.AudioObjectGetPropertyData(
            obj, ctypes.byref(where), 0, None, ctypes.byref(size), ctypes.byref(value)
        )
        return None if status else value.value

    def set_main_volume(self, obj: int, level: float) -> None:
        value, where = ctypes.c_float(level), _address(MAIN_VOLUME, OUTPUT)
        status = self._audio.AudioObjectSetPropertyData(
            obj, ctypes.byref(where), 0, None, ctypes.sizeof(value), ctypes.byref(value)
        )
        if status:
            raise OSError(f"Core Audio refused the volume ({status})")


def nothing_heard(seconds: float) -> list[float]:
    return [0.0] * max(1, math.ceil(seconds / audio_tap.CHUNK_S))


def open_tap(make: Callable[[], audio_tap.Tap]) -> audio_tap.Tap:
    """Return a started tap, or raise if it is not up after TAP_SETUP_LIMIT_S. A tap that comes up later is closed."""
    ready, lock = threading.Event(), threading.Lock()
    box: list[audio_tap.Tap | BaseException] = []
    given_up = False

    def run() -> None:
        nonlocal given_up
        tap = make()
        try:
            tap.__enter__()
        except BaseException as error:
            box.append(error)
            ready.set()
            return
        with lock:
            late = given_up
            if not late:
                box.append(tap)
        ready.set()
        if late:
            tap.__exit__()

    threading.Thread(target=run, name=LISTEN_THREAD, daemon=True).start()
    ready.wait(TAP_SETUP_LIMIT_S)
    with lock:
        if not box:
            given_up = True
            raise TimeoutError("the audio tap did not come up in time")
    found = box[0]
    if isinstance(found, BaseException):
        raise found
    return found


class Output:
    """Answer the questions that pausing asks about the default output device."""

    def __init__(self, audio: AudioObjects | None = None, pid: int | None = None) -> None:
        self._given = audio
        self._objects: AudioObjects | None = None
        self._pid = os.getpid() if pid is None else pid
        self._volume_of: int | None = None  # The device whose volume was read, which later writes change.

    @property
    def _audio(self) -> AudioObjects:
        """Return Core Audio, loaded on first use so that building `Output` never touches it."""
        if self._objects is None:
            self._objects = self._given or AudioObjects()
        return self._objects

    def device(self) -> int | None:
        found = self._audio.u32(SYSTEM_OBJECT, DEFAULT_OUTPUT)
        return found or None

    def transport(self, device: int) -> str | None:
        found = self._audio.u32(device, TRANSPORT)
        return code_of(found) if found is not None and found != 0 else None

    def source(self, device: int) -> str | None:
        """Return the output's data source, such as "ispk" for the speakers and "hdpn" for headphones, if it has one."""
        found = self._audio.u32(device, DATA_SOURCE, OUTPUT)
        return code_of(found) if found is not None and found != 0 else None

    def speakers(self, device: int) -> bool:
        """Return whether the device is the Mac's own, and not through its headphone jack when it reports that."""
        source = self.source(device)
        return self.transport(device) == BUILT_IN and (source is None or source == SPEAKER)

    def qualifies(self, when: PauseWhen) -> bool:
        device = self.device()
        return device is not None and (when == "always" or self.speakers(device))

    def others(self) -> list[tuple[int, int | None, str | None]]:
        """Return each audio process object with its pid and bundle ID. There are none before macOS 14.4."""
        found = self._audio.objects(SYSTEM_OBJECT, PROCESSES)
        return [
            (obj, self._audio.u32(obj, PROCESS_PID), self._audio.string(obj, PROCESS_BUNDLE)) for obj in found or []
        ]

    def bundles(self) -> frozenset[str]:
        """Return the bundle IDs of the other processes that have their output open, silent or not."""
        found = self._audio.objects(SYSTEM_OBJECT, PROCESSES)
        running = [obj for obj in found or [] if bool(self._audio.u32(obj, PROCESS_OUTPUT))]
        named = [(self._audio.u32(obj, PROCESS_PID), self._audio.string(obj, PROCESS_BUNDLE)) for obj in running]
        return frozenset(bundle or "?" for pid, bundle in named if pid != self._pid and bundle not in SYSTEM_SOUNDS)

    @contextlib.contextmanager
    def hear(self) -> Generator[Listen | None]:
        """Yield a function that measures what other processes play, or None when that cannot be heard.

        When no other process has its output running it yields silence at once, without a tap. It cannot be heard
        before macOS 14.2, or while System Audio Recording is denied or was never asked for. The tap is made once
        for the whole block, and goes away at its end on a thread of its own, so the caller does not wait for that.
        """
        if self._audio.objects(SYSTEM_OBJECT, PROCESSES) is not None and not self.bundles():
            yield nothing_heard  # No other process has its output running, so there is nothing to tap.
            return
        device = self.device()
        uid = None if device is None else self._audio.string(device, DEVICE_UID)
        if uid is None or not audio_tap.available() or grants.system_audio_off():
            yield None
            return
        excluded = [obj for obj, pid, bundle in self.others() if pid == self._pid or bundle in SYSTEM_SOUNDS]
        tap = open_tap(lambda: audio_tap.Tap(uid, excluded))
        try:
            yield tap.listen
        finally:
            threading.Thread(target=tap.__exit__, name=LISTEN_THREAD, daemon=True).start()

    def volume(self) -> float | None:
        """Return the volume of the default output, or None when its main volume cannot be set.

        Later `set_volume` calls change the device that was read here, even if the default output moves.
        """
        self._volume_of = None
        device = self.device()
        if device is None or not (
            self._audio.has(device, MAIN_VOLUME, OUTPUT) and self._audio.settable(device, MAIN_VOLUME, OUTPUT)
        ):
            return None
        level = self._audio.main_volume(device)
        if level is not None:
            self._volume_of = device
        return level

    def set_volume(self, level: float) -> None:
        if self._volume_of is None:
            raise OSError("no volume was read first")
        self._audio.set_main_volume(self._volume_of, level)


def post_play_pause() -> None:
    """Post the play/pause media key, down and then up, to whichever app macOS counts as Now Playing."""
    for flags in (KEY_DOWN_FLAGS, KEY_UP_FLAGS):
        make = (
            AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_
        )
        event = make(
            AppKit.NSEventTypeSystemDefined,
            (0, 0),
            flags,
            0,
            0,
            None,
            SYSTEM_DEFINED_SUBTYPE,
            (NX_KEYTYPE_PLAY << 16) | flags,
            -1,
        )
        if event is None or event.CGEvent() is None:
            raise OSError("NSEvent returned no media key event")
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event.CGEvent())


def media() -> Media:
    """Return the real `Media`."""
    output = Output()
    return Media(
        can_press=grants.accessibility_granted,
        qualifies=output.qualifies,
        hear=output.hear,
        players=output.bundles,
        volume=output.volume,
        set_volume=output.set_volume,
        play_pause=post_play_pause,
    )
