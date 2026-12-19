"""Read this process's memory footprint, the number Activity Monitor shows in its Memory column."""

from __future__ import annotations

import ctypes
import functools
import os

RUSAGE_INFO_V0 = 0


class RusageInfoV0(ctypes.Structure):
    """The `rusage_info_v0` struct from `<sys/resource.h>`, whose fields never move."""

    _fields_ = (
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    )


@functools.cache
def _libproc() -> ctypes.CDLL:
    return ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def _read() -> int:
    libproc = _libproc()
    info = RusageInfoV0()
    if libproc.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return int(info.ri_phys_footprint)


def footprint_bytes() -> int | None:
    """Return the process's physical footprint in bytes, or None when it can't be read. Never raises."""
    try:
        size = _read()
    except Exception:  # A readout must never break the page, whatever the system call does.
        return None
    return size if size > 0 else None
