"""Stop Windows from running this process in efficiency mode.

Windows 11 applies EcoQoS power throttling to processes whose console
window sits in the background, capping them to efficiency cores at reduced
clock. Measured on this machine, that was the difference between **48 and
274 positions/second** while training -- 28 hours per epoch against 5 --
and it applies just as much to the screen bot, whose window is background
by definition while you are looking at the board in a browser.

Two things make it hard to spot. Raising the process priority class does
not clear it: EcoQoS is a separate mechanism, set through
SetProcessInformation rather than through scheduling priority. And WMI
reports the CPU's *base* clock in CurrentClockSpeed rather than its live
frequency, so the obvious check looks identically wrong whether throttled
or not. What does show it is process CPU-time against wall-time: the
throttled trainer used 0.66 of 22 cores.
"""

from __future__ import annotations

import sys

# ProcessInformationClass / flag values from the Win32 headers.
_PROCESS_POWER_THROTTLING = 4
_EXECUTION_SPEED = 0x1


def disable_power_throttling() -> bool:
    """Opt this process out of efficiency-mode scheduling. True if applied.

    Never raises: this is an optimisation, and a machine that refuses it
    should still run the job.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _State(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.DWORD),
                ("ControlMask", wintypes.DWORD),
                ("StateMask", wintypes.DWORD),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # Declared explicitly: without argtypes, ctypes passes the 64-bit
        # pseudo-handle from GetCurrentProcess as a 32-bit int and the call
        # fails silently, which is exactly how the first version of this
        # returned False on a machine where it demonstrably works.
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetProcessInformation.restype = wintypes.BOOL

        # ControlMask says which knob to set, StateMask=0 turns it off.
        state = _State(Version=1, ControlMask=_EXECUTION_SPEED, StateMask=0)
        return bool(
            kernel32.SetProcessInformation(
                kernel32.GetCurrentProcess(),
                _PROCESS_POWER_THROTTLING,
                ctypes.byref(state),
                ctypes.sizeof(state),
            )
        )
    except Exception:
        return False
