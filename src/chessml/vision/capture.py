"""Screen capture -- a thin wrapper around mss so the rest of vision/ only
ever deals in plain numpy RGB arrays and never touches a capture backend
directly.
"""

from __future__ import annotations

import numpy as np


class ScreenCapture:
    """Grabs the primary monitor, or a sub-region of it, as an RGB array."""

    def __init__(self):
        import mss  # imported lazily -- only users of live capture need it installed

        self._sct = mss.mss()

    def grab(self, region: tuple[int, int, int, int] | None = None) -> np.ndarray:
        """region is (left, top, width, height); None grabs the primary monitor."""
        if region is None:
            monitor = self._sct.monitors[1]
        else:
            left, top, width, height = region
            monitor = {"left": left, "top": top, "width": width, "height": height}
        shot = self._sct.grab(monitor)
        bgra = np.asarray(shot)
        return np.ascontiguousarray(bgra[:, :, [2, 1, 0]])  # BGRA -> RGB
