"""Power-throttling opt-out.

The behaviour itself is the OS's, so what is testable is the contract:
it reports what it did, and it never takes a job down with it.
"""

from __future__ import annotations

import sys

from chessml.perf import disable_power_throttling


def test_reports_whether_it_applied():
    result = disable_power_throttling()

    assert isinstance(result, bool)
    if sys.platform != "win32":
        assert result is False


def test_is_idempotent():
    """Called by both the trainer and the bot, and harmless to repeat."""
    assert disable_power_throttling() == disable_power_throttling()


def test_survives_a_hostile_environment(monkeypatch):
    """An optimisation must never be the reason a training run dies."""
    if sys.platform == "win32":
        import ctypes

        def explode(*args, **kwargs):
            raise OSError("no kernel32 for you")

        monkeypatch.setattr(ctypes, "WinDLL", explode)

    assert disable_power_throttling() is False or sys.platform != "win32"
