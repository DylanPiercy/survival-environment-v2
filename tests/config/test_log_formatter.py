"""Tests for config.log_formatter.

Run with `uv run pytest tests/config/test_log_formatter.py`.
"""

from __future__ import annotations

import logging

from config.log_formatter import ConsoleFormatter


def test_coloured_formatting_does_not_mutate_original_record() -> None:
    record = logging.LogRecord(
        "test", logging.WARNING, "example.py", 1, "message", (), None
    )
    formatted = ConsoleFormatter(colour=True).format(record)
    assert "\033[" in formatted
    assert "message" in formatted
    assert record.levelname == "WARNING"
    assert "\033[" not in ConsoleFormatter(colour=False).format(record)
