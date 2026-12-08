"""Tests for config.logger.

Run with `uv run pytest tests/config/test_logger.py`.
"""

from __future__ import annotations

from io import StringIO

import pytest

from config.logger import SELogger


def test_logger_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        SELogger()


def test_standalone_warning_inside_exception_handler_has_no_traceback(
    log_output: StringIO,
) -> None:
    try:
        raise ValueError("unrelated error")
    except ValueError:
        SELogger.warning("low diversity")
    output = log_output.getvalue()
    assert "WARNING" in output
    assert "low diversity" in output
    assert "ValueError" not in output
    assert "Traceback" not in output


def test_configure_replaces_console_handler(log_output: StringIO) -> None:
    SELogger.configure(colour=False, stream=log_output)
    SELogger.configure(colour=False, stream=log_output)
    SELogger.info("one message")
    assert log_output.getvalue().count("one message") == 1
