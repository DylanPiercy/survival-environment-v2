"""Tests for exceptions.base.

Run with `uv run pytest tests/exceptions/test_base.py`.
"""

from __future__ import annotations

import logging
from io import StringIO

import pytest

from exceptions import ConfigurationError, SEError


def test_base_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        SEError("not allowed")


@pytest.mark.parametrize(
    "warning, level", [(False, logging.ERROR), (True, logging.WARNING)]
)
def test_chained_exception_preserves_traceback_and_severity(
    warning: bool,
    level: int,
    log_output: StringIO,
) -> None:
    with pytest.raises(ConfigurationError) as captured:
        try:
            int("not a number")
        except ValueError as original:
            ConfigurationError("configuration failed", warning=warning).raise_from(
                original
            )
    error = captured.value
    assert isinstance(error.__cause__, ValueError)
    assert error.__cause__.__traceback__ is not None
    assert error.traceback is True
    error.log()
    output = log_output.getvalue()
    assert logging.getLevelName(level) in output
    assert "Traceback" in output
    assert "direct cause" in output
    assert "ValueError" in output
    assert "ConfigurationError: configuration failed" in output


def test_plain_exception_logs_without_traceback(log_output: StringIO) -> None:
    error = ConfigurationError("saved error")
    error.log()
    output = log_output.getvalue()
    assert "ERROR" in output
    assert "saved error" in output
    assert "Traceback" not in output
    assert "NoneType: None" not in output
