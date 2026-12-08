"""Tests for exceptions.errors."""

from __future__ import annotations

import pickle

from exceptions import ConfigurationError, SEError


def test_concrete_exception_survives_pickling() -> None:
    error = ConfigurationError("invalid configuration")
    assert isinstance(error, SEError)
    restored = pickle.loads(pickle.dumps(error))
    assert isinstance(restored, ConfigurationError)
    assert str(restored) == str(error)
