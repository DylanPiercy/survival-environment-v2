"""Tests for environment.models.

Run with `uv run pytest tests/environment/test_models.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from environment import Track, TrackData


def test_immutable_data(
    surface_track: Track,
    surface_pixels: NDArray[np.uint8],
) -> None:
    surface_pixels[2, 1] = 0
    assert surface_track.pick_start() == [2, 1]
    with pytest.raises(ValueError):
        surface_track.env.setflags(write=True)


def test_missing_markers_and_unknown_pixel_are_rejected(
    surface_pixels: NDArray[np.uint8],
) -> None:
    with pytest.raises(ValidationError):
        TrackData(pixels=np.zeros((2, 2), dtype=np.uint8))
    surface_pixels[0, 0] = 42
    with pytest.raises(ValidationError):
        TrackData(pixels=surface_pixels)
