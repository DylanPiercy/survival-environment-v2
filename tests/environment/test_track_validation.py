"""Tests for environment.track_validation.

Run with `uv run pytest tests/environment/test_track_validation.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from environment import TrackData
from tests.factories import make_connectivity_pixels


def test_valid_track() -> None:
    track = TrackData(pixels=make_connectivity_pixels())
    assert not track.pixels.flags.writeable


@pytest.mark.parametrize(
    "marker", [200, 205, 211], ids=["start", "checkpoint", "finish"]
)
def test_disconnected_marker_is_rejected(marker: int) -> None:
    pixels = make_connectivity_pixels()
    pixels[0, 0] = marker
    with pytest.raises(ValidationError, match=f"marker {marker} is disconnected"):
        TrackData(pixels=pixels)


def test_wall_between_markers() -> None:
    pixels = make_connectivity_pixels()
    pixels[:, 3] = 0
    with pytest.raises(ValidationError, match="segment 200 -> 201"):
        _ = TrackData(pixels=pixels)


def test_out_of_order_barrier() -> None:
    pixels = make_connectivity_pixels()
    pixels[2:5, 4] = 202
    pixels[2:5, 6] = 201
    with pytest.raises(ValidationError, match="segment 200 -> 201"):
        _ = TrackData(pixels=pixels)


def test_diagonal_corner_cutting() -> None:
    pixels = make_connectivity_pixels()
    pixels[:, 3] = 0
    pixels[1, 3] = 255
    with pytest.raises(ValidationError, match="segment 200 -> 201"):
        _ = TrackData(pixels=pixels)


def test_diagonal_marker_with_road_around_it() -> None:
    pixels = make_connectivity_pixels()
    pixels[2:5, 2] = 255
    pixels[2, 1] = pixels[3, 2] = pixels[4, 3] = 200
    track = TrackData(pixels=pixels)
    assert int(np.count_nonzero(track.pixels == 200)) == 3
