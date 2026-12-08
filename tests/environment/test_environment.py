"""Tests for environment.environment.

Run with `uv run pytest tests/environment/test_environment.py`.
"""

from __future__ import annotations

import pytest

from environment import Track, euclidean_path, pixel_coordinates
from exceptions import TrackError


def test_location_bounds(surface_track: Track) -> None:
    assert not surface_track.is_location_valid((-0.6, 0))
    assert surface_track.is_location_valid((5, 0), True) == (False, 0)
    assert surface_track.is_location_valid((0, 0))


def test_movement_detects_walls_and_ordered_markers(surface_track: Track) -> None:
    assert not surface_track.is_move_valid((1, 5), (1, 7))
    assert not surface_track.is_move_valid((0, 5), (1, 6))
    assert not surface_track.is_move_valid((0, 6), (1, 7))
    assert surface_track.is_move_valid((2, 1), (2, 12))
    assert surface_track.crossed_checkpoints((2, 1), (2, 12)) == tuple(range(1, 11))
    assert surface_track.crossed_checkpoints((2, 12), (2, 1)) == tuple(range(10, 0, -1))
    assert surface_track.crossed_finish_line((2, 11), (2, 12))
    assert not surface_track.crossed_finish_line((2, 1), (2, 11))


def test_grid_path_is_reversible_and_includes_corners() -> None:
    assert euclidean_path((0, 0), (0, 0)) == [(0, 0)]
    assert euclidean_path((0, 0), (1, 1)) == [(0, 0), (1, 0), (0, 1), (1, 1)]
    for row in range(-4, 5):
        for column in range(-4, 5):
            path = euclidean_path((0, 0), (row, column))
            assert path[-1] == (row, column)
            assert set(path) == set(euclidean_path((row, column), (0, 0)))


def test_surface_friction_coefficients(surface_track: Track) -> None:
    assert [
        surface_track.get_friction_coefficient((4, col)) for col in range(1, 5)
    ] == [0.75, 0.45, 0.25, 0.15]
    with pytest.raises(TrackError):
        surface_track.get_friction_coefficient((1, 6))


def test_pixel_boundaries(fractional_track: Track) -> None:
    assert pixel_coordinates((0.49, 1.49)) == (0, 1)
    assert pixel_coordinates((0.5, 1.5)) == (1, 2)
    assert fractional_track.is_location_valid((-0.49, 0))
    assert not fractional_track.is_location_valid((-0.51, 0))
    assert not fractional_track.is_location_valid((39.5, 0))


def test_fractional_collision(fractional_track: Track) -> None:
    start, end = ((11.0, 10.4), (12.0, 11.4))
    assert (12, 10) in euclidean_path((11.4, 10.0), (12.4, 11.0))
    assert not fractional_track.is_move_valid((11.4, 10.0), (12.4, 11.0))
    assert fractional_track.is_move_valid(start, end)
    assert not fractional_track.is_move_valid((11.49, 10), (11.51, 10))
