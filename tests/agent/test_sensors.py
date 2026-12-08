"""Tests for agent.sensors.

Run with `uv run pytest tests/agent/test_sensors.py`.
"""

from __future__ import annotations

import gc
from math import sqrt
from unittest.mock import patch
from weakref import ref

import numpy as np
import pytest

from agent import sensors
from agent.sensors import get_nearby_locations, get_vision_vectors
from environment.environment import Track
from environment.models import TrackData
from exceptions.errors import SensorError
from tests.factories import make_cache_track, open_track_pixels


def test_heading_rotation(heading_track: Track, heading_location: list[int]) -> None:
    original = get_vision_vectors(heading_track, heading_location, 0)
    rotated = get_vision_vectors(heading_track, heading_location, 90)
    assert original.shape == (1, 8)
    assert float(original[0, 0]) == pytest.approx(4.5 / 200)
    assert float(original[0, 2]) == pytest.approx(9.5 / 200)
    np.testing.assert_allclose(rotated, np.roll(original, 2, axis=1))
    np.testing.assert_allclose(
        original, get_vision_vectors(heading_track, heading_location, 360)
    )
    assert float(rotated[0, 0]) == 1.0


def test_diagonal_distance_and_corner() -> None:
    pixels = open_track_pixels((50, 50))
    pixels[23, 23] = 0
    track = Track(TrackData(pixels=pixels))
    readings = get_vision_vectors(track, [20, 20], 45)
    assert float(readings[0, 0]) == pytest.approx(2.5 * sqrt(2) / 200)
    pixels[21, 20] = 0
    track = Track(TrackData(pixels=pixels))
    readings = get_vision_vectors(track, [20, 20], 45)
    assert float(readings[0, 0]) == pytest.approx(0.5 * sqrt(2) / 200)


def test_non_cardinal_ray_and_boundary(
    heading_track: Track,
    heading_location: list[int],
) -> None:
    readings = get_vision_vectors(heading_track, [500, 250], 15)
    assert float(readings[0, 0]) == pytest.approx(0.5 / np.cos(np.deg2rad(15)) / 200)
    assert np.all((readings >= 0) & (readings <= 1))
    with pytest.raises(SensorError):
        get_vision_vectors(heading_track, [-1, 250], 0)
    with pytest.raises(SensorError):
        get_vision_vectors(heading_track, heading_location, float("nan"))


def test_exact_pose_reuses_readings() -> None:
    track = make_cache_track()
    with patch.object(
        sensors, "_measure_distance", wraps=sensors._measure_distance
    ) as measure:
        first = sensors.get_vision_vectors(track, [20.25, 20.0], 0.0)
        assert measure.call_count == 8
        second = sensors.get_vision_vectors(track, [20.25, 20.0], 0.0)
        assert measure.call_count == 8
        np.testing.assert_array_equal(first, second)
        first[:] = -1
        np.testing.assert_array_equal(
            second, sensors.get_vision_vectors(track, [20.25, 20.0], 0.0)
        )
        assert measure.call_count == 8
        sensors.get_vision_vectors(track, [20.26, 20.0], 0.0)
        sensors.get_vision_vectors(track, [20.25, 20.0], 0.01)
        assert measure.call_count == 24


def test_tracks_are_isolated() -> None:
    first = sensors.get_vision_vectors(make_cache_track(), [20, 20], 0)
    second = sensors.get_vision_vectors(make_cache_track(wall=True), [20, 20], 0)
    assert float(first[0, 0]) > float(second[0, 0])


def test_least_recently_used_eviction() -> None:
    track = make_cache_track()
    with patch.object(sensors, "_MAX_CACHE_ENTRIES", 2):
        for heading in (0, 10, 0, 20):
            sensors.get_vision_vectors(track, [20, 20], heading)
        cache = sensors._sensor_caches[track]
        assert list(cache) == [(20, 20, 0), (20, 20, 20)]


def test_cache_does_not_retain_track() -> None:
    track = make_cache_track()
    sensors.get_vision_vectors(track, [20, 20], 0)
    reference = ref(track)
    del track
    gc.collect()
    assert reference() is None


def test_invalid_pose_still_rejected() -> None:
    track = make_cache_track()
    with pytest.raises(SensorError):
        sensors.get_vision_vectors(track, [-1, 20], 0)
    with pytest.raises(SensorError):
        sensors.get_vision_vectors(track, [20, 20], float("nan"))


def test_fractional_sensor_origin(fractional_track: Track) -> None:
    first = get_vision_vectors(fractional_track, [10.0, 10.0], 0)
    second = get_vision_vectors(fractional_track, [10.25, 10.0], 0)
    assert float(first[0, 0]) == pytest.approx(1.5 / 200)
    assert float(second[0, 0]) == pytest.approx(1.25 / 200)
    assert get_nearby_locations(fractional_track, [10.25, 10.0], (2, 2, 2, 2))
