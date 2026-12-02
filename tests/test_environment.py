"""Regression tests for track loading and movement queries."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import ValidationError

from environment import Track, TrackData, euclidean_path


class TrackTests(unittest.TestCase):
    """Exercise the environment using a small synthetic track."""

    def setUp(self) -> None:
        self.pixels = np.full((5, 14), 255, dtype=np.uint8)
        self.pixels[2, 1:13] = np.arange(200, 212, dtype=np.uint8)
        self.pixels[1, 6] = 0
        self.pixels[4, 1:5] = [1, 2, 3, 4]
        self.track = Track(TrackData(pixels=self.pixels))

    def test_bounds(self) -> None:
        self.assertFalse(self.track.is_location_valid((-0.1, 0)))
        self.assertEqual(self.track.is_location_valid((5, 0), True), (False, 0))
        self.assertTrue(self.track.is_location_valid((0, 0)))

    def test_movement(self) -> None:
        self.assertFalse(self.track.is_move_valid((1, 5), (1, 7)))
        self.assertFalse(self.track.is_move_valid((0, 5), (1, 6)))
        self.assertFalse(self.track.is_move_valid((0, 6), (1, 7)))
        self.assertTrue(self.track.is_move_valid((2, 1), (2, 12)))
        self.assertEqual(self.track.crossed_checkpoints((2, 1), (2, 12)), tuple(range(1, 11)))
        self.assertEqual(self.track.crossed_checkpoints((2, 12), (2, 1)), tuple(range(10, 0, -1)))
        self.assertTrue(self.track.crossed_finish_line((2, 11), (2, 12)))
        self.assertFalse(self.track.crossed_finish_line((2, 1), (2, 11)))

    def test_path(self) -> None:
        self.assertEqual(euclidean_path((0, 0), (0, 0)), [(0, 0)])
        self.assertEqual(euclidean_path((0, 0), (1, 1)), [(0, 0), (1, 0), (0, 1), (1, 1)])
        for row in range(-4, 5):
            for column in range(-4, 5):
                path = euclidean_path((0, 0), (row, column))
                self.assertEqual(path[-1], (row, column))
                self.assertEqual(set(path), set(euclidean_path((row, column), (0, 0))))

    def test_immutable_data(self) -> None:
        self.pixels[2, 1] = 0
        self.assertEqual(self.track.pick_start(), [2, 1])
        with self.assertRaises(ValueError):
            self.track.env.setflags(write=True)

    def test_friction(self) -> None:
        self.assertEqual([self.track.get_friction_coefficient((4, col)) for col in range(1, 5)], [0.75, 0.45, 0.25, 0.15])
        with self.assertRaises(ValueError):
            self.track.get_friction_coefficient((1, 6))

    def test_invalid_track(self) -> None:
        with self.assertRaises(ValidationError):
            TrackData(pixels=np.zeros((2, 2), dtype=np.uint8))
        self.pixels[0, 0] = 42
        with self.assertRaises(ValidationError):
            TrackData(pixels=self.pixels)

    def test_image_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for extension in ('bmp', 'png'):
                path = Path(directory) / f'track.{extension}'
                Image.fromarray(self.pixels).save(path)
                self.assertTrue(np.array_equal(Track(path).env, self.pixels))


if __name__ == '__main__':
    unittest.main()
