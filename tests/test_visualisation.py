"""Headless tests for the visualisation package."""

import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from environment.environment import Track
from environment.models import TrackData
from visualisation.statistics_renderer import render_statistics
from visualisation.track_renderer import render_track


class VisualisationTests(unittest.TestCase):
    def setUp(self) -> None:
        pixels = np.full((6, 14), 255, dtype=np.uint8)
        pixels[0, :] = 0
        pixels[2, :12] = np.arange(200, 212)
        self.track = Track(TrackData(pixels=pixels))

    def tearDown(self) -> None:
        plt.close("all")

    def test_track_unchanged(self) -> None:
        original = self.track.env.copy()
        figure = render_track(self.track, [[[2, 1], [3, 4]]])
        figure.canvas.draw()
        np.testing.assert_array_equal(self.track.env, original)
        self.assertFalse(self.track.env.flags.writeable)
        np.testing.assert_array_equal(figure.axes[0].collections[0].get_segments()[0],
                                      [[1, 2], [4, 3]])

    def test_empty_and_single_point_routes(self) -> None:
        figure = render_track(self.track, [[], [[2, 1]]])
        figure.canvas.draw()
        self.assertEqual(len(figure.axes[0].collections), 1)

    def test_invalid_route(self) -> None:
        with self.assertRaises(ValueError):
            render_track(self.track, [[[1, 2, 3]]])

    def test_statistics(self) -> None:
        figure = render_statistics([1, 2], [1., 2.], [3., 4.], [0, 1])
        figure.canvas.draw()
        self.assertEqual(len(figure.axes), 3)
        np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(), [3., 4.])

    def test_invalid_statistics(self) -> None:
        for data in [([], [], [], []), ([1], [], [2.], [0]),
                     ([1], [float('nan')], [2.], [0]), ([1], [1.], [2.], [-1])]:
            with self.assertRaises(ValueError):
                render_statistics(*data)


if __name__ == "__main__":
    unittest.main()
