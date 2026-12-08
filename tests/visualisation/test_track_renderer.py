"""Tests for visualisation.track_renderer.

Run with `uv run pytest tests/visualisation/test_track_renderer.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from agent.agent import Car
from environment.environment import Track
from exceptions.errors import VisualisationError
from persistence.models import Frame
from visualisation.track_renderer import TrackRenderer, render_track


def test_rendering_preserves_track_and_converts_row_column_to_xy(
    render_track_fixture: Track,
) -> None:
    original = render_track_fixture.env.copy()
    figure = render_track(render_track_fixture, [[[2, 1], [3, 4]]])
    figure.canvas.draw()

    np.testing.assert_array_equal(render_track_fixture.env, original)
    assert not render_track_fixture.env.flags.writeable

    collection = figure.axes[0].collections[0]
    assert isinstance(collection, LineCollection)

    np.testing.assert_array_equal(
        collection.get_segments()[0],
        [[1, 2], [4, 3]],
    )


def test_empty_and_single_point_routes(render_track_fixture: Track) -> None:
    figure = render_track(render_track_fixture, [[], [[2, 1]]])
    figure.canvas.draw()
    assert len(figure.axes[0].collections) == 1


def test_invalid_route(render_track_fixture: Track) -> None:
    with pytest.raises(VisualisationError):
        render_track(render_track_fixture, [[[1, 2, 3]]])


def test_embedded_track_renderer_draws_routes_and_sensors(
    control_car: Car,
    control_track: Track,
) -> None:
    frame = Frame.capture(1, 0, [control_car], 0.0)
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    renderer = TrackRenderer(figure, control_track)
    agents = np.array([0], dtype=np.intp)
    routes = frame.positions[:, None, :]
    renderer.update(frame, agents, routes, show_sensors=True)
    canvas.draw()
