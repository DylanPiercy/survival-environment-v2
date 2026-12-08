"""Tests for visualisation.statistics_renderer.

Run with `uv run pytest tests/visualisation/test_statistics_renderer.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from agent.agent import Car
from exceptions.errors import VisualisationError
from persistence.models import Frame
from persistence.run_reader import RunReader
from visualisation.statistics_renderer import (
    GenerationCharts,
    OverallCharts,
    render_statistics,
)


def test_statistics_render_expected_series() -> None:
    figure = render_statistics([1, 2], [1.0, 2.0], [3.0, 4.0], [0, 1])
    figure.canvas.draw()
    assert len(figure.axes) == 3
    np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(), [3.0, 4.0])


def test_invalid_statistics() -> None:
    for data in [
        ([], [], [], []),
        ([1], [], [2.0], [0]),
        ([1], [float("nan")], [2.0], [0]),
        ([1], [1.0], [2.0], [-1]),
    ]:
        with pytest.raises(VisualisationError):
            render_statistics(*data)


def test_generation_charts_draw_captured_frame(control_car: Car) -> None:
    frame = Frame.capture(1, 0, [control_car], 0.0)
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    GenerationCharts(figure).update(frame)
    canvas.draw()


@pytest.mark.integration
def test_overall_charts_draw_committed_statistics(completed_run: RunReader) -> None:
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    OverallCharts(figure).update(completed_run.summaries())
    canvas.draw()
