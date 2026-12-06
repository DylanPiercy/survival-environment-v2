"""Embedded track, route and sensor rendering."""

from collections.abc import Sequence
from math import cos, radians, sin

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray

from agent import get_vision_vectors
from environment import CHECKPOINT_VALUES, Track, TrackPixel
from exceptions.errors import VisualisationError
from persistence import Frame

_TRACK_COLOURS = [
    "#20252b",
    "#d1d5db",
    "#64748b",
    "#f1f5f9",
    "#bae6fd",
    "#22c55e",
    "#eab308",
    "#ef4444",
]
_STATUS_COLOURS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]


def _display_pixels(track: Track) -> NDArray[np.uint8]:
    """Map original track codes onto display categories."""
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[TrackPixel.DRY] = lookup[TrackPixel.ROAD] = 1
    lookup[TrackPixel.WET] = 2
    lookup[TrackPixel.SNOW] = 3
    lookup[TrackPixel.ICE] = 4
    lookup[TrackPixel.START] = 5
    lookup[list(CHECKPOINT_VALUES)] = 6
    lookup[TrackPixel.FINISH] = 7
    return lookup[track.env]


def _draw_background(axes: Axes, track: Track) -> None:
    """Draw static track pixels once, retaining pan and zoom state."""
    axes.imshow(
        _display_pixels(track),
        cmap=ListedColormap(_TRACK_COLOURS),
        norm=BoundaryNorm(np.arange(-0.5, 8.5), len(_TRACK_COLOURS)),
        interpolation="nearest",
        origin="upper",
    )
    axes.set_xlim(-0.5, track.width - 0.5)
    axes.set_ylim(track.height - 0.5, -0.5)
    axes.set_axis_off()


class TrackRenderer:
    """Update route and position artists without rebuilding the track image."""

    def __init__(self, figure: Figure, track: Track) -> None:
        self.track = track
        self.axes = figure.add_subplot(111)
        _draw_background(self.axes, track)
        self.routes = LineCollection([], colors="#2563eb", linewidths=0.8, alpha=0.55)
        self.sensors = LineCollection([], colors="#f97316", linewidths=1.3)
        self.axes.add_collection(self.routes)
        self.axes.add_collection(self.sensors)
        self.positions = self.axes.scatter([], [], s=14, zorder=4)

    def update(
        self,
        frame: Frame,
        agents: NDArray[np.intp],
        routes: Sequence | NDArray,
        *,
        show_sensors: bool = False,
    ) -> None:
        """Show selected agents, their routes and optionally one sensor set."""
        self.routes.set_segments(
            [np.asarray(route)[:, ::-1] for route in routes if len(route) > 1]
        )
        self.positions.set_offsets(frame.positions[agents, ::-1])
        self.positions.set_color(
            [_STATUS_COLOURS[int(status)] for status in frame.statuses[agents]]
        )
        segments = []
        if show_sensors and len(agents) == 1:
            agent = int(agents[0])
            row, column = map(float, frame.positions[agent])
            heading = float(frame.headings[agent])
            distances = get_vision_vectors(self.track, [row, column], heading)[0] * 200
            for index, distance in enumerate(distances):
                angle = radians(heading - index * 45)
                segments.append(
                    [
                        (column, row),
                        (column + distance * sin(angle), row + distance * cos(angle)),
                    ]
                )
        self.sensors.set_segments(segments)
        self.axes.set_title(
            f"Generation {frame.generation} · Iteration {frame.iteration}"
        )


def render_track(
    track: Track,
    routes: Sequence[Sequence[Sequence[float]]] = (),
    *,
    title: str = "Race Track",
) -> Figure:
    """Create a standalone figure for callers of the original renderer API."""
    figure = Figure(figsize=(10, 7), layout="constrained")
    axes = figure.add_subplot(111)
    _draw_background(axes, track)
    segments = []
    for route in routes:
        if not len(route):
            continue
        coordinates = np.asarray(route, dtype=np.float64)
        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
            or not np.all(np.isfinite(coordinates))
        ):
            raise VisualisationError("Routes must contain finite row-column pairs.")
        if len(coordinates) == 1:
            axes.scatter(coordinates[:, 1], coordinates[:, 0], s=8, color="#2563eb")
        else:
            segments.append(coordinates[:, ::-1])
    if segments:
        axes.add_collection(
            LineCollection(segments, colors="#2563eb", linewidths=1, alpha=0.65)
        )
    axes.set_title(title)
    return figure
