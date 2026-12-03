"""Render racing tracks and recorded agent routes without modifying them."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray

from environment.environment import Track
from environment.models import CHECKPOINT_VALUES, TrackPixel


def render_track(
    track: Track,
    routes: Sequence[Sequence[Sequence[float]]] = (),
    *,
    title: str = "Race Track",
) -> Figure:
    """Render a track and optional agent routes.

    Args:
        track: Track containing the original pixel data.
        routes: Recorded routes containing positions in row-column order.
        title: Title displayed above the track.

    Returns:
        Matplotlib figure, without displaying it.

    Raises:
        ValueError: If a route contains invalid coordinates.
        TypeError: If route coordinates cannot be converted to numeric values.
    """
    figure, axes = plt.subplots(figsize=(10, 7), layout="constrained")
    pixels = _display_pixels(track)

    colours = [
        "#20252b",
        "#d1d5db",
        "#64748b",
        "#f1f5f9",
        "#bae6fd",
        "#22c55e",
        "#eab308",
        "#ef4444",
    ]

    _ = axes.imshow(  # pyright: ignore[reportUnknownMemberType]
        pixels,
        cmap=ListedColormap(colours),
        norm=BoundaryNorm(np.arange(-0.5, 8.5), len(colours)),
        interpolation="nearest",
        origin="upper",
    )

    segments: list[NDArray[np.float64]] = []

    try:
        for route in routes:
            if len(route) == 0:
                continue

            coordinates: NDArray[np.float64] = np.asarray(route, dtype=np.float64)

            if (
                coordinates.ndim != 2
                or coordinates.shape[1] != 2
                or not np.all(np.isfinite(coordinates))
            ):
                raise ValueError("Routes must contain finite row-column pairs.")

            # Matplotlib uses column-row (x-y) order.
            points: NDArray[np.float64] = coordinates[:, ::-1]

            if len(points) == 1:
                _ = axes.scatter(  # pyright: ignore[reportUnknownMemberType]
                    points[:, 0],
                    points[:, 1],
                    s=8,
                    color="#2563eb",
                )
            else:
                segments.append(points)

    except ValueError, TypeError:
        plt.close(figure)
        raise

    if segments:
        _ = axes.add_collection(
            LineCollection(
                segments,
                colors="#2563eb",
                linewidths=1,
                alpha=0.65,
                clip_on=True,
            )
        )

    _ = axes.set_xlim(-0.5, track.width - 0.5)
    _ = axes.set_ylim(track.height - 0.5, -0.5)
    _ = axes.set_title(title)  # pyright: ignore[reportUnknownMemberType]
    axes.set_axis_off()

    return figure


def _display_pixels(
    track: Track,
) -> np.ndarray[tuple[int, int], np.dtype[np.uint8]]:
    """Convert track codes to display categories in a separate array.

    Args:
        track: Track to render.

    Returns:
        Pixel categories used exclusively for rendering.
    """
    lookup = np.zeros(256, dtype=np.uint8)

    lookup[TrackPixel.DRY] = lookup[TrackPixel.ROAD] = 1
    lookup[TrackPixel.WET] = 2
    lookup[TrackPixel.SNOW] = 3
    lookup[TrackPixel.ICE] = 4
    lookup[TrackPixel.START] = 5
    lookup[list(CHECKPOINT_VALUES)] = 6
    lookup[TrackPixel.FINISH] = 7

    return lookup[track.env]
