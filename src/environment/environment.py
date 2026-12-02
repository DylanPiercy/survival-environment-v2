"""Track queries, movement validation and checkpoint detection."""

from collections.abc import Sequence
from math import floor, hypot, isfinite
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import NDArray

from environment.models import CHECKPOINT_VALUES, TrackData, TrackPixel
from environment.track_loader import load_track

Coordinate = Sequence[float] | NDArray[np.integer[Any]] | NDArray[np.floating[Any]]
Pixel = tuple[int, int]

_FRICTION_COEFFICIENTS: dict[int, float] = {
    TrackPixel.DRY: 0.75,
    TrackPixel.WET: 0.45,
    TrackPixel.SNOW: 0.25,
    TrackPixel.ICE: 0.15,
}


def _pixel_coordinates(location: Coordinate) -> Pixel:
    """Convert a finite row-column location to its containing pixel.

    Args:
        location: Two coordinates in row-column order.

    Returns:
        Integer pixel coordinates, rounded down.

    Raises:
        ValueError: If the location does not contain two finite coordinates.
    """
    if len(location) != 2 or not all(isfinite(value) for value in location):
        raise ValueError("Expected two finite row-column coordinates.")
    return floor(location[0]), floor(location[1])


def euclidean_distance(start: Coordinate, end: Coordinate) -> float:
    """Calculate the straight-line distance between two locations.

    Args:
        start: Starting location in row-column order.
        end: Ending location in row-column order.

    Returns:
        Euclidean distance in pixels.
    """
    return hypot(end[0] - start[0], end[1] - start[1])


def euclidean_path(start: Coordinate, end: Coordinate) -> list[Pixel]:
    """Find every pixel touched by a line between two pixel centres.

    Locations are first mapped to their containing pixels. At exact corner
    crossings, both adjacent pixels are included to prevent corner cutting.

    Args:
        start: Starting location in row-column order.
        end: Ending location in row-column order.

    Returns:
        Traversed pixels, including both endpoints, in traversal order.
    """
    row, column = _pixel_coordinates(start)
    end_row, end_column = _pixel_coordinates(end)
    row_distance = abs(end_row - row)
    column_distance = abs(end_column - column)
    row_step = 1 if end_row > row else -1
    column_step = 1 if end_column > column else -1
    rows_crossed = columns_crossed = 0
    path = [(row, column)]

    while rows_crossed < row_distance or columns_crossed < column_distance:
        row_crossing = (2 * rows_crossed + 1) * column_distance
        column_crossing = (2 * columns_crossed + 1) * row_distance

        if row_crossing == column_crossing:
            path.extend(((row + row_step, column), (row, column + column_step)))
            row += row_step
            column += column_step
            rows_crossed += 1
            columns_crossed += 1
        elif row_crossing < column_crossing:
            row += row_step
            rows_crossed += 1
        else:
            column += column_step
            columns_crossed += 1
        path.append((row, column))

    return path


class Track:
    """Static racing environment backed by validated, read-only pixel data."""

    def __init__(self, source: str | Path | TrackData) -> None:
        """Initialise a track and cache its marker locations and distances.

        Args:
            source: Image path or already validated track data.
        """
        self._data = source if isinstance(source, TrackData) else load_track(source)
        self.start_line = self.get_value_locations(TrackPixel.START)
        self.finish_line = self.get_value_locations(TrackPixel.FINISH)
        self.checkpoints = tuple(
            self.get_value_locations(value) for value in CHECKPOINT_VALUES
        )
        markers = (self.start_line, *self.checkpoints, self.finish_line)
        self.checkpoint_centers = tuple(
            tuple(map(float, np.mean(marker, axis=0))) for marker in markers
        )
        self.checkpoint_distances = tuple(
            euclidean_distance(start, end)
            for start, end in zip(self.checkpoint_centers[:-1], self.checkpoint_centers[1:])
        )

    @property
    def env(self) -> NDArray[np.uint8]:
        """Return the read-only track grid in row-column order."""
        return self._data.pixels

    @property
    def height(self) -> int:
        """Return the number of rows in the track image."""
        return self.env.shape[0]

    @property
    def width(self) -> int:
        """Return the number of columns in the track image."""
        return self.env.shape[1]

    def get_value_locations(self, value: int) -> tuple[Pixel, ...]:
        """Find every pixel with a given track value.

        Args:
            value: Pixel code to locate.

        Returns:
            Matching row-column coordinates.
        """
        return tuple(
            (int(row), int(column))
            for row, column in np.argwhere(self.env == value)
        )

    def pick_start(self, rng: np.random.Generator | None = None) -> list[int]:
        """Choose a random position on the start line.

        Args:
            rng: Optional random generator for reproducible placement.

        Returns:
            A new list containing the selected row and column.
        """
        generator = np.random.default_rng() if rng is None else rng
        return list(self.start_line[int(generator.integers(len(self.start_line)))])

    def get_pixel_value(self, location: Coordinate) -> int:
        """Read the pixel at a location, treating off-image positions as walls.

        Args:
            location: Position in row-column order.

        Returns:
            Pixel code, or zero if the position is outside the image.
        """
        row, column = _pixel_coordinates(location)
        if not (0 <= row < self.height and 0 <= column < self.width):
            return int(TrackPixel.OUT_OF_BOUNDS)
        return int(self.env[row, column])

    @overload
    def is_location_valid(
        self, location: Coordinate, return_value: Literal[False] = False
    ) -> bool: ...

    @overload
    def is_location_valid(
        self, location: Coordinate, return_value: Literal[True]
    ) -> tuple[bool, int]: ...

    @overload
    def is_location_valid(
        self, location: Coordinate, return_value: bool
    ) -> bool | tuple[bool, int]: ...

    def is_location_valid(
        self, location: Coordinate, return_value: bool = False
    ) -> bool | tuple[bool, int]:
        """Check whether a location is traversable.

        Args:
            location: Position in row-column order.
            return_value: Whether to include the pixel code in the result.

        Returns:
            Validity, or a pair containing validity and the pixel code.
        """
        value = self.get_pixel_value(location)
        is_valid = value != TrackPixel.OUT_OF_BOUNDS
        return (is_valid, value) if return_value else is_valid

    def is_move_valid(self, start: Coordinate, end: Coordinate) -> bool:
        """Check that the complete movement path stays on the track.

        Args:
            start: Position before movement.
            end: Proposed position after movement.

        Returns:
            Whether all traversed pixels are valid.
        """
        if not self.is_location_valid(start) or not self.is_location_valid(end):
            return False
        return all(self.is_location_valid(pixel) for pixel in euclidean_path(start, end))

    def crossed_checkpoints(
        self, start: Coordinate, end: Coordinate
    ) -> tuple[int, ...]:
        """Identify checkpoint crossings during a valid movement.

        Args:
            start: Position before movement.
            end: Position after movement.

        Returns:
            Unique one-based checkpoint numbers in traversal order. Invalid
            movements return no checkpoints. Race progression is managed by
            the simulation, not by this method.
        """
        if not self.is_move_valid(start, end):
            return ()
        checkpoint_numbers = (
            value - int(TrackPixel.START)
            for pixel in euclidean_path(start, end)
            if (value := self.get_pixel_value(pixel)) in CHECKPOINT_VALUES
        )
        return tuple(dict.fromkeys(checkpoint_numbers))

    def crossed_finish_line(self, start: Coordinate, end: Coordinate) -> bool:
        """Check whether a valid movement touches the finish line.

        Args:
            start: Position before movement.
            end: Position after movement.

        Returns:
            Whether the movement intersects a finish-line pixel.
        """
        return self.is_move_valid(start, end) and any(
            self.get_pixel_value(pixel) == TrackPixel.FINISH
            for pixel in euclidean_path(start, end)
        )

    def get_friction_coefficient(self, location: Coordinate) -> float:
        """Return the surface friction coefficient at a valid position.

        Args:
            location: Position in row-column order.

        Returns:
            Surface coefficient; road and marker pixels use dry friction.

        Raises:
            ValueError: If the position is outside the traversable track.
        """
        value = self.get_pixel_value(location)
        if value == TrackPixel.OUT_OF_BOUNDS:
            raise ValueError("Friction is undefined outside the track.")
        return _FRICTION_COEFFICIENTS.get(value, _FRICTION_COEFFICIENTS[TrackPixel.DRY])
