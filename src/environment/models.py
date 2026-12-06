"""Validated data and pixel conventions for racing tracks."""

from enum import IntEnum
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator

from environment.track_validation import validate_marker_connectivity
from exceptions.errors import TrackValidationError


class TrackPixel(IntEnum):
    """Pixel values used by the original bitmap track format."""

    OUT_OF_BOUNDS = 0
    DRY = 1
    WET = 2
    SNOW = 3
    ICE = 4
    START = 200
    FINISH = 211
    ROAD = 255


CHECKPOINT_VALUES = tuple(range(201, 211))


class TrackData(BaseModel):
    """Validated, immutable pixel data for a single track.

    Attributes:
        pixels: Two-dimensional uint8 array indexed by row and column.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    pixels: NDArray[np.uint8]

    @field_validator("pixels")
    @classmethod
    def _validate_pixels(cls, pixels: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Validate the track format and create an independent read-only array.

        Args:
            pixels: Pixel grid to validate.

        Returns:
            Immutable copy of the validated grid.

        Raises:
            TrackValidationError: If the grid, required markers or race segments are invalid.
        """
        if pixels.ndim != 2 or pixels.size == 0 or pixels.dtype != np.uint8:
            raise TrackValidationError("Track pixels must be a non-empty 2D uint8 array.")

        present_values = set(map(int, np.unique(pixels)))
        required_values = {TrackPixel.START, TrackPixel.FINISH, *CHECKPOINT_VALUES}
        allowed_values = {int(pixel) for pixel in TrackPixel} | required_values

        if unknown_values := present_values - allowed_values:
            raise TrackValidationError(f"Unsupported track pixel values: {sorted(unknown_values)}.")
        if missing_values := required_values - present_values:
            raise TrackValidationError(f"Missing track markers: {sorted(missing_values)}.")

        validate_marker_connectivity(
            pixels, (TrackPixel.START, *CHECKPOINT_VALUES, TrackPixel.FINISH)
        )

        # A bytes-backed array cannot be made writable again by a caller.
        return np.frombuffer(pixels.tobytes(), dtype=np.uint8).reshape(pixels.shape)
