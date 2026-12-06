"""Load pixel-based race tracks from image files."""

from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import ValidationError

from environment.models import TrackData
from exceptions.errors import TrackError, TrackValidationError


def load_track(filepath: str | Path) -> TrackData:
    """Load and validate a track using the image's red channel.

    Args:
        filepath: Path to a lossless track image, such as BMP or PNG.

    Returns:
        Validated track data with the original 8-bit pixel codes.

    Raises:
        TrackError: If the image cannot be opened or decoded.
        TrackValidationError: If the image format or track data is invalid.
    """
    try:
        with Image.open(filepath) as image:
            if image.format not in {"BMP", "PNG"}:
                raise TrackValidationError(
                    "Track images must be lossless BMP or PNG files."
                )
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)[:, :, 0]
    except (OSError, Image.DecompressionBombError) as exc:
        TrackError(f"Cannot load track image: {filepath}").raise_from(exc)

    try:
        return TrackData(pixels=pixels)
    except ValidationError as exc:
        TrackValidationError(f"Invalid track data in {filepath}: {exc}").raise_from(exc)
