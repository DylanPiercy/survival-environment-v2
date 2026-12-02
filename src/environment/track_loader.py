"""Load pixel-based race tracks from image files."""

from pathlib import Path

import numpy as np
from PIL import Image

from environment.models import TrackData


def load_track(filepath: str | Path) -> TrackData:
    """Load and validate a track using the image's red channel.

    Args:
        filepath: Path to a lossless track image, such as BMP or PNG.

    Returns:
        Validated track data with the original 8-bit pixel codes.

    Raises:
        ValueError: If the image is not BMP or PNG or has invalid track data.
        OSError: If the image cannot be opened or decoded.
    """
    with Image.open(filepath) as image:
        if image.format not in {"BMP", "PNG"}:
            raise ValueError("Track images must be lossless BMP or PNG files.")
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)[:, :, 0]

    return TrackData(pixels=pixels)
