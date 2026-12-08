"""Tests for environment.track_loader.

Run with `uv run pytest tests/environment/test_track_loader.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from environment import Track, load_track
from exceptions import TrackError


@pytest.mark.parametrize("extension", ["bmp", "png"])
def test_lossless_images_preserve_track_pixels(
    surface_pixels: NDArray[np.uint8],
    tmp_path: Path,
    extension: str,
) -> None:
    path = tmp_path / f"track.{extension}"
    Image.fromarray(surface_pixels).save(path)
    np.testing.assert_array_equal(Track(path).env, surface_pixels)


def test_missing_track_preserves_cause(tmp_path: Path) -> None:
    with pytest.raises(TrackError) as captured:
        load_track(tmp_path / "missing.bmp")
    assert isinstance(captured.value.__cause__, FileNotFoundError)
