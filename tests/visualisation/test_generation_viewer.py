"""Tests for visualisation.generation_viewer.

Run with `uv run pytest tests/visualisation/test_generation_viewer.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from persistence.run_reader import RunReader

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication


@pytest.mark.integration
def test_historical_selection_stays_fixed_until_follow_is_enabled(
    qt_application: QApplication,
    completed_run: RunReader,
) -> None:
    from environment.environment import Track
    from visualisation.generation_viewer import GenerationViewer

    track = Track(completed_run.config.environment.track_path)
    viewer = GenerationViewer(completed_run, track)
    try:
        summaries = completed_run.summaries()
        viewer.update_data(summaries[:1], [])
        assert viewer.generation.count() == 1
        viewer.live.setChecked(False)
        viewer.slider.setValue(0)
        viewer.update_data(summaries, [])
        assert viewer.generation.currentData() == 1
        assert viewer.slider.value() == 0
        viewer.live.setChecked(True)
        assert viewer.generation.currentData() == 2
        viewer.show()
        qt_application.processEvents()
    finally:
        viewer.close()
        qt_application.processEvents()
