"""Tests for visualisation.dashboard.

Run with `uv run pytest tests/visualisation/test_dashboard.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from persistence.run_reader import RunReader

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication


@pytest.mark.integration
def test_dashboard_opens_and_closes_historical_run(
    qt_application: QApplication,
    completed_run: RunReader,
) -> None:
    from visualisation.dashboard import Dashboard

    window = Dashboard(completed_run)
    try:
        window.show()
        qt_application.processEvents()
        assert window.tabs.count() == 3
    finally:
        window.close()
        qt_application.processEvents()
    assert completed_run.metadata().status == "completed"
