"""Tests for persistence.run_writer.

Run with `uv run pytest tests/persistence/test_run_writer.py`.
"""

from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
import pytest

from exceptions.errors import PersistenceError
from persistence.run_reader import RunReader
from persistence.run_writer import create_run, write_json
from simulation.worker import execute_run
from tests.factories import make_run_config


@pytest.mark.integration
def test_final_only_without_population(tmp_path: Path) -> None:
    config = make_run_config(tmp_path, routes=False, population=False)
    path = create_run(config)
    execute_run(config, path, Event(), Event())
    reader = RunReader(path)
    assert len(reader.replay(1)) == 1
    with np.load(
        path / "generations" / "generation_0001.npz", allow_pickle=False
    ) as archive:
        assert "weights_0" not in archive
        assert len(archive["best_route"]) >= 1


def test_invalid_json_preserves_cause(tmp_path: Path) -> None:
    with pytest.raises(PersistenceError) as captured:
        write_json(tmp_path / "invalid.json", float("nan"))
    assert isinstance(captured.value.__cause__, ValueError)
