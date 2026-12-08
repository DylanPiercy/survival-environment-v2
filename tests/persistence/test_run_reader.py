"""Tests for persistence.run_reader.

Run with `uv run pytest tests/persistence/test_run_reader.py`.
"""

from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
import pytest

from config.models import Config
from environment.environment import Track
from exceptions.errors import PersistenceError
from persistence.run_reader import Replay, RunReader
from persistence.run_writer import create_run
from simulation.worker import execute_run


@pytest.mark.integration
def test_archive_roundtrip(run_config: Config) -> None:
    config = run_config
    path = create_run(config)
    result = execute_run(config, path, Event(), Event())
    reader = RunReader(path)
    assert reader.metadata().status == "completed"
    assert reader.config.environment.track_path == path / "track.bmp"
    assert len(reader.summaries()) == 2
    for summary, generation in zip(reader.summaries(), result.generations, strict=True):
        replay = reader.replay(summary.generation)
        assert replay.iterations[0] == 0
        assert replay.iterations[-1] == generation.iterations
        assert list(replay.iterations[:-1]) == list(range(0, generation.iterations, 3))
        final = replay.frame(len(replay) - 1)
        assert np.max(final.fitness) == summary.highest_fitness
        assert np.isclose(np.mean(final.fitness), summary.average_fitness)
        assert (
            sum(
                [
                    summary.active_agents,
                    summary.crashed_agents,
                    summary.finished_agents,
                    summary.stationary_agents,
                ]
            )
            == config.simulation.population_size
        )
        assert replay.routes(len(replay) - 1, np.array([0, 1])).shape == (
            2,
            len(replay),
            2,
        )
        generation_path = (
            path / "generations" / f"generation_{summary.generation:04d}.npz"
        )
        with np.load(generation_path, allow_pickle=False) as archive:
            assert archive["weights_0"].shape[0] == config.simulation.population_size
            assert archive["attributes_json"].dtype.kind == "U"
    assert not list(path.rglob("*.tmp"))
    # The run remains viewable even if its source track is removed.
    config.environment.track_path.unlink()
    assert Track(reader.config.environment.track_path).width == 64


@pytest.mark.integration
def test_export_committed_archive(tmp_path: Path, completed_run: RunReader) -> None:
    original = completed_run
    exported = RunReader(original.export(tmp_path / "exports"))
    assert exported.metadata().status == "completed"
    assert exported.summaries() == original.summaries()
    np.testing.assert_array_equal(
        exported.replay(1).positions, original.replay(1).positions
    )
    assert exported.config.environment.track_path == exported.path / "track.bmp"


def test_missing_replay_preserves_cause(tmp_path: Path) -> None:
    with pytest.raises(PersistenceError) as captured:
        Replay(tmp_path / "missing.npz", 1)
    assert isinstance(captured.value.__cause__, FileNotFoundError)
