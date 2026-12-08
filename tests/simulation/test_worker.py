"""Tests for simulation.worker.

Run with `uv run pytest tests/simulation/test_worker.py`.
"""

from __future__ import annotations

from threading import Event
from unittest.mock import patch

import pytest

from config.models import Config
from persistence.models import Frame
from persistence.run_reader import RunReader
from persistence.run_writer import create_run
from simulation.worker import _Observer, execute_run


@pytest.mark.integration
def test_stop_before_first_iteration(run_config: Config) -> None:
    config = run_config
    path = create_run(config)
    stop = Event()
    stop.set()
    execute_run(config, path, Event(), stop)
    reader = RunReader(path)
    assert reader.metadata().status == "stopped"
    assert len(reader.summaries()) == 1
    assert reader.summaries()[0].partial
    assert reader.replay(1).frame(0).iteration == 0


def test_stop_interrupts_pause(run_config: Config) -> None:
    path = create_run(run_config)
    pause, stop = Event(), Event()
    pause.set()
    observer = _Observer(run_config, path, pause, stop, None)
    with patch("simulation.worker.sleep", side_effect=lambda _: stop.set()) as wait:
        assert observer.should_continue() is False
    wait.assert_called_once_with(0.05)


@pytest.mark.integration
def test_stopping_while_paused_commits_partial_generation(run_config: Config) -> None:
    path = create_run(run_config)
    pause, stop = Event(), Event()
    pause.set()
    with patch("simulation.worker.sleep", side_effect=lambda _: stop.set()):
        execute_run(run_config, path, pause, stop)
    reader = RunReader(path)
    assert reader.metadata().status == "stopped"
    assert reader.summaries()[0].partial


@pytest.mark.integration
def test_spawn_worker_and_live_snapshots(run_config: Config) -> None:
    from multiprocessing import get_context
    from queue import Empty
    from time import monotonic

    from simulation.worker import worker_entry

    config = run_config
    path = create_run(config)
    context = get_context("spawn")
    pause, stop = context.Event(), context.Event()
    snapshots = context.Queue(maxsize=2)
    process = context.Process(
        target=worker_entry,
        args=(config.model_dump(mode="json"), str(path), pause, stop, snapshots),
    )
    process.start()
    received: list[Frame] = []
    deadline = monotonic() + 30
    try:
        while process.is_alive() and monotonic() < deadline:
            try:
                received.append(snapshots.get(timeout=0.1))
            except Empty:
                pass
        process.join(timeout=1)
        assert process.exitcode == 0
        while True:
            try:
                received.append(snapshots.get_nowait())
            except Empty:
                break
        assert received and received[0].iteration == 0
        assert RunReader(path).metadata().status == "completed"
    finally:
        if process.is_alive():
            stop.set()
            process.terminate()
            process.join(timeout=2)
        snapshots.close()
        snapshots.join_thread()
        process.close()
