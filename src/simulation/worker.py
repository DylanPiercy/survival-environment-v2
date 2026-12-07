"""Run training independently of the dashboard and publish bounded snapshots."""

from collections.abc import Sequence
from pathlib import Path
from queue import Full
from time import monotonic, sleep
from typing import Protocol

from agent import Car
from config import Config
from config.logger import SELogger
from environment import Track
from exceptions.base import SEError
from persistence import Frame, RunWriter, finish_run
from simulation.models import GenerationResult, SimulationResult
from simulation.simulation import run_simulation


class Event(Protocol):
    """Common interface of thread and multiprocessing event objects."""

    def is_set(self) -> bool: ...
    def set(self) -> None: ...
    def clear(self) -> None: ...


class SnapshotQueue(Protocol):
    """Non-blocking queue for disposable live snapshots."""

    def put_nowait(self, item: Frame) -> None: ...


def log_generation(result: GenerationResult) -> None:
    """Log concise statistics for the completed or stopped generation."""
    SELogger.info(
        f"Generation {result.generation}: "
        f"best={result.highest_fitness:.3f}, "
        f"average={result.average_fitness:.3f}, "
        f"finished={result.finished_agents}, "
        f"crashed={result.crashed_agents}, "
        f"stationary={result.stationary_agents}, "
        f"time={result.elapsed_seconds:.2f}s"
    )


class _Observer:
    """Coordinate replay sampling, live throttling and cooperative controls."""

    def __init__(
        self,
        config: Config,
        path: Path,
        pause: Event,
        stop: Event,
        snapshots: SnapshotQueue | None,
    ) -> None:
        self.config = config
        self.writer = RunWriter(path, config)
        self.pause = pause
        self.stop = stop
        self.snapshots = snapshots
        self.generation = 0
        self.started = monotonic()
        self.last_publish = float("-inf")
        self.population: Sequence[Car] = ()

    def should_continue(self) -> bool:
        """Pause between iterations, allowing Stop to interrupt a pause."""
        while self.pause.is_set() and not self.stop.is_set():
            sleep(0.05)
        return not self.stop.is_set()

    def observe(
        self, generation: int, iteration: int, population: Sequence[Car]
    ) -> None:
        """Capture a frame only when recording or publishing requires one."""
        now = monotonic()
        if generation != self.generation:
            self.generation = generation
            self.started = now
            self.last_publish = float("-inf")
        self.population = population
        sample = (
            self.config.persistence.save_agent_routes
            and iteration % self.config.persistence.recording_interval == 0
        )
        publish = (
            self.snapshots is not None
            and self.config.visualisation.live_updates
            and now - self.last_publish >= 1 / self.config.visualisation.refresh_rate
        )
        if not (sample or publish):
            return
        frame = Frame.capture(generation, iteration, population, now - self.started)
        if sample:
            self.writer.record(frame)
        if publish and self.snapshots is not None:
            self.last_publish = now
            try:
                self.snapshots.put_nowait(frame)
            except Full:
                # Live frames are expendable; saved replay frames are not.
                pass

    def complete(self, result: GenerationResult) -> None:
        """Commit final observations even if the last step was not sampled."""
        frame = Frame.capture(
            result.generation,
            result.iterations,
            self.population,
            result.elapsed_seconds,
        )
        partial = (
            self.stop.is_set()
            and result.iterations < self.config.simulation.max_iterations
            and bool((frame.statuses == 0).any())
        )
        self.writer.commit(result, frame, self.population, partial=partial)
        log_generation(result)


def execute_run(
    config: Config,
    path: Path,
    pause: Event,
    stop: Event,
    snapshots: SnapshotQueue | None = None,
    *,
    show_progress: bool = False,
) -> SimulationResult:
    """Execute training and preserve committed data on normal stop or failure."""
    observer = _Observer(config, path, pause, stop, snapshots)
    try:
        track = Track(path / "track.bmp")
        result = run_simulation(
            config,
            track,
            show_progress=show_progress,
            on_iteration=observer.observe,
            on_generation=observer.complete,
            should_continue=observer.should_continue,
            retain_routes=False,
        )
        completed = (
            len(result.generations) == config.simulation.generations
            and not observer.writer.summaries[-1].partial
        )
        finish_run(path, "completed" if completed else "stopped")
        SELogger.info(
            f"Best fitness: {result.best_agent.fitness:.3f} "
            f"(generation {result.best_generation})"
        )
        return result
    except BaseException as error:
        finish_run(path, "failed", f"{type(error).__name__}: {error}")
        raise


def worker_entry(
    config_data: dict, path: str, pause: Event, stop: Event, snapshots: SnapshotQueue
) -> None:
    """Spawn-safe worker entry point; the GUI reads durable results from disk."""
    SELogger.configure()
    try:
        execute_run(
            Config.model_validate(config_data), Path(path), pause, stop, snapshots
        )
    except SEError as error:
        error.log()
        raise SystemExit(1) from None
