"""Compact numerical snapshots and archive metadata."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from agent.agent import Car
from simulation.models import GenerationResult


class AgentStatus(IntEnum):
    """Stable status codes stored in replay frames."""

    ACTIVE = 0
    CRASHED = 1
    FINISHED = 2
    STATIONARY = 3


@dataclass(frozen=True)
class Frame:
    """Independent snapshot of every agent after a simulation iteration."""

    generation: int
    iteration: int
    positions: NDArray[np.float64]
    headings: NDArray[np.float64]
    speeds: NDArray[np.float32]
    fitness: NDArray[np.float64]
    statuses: NDArray[np.uint8]
    checkpoints: NDArray[np.uint16]
    elapsed_seconds: float

    @classmethod
    def capture(
        cls,
        generation: int,
        iteration: int,
        population: Sequence[Car],
        elapsed_seconds: float,
    ) -> Frame:
        """Copy numerical observations without retaining mutable agent state."""
        states = [agent.state for agent in population]
        return cls(
            generation,
            iteration,
            np.asarray([state.location for state in states], dtype=np.float64),
            np.asarray([state.current_heading for state in states], dtype=np.float64),
            np.asarray([state.current_speed for state in states], dtype=np.float32),
            np.asarray([state.fitness for state in states], dtype=np.float64),
            np.asarray(
                [
                    AgentStatus.FINISHED
                    if state.is_finished
                    else AgentStatus.CRASHED
                    if state.has_crashed
                    else AgentStatus.STATIONARY
                    if state.is_stationary
                    else AgentStatus.ACTIVE
                    for state in states
                ],
                dtype=np.uint8,
            ),
            np.asarray(
                [len(state.checkpoints_passed) for state in states], dtype=np.uint16
            ),
            elapsed_seconds,
        )


class GenerationSummary(BaseModel):
    """Small generation statistics, loaded independently of replay data."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")
    generation: int = Field(gt=0)
    iterations: int = Field(ge=0)
    highest_fitness: float
    average_fitness: float
    finished_agents: int
    crashed_agents: int
    stationary_agents: int
    active_agents: int
    elapsed_seconds: float
    best_checkpoints: int
    mean_checkpoints: float
    fitness_quantiles: tuple[float, float, float, float, float]
    partial: bool = False

    @classmethod
    def from_frame(cls, frame: Frame, *, partial: bool = False) -> GenerationSummary:
        """Compute population statistics for a live or recorded snapshot."""
        counts = np.bincount(frame.statuses, minlength=4)
        minimum, lower_quartile, median, upper_quartile, maximum = np.quantile(
            frame.fitness, [0, 0.25, 0.5, 0.75, 1]
        )
        return cls(
            generation=frame.generation,
            iterations=frame.iteration,
            highest_fitness=float(np.max(frame.fitness)),
            average_fitness=float(np.mean(frame.fitness)),
            finished_agents=int(counts[AgentStatus.FINISHED]),
            crashed_agents=int(counts[AgentStatus.CRASHED]),
            stationary_agents=int(counts[AgentStatus.STATIONARY]),
            active_agents=int(counts[AgentStatus.ACTIVE]),
            elapsed_seconds=frame.elapsed_seconds,
            best_checkpoints=int(np.max(frame.checkpoints)),
            mean_checkpoints=float(np.mean(frame.checkpoints)),
            fitness_quantiles=(
                float(minimum),
                float(lower_quartile),
                float(median),
                float(upper_quartile),
                float(maximum),
            ),
            partial=partial,
        )

    @classmethod
    def from_result(
        cls, result: GenerationResult, frame: Frame, *, partial: bool
    ) -> GenerationSummary:
        """Use the authoritative simulation timing and final fitness results."""
        return cls.from_frame(frame, partial=partial).model_copy(
            update={
                "elapsed_seconds": result.elapsed_seconds,
                "highest_fitness": result.highest_fitness,
                "average_fitness": result.average_fitness,
            }
        )


class RunMetadata(BaseModel):
    """Versioned run lifecycle metadata."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")
    format_version: Literal[1] = 1
    created_at: str
    status: Literal["running", "completed", "stopped", "failed", "interrupted"] = (
        "running"
    )
    finished_at: str | None = None
    error: str | None = None
