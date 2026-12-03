"""Immutable snapshots of completed simulation generations."""

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from agent import AgentAttributes


class AgentAttributesSnapshot(AgentAttributes):
    """Immutable copy of inherited vehicle characteristics."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False
    )


class AgentResult(BaseModel):
    """Recorded performance and route of an evaluated agent."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False
    )

    fitness: float = Field(ge=0)
    finished: bool
    checkpoints_passed: tuple[int, ...]
    route: tuple[tuple[float, float], ...]
    attributes: AgentAttributesSnapshot


class GenerationResult(BaseModel):
    """Performance statistics and optional routes for one generation."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False
    )

    generation: int = Field(gt=0)
    iterations: int = Field(ge=0)
    average_fitness: float = Field(ge=0)
    highest_fitness: float = Field(ge=0)
    finished_agents: int = Field(ge=0)
    crashed_agents: int = Field(ge=0)
    stationary_agents: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(ge=0)
    best_agent: AgentResult
    routes: tuple[tuple[tuple[float, float], ...], ...] = ()


class SimulationResult(BaseModel):
    """Recorded results of a complete training run."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False
    )

    generations: tuple[GenerationResult, ...] = Field(min_length=1)
    best_agent: AgentResult
    best_generation: int = Field(gt=0)
    elapsed_seconds: float = Field(ge=0)
