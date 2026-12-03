"""Data models for inherited vehicle attributes and runtime state."""

from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
UnitFloat = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
PositiveInt = Annotated[int, Field(gt=0)]


class AgentAttributes(BaseModel):
    """Inherited vehicle characteristics used by evolution and physics.

    Attributes:
        mass: Vehicle mass excluding fuel.
        top_speed: Maximum vehicle speed.
        max_acceleration: Maximum acceleration per simulation step.
        max_braking: Maximum fractional braking strength.
        grip_strength: Fractional tyre grip strength.
        fuel_type: Type of fuel consumed by the vehicle.
        start_fuel_vol: Initial fuel tank volume.
        max_steering_angle: Maximum steering angle in degrees.
        wheel_base: Distance between the vehicle axles.
        view_range: Search limits for the random destination policy, ordered
            left, right, up and down.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    mass: PositiveFloat
    top_speed: PositiveFloat
    max_acceleration: PositiveFloat
    max_braking: UnitFloat
    grip_strength: UnitFloat
    fuel_type: Literal["petrol", "diesel"]
    start_fuel_vol: PositiveFloat
    max_steering_angle: Annotated[float, Field(gt=0, le=90)]
    wheel_base: PositiveFloat
    view_range: tuple[PositiveInt, PositiveInt, PositiveInt, PositiveInt] = (4, 4, 4, 4)


class AgentState(BaseModel):
    """Mutable runtime state for one agent in a generation.

    Attributes:
        current_heading: Current heading in degrees.
        current_speed: Current speed in legacy simulation units.
        fuel_tank_volume: Remaining fuel volume; may fall below zero on the
            final step before the simulation marks the agent as crashed.
        has_crashed: Whether the agent has crashed.
        is_finished: Whether the agent has finished.
        is_stationary: Whether the agent was stopped for insufficient movement.
        stationary_iterations: Steps since meaningful movement.
        stationary_anchor: Position from which movement is measured.
        fitness: Current fitness score.
        location: Continuous row-column position, or None before placement.
        prev_location: Recorded route, including the current position.
        checkpoints_passed: Indices of checkpoints crossed by the agent.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    current_heading: float = 0.0
    current_speed: float = 0.0
    fuel_tank_volume: float
    has_crashed: bool = False
    is_finished: bool = False
    is_stationary: bool = False
    stationary_iterations: int = 0
    stationary_anchor: tuple[float, float] | None = None
    fitness: float = 0.0
    location: list[float] | None = None
    prev_location: list[list[float]] = Field(default_factory=list)
    checkpoints_passed: list[int] = Field(default_factory=list)
