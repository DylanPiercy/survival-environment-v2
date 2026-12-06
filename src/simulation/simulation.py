"""Coordinate agent movement, evaluation and population evolution."""

from collections.abc import Callable, Sequence
from math import atan2, degrees, hypot
from statistics import fmean
from time import perf_counter

import numpy as np
from tqdm import tqdm

from agent import AgentState, Car
from config import Config, SimulationConfig
from environment import Track
from exceptions.errors import SimulationError
from genetics import generate_population, new_generation
from physics import apply_step
from simulation.fitness import apply_collision_penalty, update_fitness
from simulation.models import (
    AgentAttributesSnapshot,
    AgentResult,
    GenerationResult,
    SimulationResult,
)


def run_simulation(
    config: Config,
    track: Track,
    *,
    show_progress: bool = True,
    on_generation: Callable[[GenerationResult], None] | None = None,
    on_iteration: Callable[[int, int, Sequence[Car]], None] | None = None,
    should_continue: Callable[[], bool] | None = None,
    retain_routes: bool | None = None,
) -> SimulationResult:
    """Train successive populations on a shared, immutable track.

    Args:
        config: Validated application settings.
        track: Environment used by all generations.
        show_progress: Whether to display iteration progress bars.
        on_generation: Optional callback receiving each completed or stopped result.
        on_iteration: Observer called at placement and after each iteration.
        should_continue: Cooperative pause/stop check at iteration boundaries.
        retain_routes: Override retention of all routes in returned results.

    Returns:
        Historical statistics and the best evaluated agent snapshot.
    """
    started = perf_counter()
    settings = config.simulation
    genetics = config.genetics
    rng = np.random.default_rng()
    population = generate_population(
        settings.population_size, config.neural_network.population_settings()
    )
    results: list[GenerationResult] = []
    keep_routes = (
        config.visualisation.show_environment
        if retain_routes is None
        else retain_routes
    )
    start_position, start_heading = _get_starting_pose(track)

    for generation in range(1, settings.generations + 1):
        generation_started = perf_counter()
        for agent in population:
            agent.reset()
            agent.update_coordinates(start_position)
            agent.state.current_heading = start_heading

        iterations = _run_generation(
            population,
            track,
            settings,
            generation,
            show_progress,
            on_iteration=on_iteration,
            should_continue=should_continue,
        )
        result = _record_generation(
            population,
            generation,
            iterations,
            perf_counter() - generation_started,
            retain_routes=keep_routes,
        )
        results.append(result)
        if on_generation is not None:
            on_generation(result)

        if should_continue is not None and not should_continue():
            break
        if generation < settings.generations:
            population = new_generation(
                population,
                genetics.keep_percentage,
                genetics.crossover_rate,
                genetics.mutation_intensity,
                genetics.mutation_rate,
                rng=rng,
            )

    best = max(results, key=lambda result: result.highest_fitness)
    return SimulationResult(
        generations=tuple(results),
        best_agent=best.best_agent,
        best_generation=best.generation,
        elapsed_seconds=perf_counter() - started,
    )


def _get_starting_pose(track: Track) -> tuple[tuple[int, int], float]:
    """Determine a consistent starting position and heading for the track.

    Args:
        track: Racing environment containing the start and first checkpoint.

    Returns:
        A start-line pixel nearest its centre and a heading towards the first
        checkpoint, in the physics engine's row-column angle convention.
    """
    start_center = track.checkpoint_centers[0]
    start_position = min(
        track.start_line,
        key=lambda position: hypot(
            position[0] - start_center[0], position[1] - start_center[1]
        ),
    )
    first_checkpoint = track.checkpoint_centers[1]
    row_delta = first_checkpoint[0] - start_position[0]
    column_delta = first_checkpoint[1] - start_position[1]
    start_heading = degrees(atan2(column_delta, row_delta)) % 360
    return start_position, start_heading


def _run_generation(
    population: Sequence[Car],
    track: Track,
    settings: SimulationConfig,
    generation: int,
    show_progress: bool,
    *,
    on_iteration: Callable[[int, int, Sequence[Car]], None] | None = None,
    should_continue: Callable[[], bool] | None = None,
) -> int:
    """Run active agents until termination or the configured iteration limit.

    Args:
        population: Agents placed on the start line.
        track: Racing environment.
        settings: Movement and iteration settings.
        generation: One-based generation number.
        show_progress: Whether to display a progress bar.
        on_iteration: Observer of the current population.
        should_continue: Cooperative execution control.

    Returns:
        Number of completed simulation iterations.
    """
    active = list(population)
    iterations = 0
    if on_iteration is not None:
        on_iteration(generation, iterations, population)
    for iteration in tqdm(
        range(settings.max_iterations),
        desc=f"Generation {generation}",
        disable=not show_progress,
    ):
        if should_continue is not None and not should_continue():
            break
        for agent in active:
            _step_agent(agent, track, settings, iteration)
        iterations += 1
        active = [
            agent
            for agent in active
            if not (
                agent.state.has_crashed
                or agent.state.is_finished
                or agent.state.is_stationary
            )
        ]
        if on_iteration is not None:
            on_iteration(generation, iterations, population)
        if not active:
            break
    return iterations


def _step_agent(
    agent: Car, track: Track, settings: SimulationConfig, iteration: int
) -> None:
    """Apply one movement and resolve collision, progression and fuel status.

    Args:
        agent: Active racing agent.
        track: Racing environment.
        settings: Movement settings.
        iteration: Zero-based iteration number.

    Raises:
        SimulationError: If an active agent has not been placed on the track.
    """
    state = agent.state
    if state.location is None:
        raise SimulationError("Active agent has no track location.")
    start = state.location.copy()
    decision = (
        agent.make_decision(track)
        if settings.use_neural_network
        else agent.make_random_decision(track, iteration)
    )
    _ = apply_step(agent, track, decision, use_physics=settings.use_physics)

    end = state.location

    if not track.is_move_valid(start, end):
        state.location = start
        _ = state.prev_location.pop()
        state.has_crashed = True
        state.current_speed = 0.0
        apply_collision_penalty(state)
        return

    update_fitness(state, track, start, end)
    if not state.is_finished and state.fuel_tank_volume <= 0:
        state.has_crashed = True
        state.current_speed = 0.0
    if not state.is_finished and not state.has_crashed:
        _check_stationary(state, start, end, settings)


def _check_stationary(
    state: AgentState,
    start: Sequence[float],
    end: Sequence[float],
    settings: SimulationConfig,
) -> None:
    """Stop agents that remain within a small radius for too many steps.

    Args:
        state: Mutable agent runtime state.
        start: Position before the current movement.
        end: Valid position after the current movement.
        settings: Stationary detection thresholds.
    """
    if settings.stationary_iterations == 0:
        return

    anchor = state.stationary_anchor
    if anchor is None:
        anchor = (start[0], start[1])
        state.stationary_anchor = anchor

    distance = hypot(end[0] - anchor[0], end[1] - anchor[1])
    if distance >= settings.stationary_distance:
        state.stationary_anchor = (end[0], end[1])
        state.stationary_iterations = 0
        return

    state.stationary_iterations += 1
    if state.stationary_iterations >= settings.stationary_iterations:
        state.is_stationary = True
        state.current_speed = 0.0


def _record_generation(
    population: Sequence[Car],
    generation: int,
    iterations: int,
    elapsed_seconds: float,
    *,
    retain_routes: bool,
) -> GenerationResult:
    """Snapshot generation statistics before breeding the next population.

    Args:
        population: Evaluated agents.
        generation: One-based generation number.
        iterations: Completed iterations.
        elapsed_seconds: Time spent preparing and running the generation.
        retain_routes: Whether to retain every agent's recorded route.

    Returns:
        Independent generation result.
    """
    best = max(population, key=lambda agent: agent.state.fitness)
    snapshot = AgentResult(
        fitness=best.state.fitness,
        finished=best.state.is_finished,
        checkpoints_passed=tuple(best.state.checkpoints_passed),
        route=_snapshot_route(best),
        attributes=AgentAttributesSnapshot.model_validate(best.attributes.model_dump()),
    )
    return GenerationResult(
        generation=generation,
        iterations=iterations,
        average_fitness=fmean(agent.state.fitness for agent in population),
        highest_fitness=snapshot.fitness,
        finished_agents=sum(agent.state.is_finished for agent in population),
        crashed_agents=sum(agent.state.has_crashed for agent in population),
        stationary_agents=sum(agent.state.is_stationary for agent in population),
        elapsed_seconds=elapsed_seconds,
        best_agent=snapshot,
        routes=tuple(_snapshot_route(agent) for agent in population)
        if retain_routes
        else (),
    )


def _snapshot_route(agent: Car) -> tuple[tuple[float, float], ...]:
    """Copy an agent's route into immutable row-column pairs.

    Args:
        agent: Evaluated agent.

    Returns:
        Independent route snapshot.
    """
    return tuple((position[0], position[1]) for position in agent.state.prev_location)
