"""Coordinate agent movement, evaluation and population evolution."""

from collections.abc import Callable, Sequence
from math import atan2, degrees, hypot
from statistics import fmean
from time import perf_counter

import numpy as np
from tqdm import tqdm

from agent import Car
from config import Config, SimulationConfig
from environment import Track
from genetics import generate_population, new_generation
from physics import apply_step
from simulation.fitness import update_fitness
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
) -> SimulationResult:
    """Train successive populations on a shared, immutable track.

    Args:
        config: Validated application settings.
        track: Environment used by all generations.
        show_progress: Whether to display iteration progress bars.
        on_generation: Optional callback receiving each completed result.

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
    start_position, start_heading = _get_starting_pose(track)

    for generation in range(1, settings.generations + 1):
        generation_started = perf_counter()
        for agent in population:
            agent.reset()
            agent.update_coordinates(start_position)
            agent.state.current_heading = start_heading

        iterations = _run_generation(
            population, track, settings, generation, show_progress
        )
        result = _record_generation(
            population,
            generation,
            iterations,
            perf_counter() - generation_started,
            retain_routes=config.visualisation.show_environment,
        )
        results.append(result)
        if on_generation is not None:
            on_generation(result)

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
) -> int:
    """Run active agents until termination or the configured iteration limit.

    Args:
        population: Agents placed on the start line.
        track: Racing environment.
        settings: Movement and iteration settings.
        generation: One-based generation number.
        show_progress: Whether to display a progress bar.

    Returns:
        Number of completed simulation iterations.
    """
    active = list(population)
    iterations = 0
    for iteration in tqdm(
        range(settings.max_iterations),
        desc=f"Generation {generation}",
        disable=not show_progress,
    ):
        for agent in active:
            _step_agent(agent, track, settings, iteration)
        iterations += 1
        active = [
            agent
            for agent in active
            if not (agent.state.has_crashed or agent.state.is_finished)
        ]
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
        RuntimeError: If an active agent has not been placed on the track.
    """
    state = agent.state
    if state.location is None:
        raise RuntimeError("Active agent has no track location.")
    start = state.location.copy()
    decision = (
        agent.make_decision(track)
        if settings.use_neural_network
        else agent.make_random_decision(track, iteration)
    )
    if settings.use_physics:
        _ = apply_step(agent, track, decision)
    else:
        agent.update(decision)
        state.current_speed = max(0.0, state.current_speed)
        state.fuel_tank_volume = max(0.0, state.fuel_tank_volume)

    end = state.location

    if not track.is_move_valid(start, end):
        state.location = start
        _ = state.prev_location.pop()
        state.has_crashed = True
        state.current_speed = 0.0
        return

    update_fitness(state, track, start, end)
    if not state.is_finished and state.fuel_tank_volume <= 0:
        state.has_crashed = True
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
        elapsed_seconds=elapsed_seconds,
        best_agent=snapshot,
        routes=tuple(_snapshot_route(agent) for agent in population)
        if retain_routes
        else (),
    )


def _snapshot_route(agent: Car) -> tuple[tuple[int, int], ...]:
    """Copy an agent's route into immutable row-column pairs.

    Args:
        agent: Evaluated agent.

    Returns:
        Independent route snapshot.
    """
    return tuple((position[0], position[1]) for position in agent.state.prev_location)
