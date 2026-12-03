"""Launch the survival environment using a YAML configuration file."""

from argparse import ArgumentParser
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt

from config import VisualisationConfig, load_config
from environment import Track
from simulation import GenerationResult, SimulationResult, run_simulation
from visualisation import render_statistics, render_track


def main(config_path: str | Path = "config.yml") -> SimulationResult:
    """Load settings, execute training and display requested results.

    Args:
        config_path: YAML configuration file.

    Returns:
        Completed simulation results.
    """
    config = load_config(config_path)
    track = Track(config.environment.track_path)
    result = run_simulation(config, track, on_generation=_print_generation)
    print(
        f"Best fitness: {result.best_agent.fitness:.3f} (generation {result.best_generation})"
    )
    print(f"Total time: {result.elapsed_seconds:.2f}s")
    _show_results(track, result, config.visualisation)
    return result


def _print_generation(result: GenerationResult) -> None:
    """Print statistics for a completed generation.

    Args:
        result: Generation statistics.
    """
    print(
        f"Generation {result.generation}:",
        f"best={result.highest_fitness:.3f},",
        f"average={result.average_fitness:.3f},",
        f"finished={result.finished_agents},",
        f"crashed={result.crashed_agents},",
        f"stationary={result.stationary_agents},",
        f"time={result.elapsed_seconds:.2f}s",
    )


def _show_results(
    track: Track, result: SimulationResult, settings: VisualisationConfig
) -> None:
    """Render requested routes and statistics after training.

    Args:
        track: Original racing environment.
        result: Completed simulation results.
        settings: Visualisation options.
    """
    if settings.show_environment:
        for generation in result.generations:
            _ = render_track(
                track,
                generation.routes,
                title=f"Generation {generation.generation} — all routes",
            )
    if settings.show_best_per_generation:
        for generation in result.generations:
            _ = render_track(
                track,
                (generation.best_agent.route,),
                title=f"Generation {generation.generation} — best agent",
            )
    if settings.show_overall_best:
        _ = render_track(track, (result.best_agent.route,), title="Overall best agent")
    if settings.show_graphs:
        _ = render_statistics(
            [item.generation for item in result.generations],
            [item.average_fitness for item in result.generations],
            [item.highest_fitness for item in result.generations],
            [item.finished_agents for item in result.generations],
        )
    if any(
        (
            settings.show_environment,
            settings.show_best_per_generation,
            settings.show_overall_best,
            settings.show_graphs,
        )
    ):
        plt.show()  # pyright: ignore[reportUnknownMemberType]


def cli() -> None:
    """Parse command-line arguments and launch the simulation."""
    parser = ArgumentParser(description=__doc__)
    _ = parser.add_argument(
        "--config", default="config.yml", help="Path to YAML configuration"
    )
    _ = main(cast(str, parser.parse_args().config))


if __name__ == "__main__":
    cli()
