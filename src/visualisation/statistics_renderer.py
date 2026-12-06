"""Render generation statistics independently of simulation execution."""

from collections.abc import Sequence
from itertools import pairwise
from math import isfinite
from typing import cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from exceptions.errors import VisualisationError
from persistence import Frame, GenerationSummary


def render_statistics(
    generations: Sequence[int],
    average_fitness: Sequence[float],
    highest_fitness: Sequence[float],
    finished_agents: Sequence[int],
) -> Figure:
    """Render fitness and completion statistics for each generation.

    Args:
        generations: Generation numbers in increasing order.
        average_fitness: Mean agent fitness per generation.
        highest_fitness: Highest agent fitness per generation.
        finished_agents: Number of agents finishing each generation.

    Returns:
        Matplotlib figure containing three charts, without displaying it.

    Raises:
        VisualisationError: If the series are empty, inconsistent or invalid.
    """
    if not len(generations) or not (
        len(generations)
        == len(average_fitness)
        == len(highest_fitness)
        == len(finished_agents)
    ):
        raise VisualisationError("Statistics must contain equally sized, non-empty series.")

    if any(number < 0 for number in generations) or any(
        first >= second for first, second in pairwise(generations)
    ):
        raise VisualisationError("Generation numbers must be non-negative and increasing.")

    if not all(isfinite(value) for value in (*average_fitness, *highest_fitness)):
        raise VisualisationError("Fitness values must be finite.")

    if any(count < 0 for count in finished_agents):
        raise VisualisationError("Finished agent counts cannot be negative.")

    figure = Figure(figsize=(15, 5), layout="constrained")
    axes = cast(Sequence[Axes], figure.subplots(1, 3))

    _ = figure.suptitle(  # pyright: ignore[reportUnknownMemberType]
        "Simulation Performance"
    )

    for axis, values, title, label in zip(
        axes,
        (average_fitness, highest_fitness, finished_agents),
        ("Average Fitness", "Highest Fitness", "Finished Agents"),
        ("Fitness", "Fitness", "Agents"),
        strict=True,
    ):
        _ = axis.plot(  # pyright: ignore[reportUnknownMemberType]
            generations, values, marker="o", markersize=3
        )
        _ = axis.set(title=title, xlabel="Generation", ylabel=label)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)  # pyright: ignore[reportUnknownMemberType]

    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    _ = axes[2].set_ylim(bottom=0)

    return figure


# The dashboard uses its own embedded figures, without pyplot window managers.
class GenerationCharts:
    """Fitness distribution and status counts at the selected iteration."""

    def __init__(self, figure: Figure) -> None:
        self.fitness, self.status = figure.subplots(2, 1)

    def update(self, frame: Frame) -> None:
        self.fitness.clear()
        self.fitness.hist(
            frame.fitness,
            bins=min(20, max(5, len(frame.fitness) // 5)),
            color="#2563eb",
        )
        self.fitness.set(
            title="Fitness Distribution", xlabel="Fitness", ylabel="Agents"
        )
        self.status.clear()
        counts = np.bincount(frame.statuses, minlength=4)
        self.status.barh(
            ["Active", "Crashed", "Finished", "Stationary"],
            counts,
            color=["#2563eb", "#dc2626", "#16a34a", "#9333ea"],
        )
        self.status.set(title="Agent Status", xlim=(0, max(1, len(frame.fitness))))
        self.status.invert_yaxis()


class OverallCharts:
    """Fitness, diversity, outcomes, duration and checkpoint trends."""

    def __init__(self, figure: Figure) -> None:
        self.axes = figure.subplots(2, 3).flatten()

    def update(
        self,
        summaries: Sequence[GenerationSummary],
        live: GenerationSummary | None = None,
    ) -> None:
        entries = list(summaries)
        if live is not None and (
            not entries or live.generation > entries[-1].generation
        ):
            entries.append(live)
        for axis in self.axes:
            axis.clear()
            axis.grid(alpha=0.2)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_xlabel("Generation")
        if not entries:
            return
        generations = [item.generation for item in entries]
        highest = [item.highest_fitness for item in entries]
        average = [item.average_fitness for item in entries]
        quantiles = np.asarray([item.fitness_quantiles for item in entries])
        self.axes[0].plot(
            generations, highest, label="Highest", marker="o", markersize=3
        )
        self.axes[0].plot(generations, average, label="Average")
        self.axes[0].plot(
            generations, np.maximum.accumulate(highest), "--", label="Best ever"
        )
        self.axes[0].set_title("Fitness")
        self.axes[0].legend(fontsize=8)
        self.axes[1].fill_between(
            generations, quantiles[:, 0], quantiles[:, 4], alpha=0.15, label="Range"
        )
        self.axes[1].fill_between(
            generations, quantiles[:, 1], quantiles[:, 3], alpha=0.4, label="Middle 50%"
        )
        self.axes[1].plot(generations, quantiles[:, 2], label="Median")
        self.axes[1].set_title("Fitness Distribution")
        self.axes[1].legend(fontsize=8)
        for name, label in [
            ("finished_agents", "Finished"),
            ("crashed_agents", "Crashed"),
            ("stationary_agents", "Stationary"),
            ("active_agents", "Active / timed out"),
        ]:
            self.axes[2].plot(
                generations, [getattr(item, name) for item in entries], label=label
            )
        self.axes[2].set_title("Agent Outcomes")
        self.axes[2].legend(fontsize=8)
        self.axes[3].plot(
            generations,
            [item.elapsed_seconds for item in entries],
            marker="o",
            markersize=3,
        )
        self.axes[3].set(title="Generation Duration", ylabel="Seconds")
        self.axes[4].plot(
            generations, [item.best_checkpoints for item in entries], label="Highest"
        )
        self.axes[4].plot(
            generations, [item.mean_checkpoints for item in entries], label="Average"
        )
        self.axes[4].set_title("Checkpoint Progression")
        self.axes[4].legend(fontsize=8)
        self.axes[5].plot(
            generations, [item.iterations for item in entries], marker="o", markersize=3
        )
        self.axes[5].set_title("Iterations per Generation")
