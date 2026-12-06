"""Read saved statistics and replay frames without executing training code."""

import json
from pathlib import Path
from shutil import copy2, rmtree
from tempfile import mkdtemp
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from config import load_config
from exceptions.errors import PersistenceError
from persistence.models import Frame, GenerationSummary, RunMetadata
from persistence.run_writer import write_json


class Replay:
    """One generation loaded lazily into memory for iteration navigation."""

    def __init__(self, path: Path, generation: int) -> None:
        self.generation = generation
        try:
            with np.load(path, allow_pickle=False) as archive:
                self.iterations = archive["iterations"]
                self.elapsed_seconds = archive["elapsed_seconds"]
                self.positions = archive["positions"]
                self.headings = archive["headings"]
                self.speeds = archive["speeds"]
                self.fitness = archive["fitness"]
                self.statuses = archive["statuses"]
                self.checkpoints = archive["checkpoints"]
                self.best_route = archive["best_route"]
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
            PersistenceError(f"Cannot load generation {generation}: {path}").raise_from(
                exc
            )

    def __len__(self) -> int:
        return len(self.iterations)

    def frame(self, index: int) -> Frame:
        """Return the recorded observations at a replay slider index."""
        return Frame(
            self.generation,
            int(self.iterations[index]),
            self.positions[index],
            self.headings[index],
            self.speeds[index],
            self.fitness[index],
            self.statuses[index],
            self.checkpoints[index],
            float(self.elapsed_seconds[index]),
        )

    def routes(self, index: int, agents: NDArray[np.intp]) -> NDArray[np.float64]:
        """Return sampled route history up to the selected frame."""
        return self.positions[: index + 1, agents, :].transpose(1, 0, 2)


class RunReader:
    """Open a versioned run directory and access committed generations."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.config = load_config(self.path / "config.yml")
        _ = self.metadata()

    def metadata(self) -> RunMetadata:
        try:
            return RunMetadata.model_validate_json(
                (self.path / "metadata.json").read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, ValidationError) as exc:
            PersistenceError(f"Cannot read run metadata: {self.path}").raise_from(exc)

    def summaries(self) -> list[GenerationSummary]:
        try:
            data = json.loads(
                (self.path / "statistics.json").read_text(encoding="utf-8")
            )
            if not isinstance(data, list):
                raise PersistenceError(
                    "Run statistics must contain a list of generations."
                )
            return [GenerationSummary.model_validate(item) for item in data]
        except (OSError, UnicodeError, ValueError) as exc:
            PersistenceError(f"Cannot read run statistics: {self.path}").raise_from(exc)

    def replay(self, generation: int) -> Replay:
        if generation not in {summary.generation for summary in self.summaries()}:
            raise PersistenceError(f"Generation {generation} has not been committed.")
        return Replay(
            self.path / "generations" / f"generation_{generation:04d}.npz", generation
        )

    def export(self, directory: Path) -> Path:
        """Save a portable copy of the committed run, even during active training.

        Args:
            directory: Parent directory for the exported run.

        Returns:
            Path to the exported archive. An in-progress export is marked
            interrupted because this copy has no associated training process.
        """
        try:
            directory = directory.expanduser().resolve()
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            PersistenceError(
                f"Cannot prepare export directory: {directory}"
            ).raise_from(exc)
        metadata = self.metadata()
        summaries = self.summaries()
        name = f"{self.path.name}_copy_{uuid4().hex[:8]}"
        destination = directory / name
        try:
            temporary = Path(mkdtemp(prefix=".export-", dir=directory))
        except OSError as exc:
            PersistenceError(f"Cannot prepare run export: {directory}").raise_from(exc)
        try:
            (temporary / "generations").mkdir()
            for name in ("config.yml", "track.bmp", "source.json"):
                copy2(self.path / name, temporary / name)
            for summary in summaries:
                filename = f"generation_{summary.generation:04d}.npz"
                copy2(
                    self.path / "generations" / filename,
                    temporary / "generations" / filename,
                )
            if metadata.status == "running":
                metadata = metadata.model_copy(
                    update={
                        "status": "interrupted",
                        "error": "Export of committed generations during training.",
                    }
                )
            write_json(temporary / "metadata.json", metadata.model_dump(mode="json"))
            write_json(
                temporary / "statistics.json",
                [item.model_dump(mode="json") for item in summaries],
            )
            temporary.rename(destination)
            return destination
        except BaseException as exc:
            rmtree(temporary, ignore_errors=True)
            if isinstance(exc, OSError):
                PersistenceError(f"Cannot export run: {self.path}").raise_from(exc)
            raise
