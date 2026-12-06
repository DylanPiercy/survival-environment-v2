"""Write portable, independently reopenable runs using atomic file replacement."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from shutil import rmtree
from typing import Any
from uuid import uuid4

import numpy as np
import yaml
from PIL import Image
from pydantic import ValidationError

from agent import Car
from config import Config
from exceptions.errors import PersistenceError, TrackValidationError
from persistence.models import Frame, GenerationSummary, RunMetadata
from simulation import GenerationResult


def _atomic_bytes(path: Path, data: bytes) -> None:
    """Publish a complete file without exposing partially written contents."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    """Atomically publish JSON metadata or statistics."""
    try:
        _atomic_bytes(
            path, json.dumps(value, indent=2, allow_nan=False).encode("utf-8")
        )
    except (OSError, TypeError, ValueError) as exc:
        PersistenceError(f"Cannot write JSON: {path}").raise_from(exc)


def create_run(config: Config, directory: Path | None = None) -> Path:
    """Create a unique run archive and copy the effective configuration and track."""
    parent = config.persistence.output_directory if directory is None else directory
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + uuid4().hex[:8]
    path = parent / name
    try:
        parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
    except OSError as exc:
        PersistenceError(f"Cannot create run directory: {path}").raise_from(exc)
    try:
        (path / "generations").mkdir()
        # Copy the actual track pixels into a portable lossless BMP, including PNG inputs.
        with Image.open(config.environment.track_path) as image:
            if image.format not in {"BMP", "PNG"}:
                raise TrackValidationError(
                    "Track images must be lossless BMP or PNG files."
                )
            image.convert("RGB").save(path / "track.bmp")
        saved_config = config.model_dump(mode="json")
        # Archive is self-contained; the original path is recorded separately.
        saved_config["environment"]["track_path"] = "track.bmp"
        _atomic_bytes(
            path / "config.yml",
            yaml.safe_dump(saved_config, sort_keys=False).encode("utf-8"),
        )
        write_json(
            path / "source.json", {"track_path": str(config.environment.track_path)}
        )
        write_json(path / "statistics.json", [])
        write_json(
            path / "metadata.json",
            RunMetadata(created_at=datetime.now(UTC).isoformat()).model_dump(
                mode="json"
            ),
        )
    except BaseException as exc:
        # REVIEW: Should this just catch an OSError?
        rmtree(path, ignore_errors=True)
        if isinstance(exc, OSError):
            PersistenceError(f"Cannot initialise run archive: {path}").raise_from(exc)
        raise
    return path


def finish_run(path: Path, status: str, error: str | None = None) -> None:
    """Update the run lifecycle after completion, cancellation or failure."""
    try:
        metadata = RunMetadata.model_validate_json((path / "metadata.json").read_text())
        updated = RunMetadata.model_validate(
            {
                **metadata.model_dump(),
                "status": status,
                "finished_at": datetime.now(UTC).isoformat(),
                "error": error,
            }
        )
    except (OSError, UnicodeError, ValidationError) as exc:
        PersistenceError(f"Cannot update run metadata: {path}").raise_from(exc)
    write_json(path / "metadata.json", updated.model_dump(mode="json"))


class RunWriter:
    """Collect sampled frames for one generation and commit completed results."""

    def __init__(self, path: Path, config: Config) -> None:
        self.path = path
        self.config = config
        self.frames: list[Frame] = []
        self.summaries: list[GenerationSummary] = []

    def record(self, frame: Frame, *, final: bool = False) -> None:
        """Retain configured replay samples, always including the final frame."""
        if self.frames and self.frames[-1].iteration == frame.iteration:
            self.frames[-1] = frame
            return
        if not self.config.persistence.save_agent_routes:
            self.frames[:] = [frame]
        elif final or frame.iteration % self.config.persistence.recording_interval == 0:
            self.frames.append(frame)

    def commit(
        self,
        result: GenerationResult,
        frame: Frame,
        population: Sequence[Car],
        *,
        partial: bool,
    ) -> GenerationSummary:
        """Save a generation before publishing its summary to readers."""
        self.record(frame, final=True)
        arrays: dict[str, Any] = {
            "iterations": np.asarray(
                [item.iteration for item in self.frames], dtype=np.int64
            ),
            "elapsed_seconds": np.asarray(
                [item.elapsed_seconds for item in self.frames]
            ),
            "best_route": np.asarray(result.best_agent.route, dtype=np.float64).reshape(
                -1, 2
            ),
        }
        for name in (
            "positions",
            "headings",
            "speeds",
            "fitness",
            "statuses",
            "checkpoints",
        ):
            arrays[name] = np.stack([getattr(item, name) for item in self.frames])
        if self.config.persistence.save_population:
            for layer in range(2):
                arrays[f"weights_{layer}"] = np.stack(
                    [agent.brain.weights[layer] for agent in population]
                )
                arrays[f"bias_{layer}"] = np.stack(
                    [agent.brain.bias[layer] for agent in population]
                )
            arrays["attributes_json"] = np.asarray(
                [agent.attributes.model_dump_json() for agent in population]
            )
        path = self.path / "generations" / f"generation_{result.generation:04d}.npz"
        temporary = path.with_suffix(".npz.tmp")
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            temporary.replace(path)
        except OSError as exc:
            PersistenceError(
                f"Cannot save generation {result.generation}: {path}"
            ).raise_from(exc)
        finally:
            temporary.unlink(missing_ok=True)
        summary = GenerationSummary.from_result(result, frame, partial=partial)
        self.summaries.append(summary)
        write_json(
            self.path / "statistics.json",
            [item.model_dump(mode="json") for item in self.summaries],
        )
        self.frames.clear()
        return summary
