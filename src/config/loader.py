"""Load and validate YAML configuration files."""

from pathlib import Path
from typing import cast

import yaml
from pydantic import ValidationError

from config.models import Config


def load_config(config_path: str | Path = "config.yml") -> Config:
    """Load application settings and resolve the track image path.

    Relative track paths are resolved against the YAML file's directory.
    Omitted settings use the defaults defined by the configuration models.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Validated configuration with an absolute track path.

    Raises:
        OSError: If the configuration file cannot be read.
        TypeError: If the YAML root is not a mapping.
        ValueError: If YAML is invalid or configuration validation fails.
    """
    path = Path(config_path).expanduser().resolve()

    try:
        with path.open(encoding="utf-8") as config_file:
            settings = cast(object, yaml.safe_load(config_file))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error

    if settings is None:
        settings = {}

    if not isinstance(settings, dict):
        raise TypeError(f"Configuration must be a YAML mapping: {path}")

    try:
        config = Config.model_validate(settings)
    except ValidationError as error:
        raise ValueError(f"Invalid configuration in {path}:\n{error}") from error

    track_path = config.environment.track_path.expanduser()
    if not track_path.is_absolute():
        track_path = path.parent / track_path

    environment = config.environment.model_copy(
        update={"track_path": track_path.resolve()}
    )

    output_directory = config.persistence.output_directory.expanduser()
    if not output_directory.is_absolute():
        output_directory = path.parent / output_directory
    persistence = config.persistence.model_copy(
        update={"output_directory": output_directory.resolve()}
    )
    return config.model_copy(update={"environment": environment, "persistence": persistence})
