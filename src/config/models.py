"""Validated settings for the survival environment."""

from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class _ConfigModel(BaseModel):
    """Common validation rules for configuration models."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        allow_inf_nan=False,
    )


class SimulationConfig(_ConfigModel):
    """Population, generation and movement settings."""

    population_size: int = Field(default=500, gt=0, strict=True)
    generations: int = Field(default=20, gt=0, strict=True)
    max_iterations: int = Field(default=1000, gt=0, strict=True)
    stationary_iterations: int = Field(default=100, ge=0, strict=True)
    stationary_distance: float = Field(default=1.0, gt=0, strict=True)
    use_neural_network: bool = Field(default=True, strict=True)
    use_physics: bool = Field(default=True, strict=True)


class NeuralNetworkConfig(_ConfigModel):
    """Configurable properties of the agent's neural network."""

    hidden_size: int = Field(default=16, gt=0, strict=True)
    activation: Literal["relu", "sigmoid"] = "relu"

    def population_settings(self) -> dict[str, int | str]:
        """Return network settings accepted by the existing agent factory.

        Returns:
            Hidden-layer size and activation using the current factory keys.
        """
        return {
            "n_h": self.hidden_size,
            "activation": self.activation,
        }


class GeneticsConfig(_ConfigModel):
    """Parent selection, crossover and per-parameter mutation settings."""

    keep_percentage: float = Field(default=10, gt=0, le=100, strict=True)
    crossover_rate: float = Field(default=0.0, ge=0, le=1, strict=True)
    mutation_intensity: float = Field(default=0.1, ge=0, strict=True)
    mutation_rate: float = Field(default=0.1, ge=0, le=1, strict=True)


class EnvironmentConfig(_ConfigModel):
    """Track image settings."""

    track_path: Path = Path("main_test_track.bmp")


class VisualisationConfig(_ConfigModel):
    """Dashboard and live refresh settings."""

    enabled: bool = Field(default=True, strict=True)
    live_updates: bool = Field(default=True, strict=True)
    refresh_rate: int = Field(default=10, ge=1, le=30, strict=True)
    # Accepted for compatibility with existing YAML and direct simulation calls.
    show_graphs: bool = Field(default=True, strict=True, exclude=True)
    show_best_per_generation: bool = Field(default=True, strict=True, exclude=True)
    show_overall_best: bool = Field(default=True, strict=True, exclude=True)
    show_environment: bool = Field(default=False, strict=True, exclude=True)


class PersistenceConfig(_ConfigModel):
    """Run archive and replay recording settings."""

    enabled: bool = Field(default=True, strict=True)
    output_directory: Path = Path("runs")
    save_agent_routes: bool = Field(default=True, strict=True)
    save_population: bool = Field(default=True, strict=True)
    recording_interval: int = Field(default=5, gt=0, strict=True)


class Config(_ConfigModel):
    """Complete application configuration, grouped by responsibility."""

    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    neural_network: NeuralNetworkConfig = Field(default_factory=NeuralNetworkConfig)
    genetics: GeneticsConfig = Field(default_factory=GeneticsConfig)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    visualisation: VisualisationConfig = Field(default_factory=VisualisationConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)
