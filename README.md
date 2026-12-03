# Survival Environment

A Python racing simulation that uses genetic algorithms to evolve agents and their feedforward neural networks on custom image-based tracks.

## Features

- Eight directional distance sensors and four movement outputs, with a configurable hidden layer.
- Fitness-based parent selection, crossover, mutation and elitism.
- Optional vehicle physics incorporating acceleration, braking, steering and surface friction.
- BMP and PNG tracks with ordered checkpoints, finish detection and full-path collision checks.
- YAML configuration validated using Pydantic.
- Matplotlib visualisations of agent routes and generation performance.

## Requirements

- Python 3.15 or later.
- [uv](https://docs.astral.sh/uv/) for environment and dependency management.
- A graphical environment if interactive plots are enabled.

## Setup

Install uv using Homebrew on Linux or macOS:

```bash
brew install uv
```

For other platforms, see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

From the repository root:

```bash
uv python install 3.15
uv sync --locked
```

uv creates the virtual environment and installs dependencies from `pyproject.toml` and `uv.lock`. Manual activation is not required. If the lockfile has not yet been generated, run `uv sync` instead and commit the resulting `uv.lock`.

## Running the Simulation

From the repository root, run:

```bash
uv run survival-environment
```

To use a different configuration file:

```bash
uv run survival-environment --config path/to/config.yml
```

Alternatively, run the Python entry point directly:

```bash
uv run python src/main.py
```

Generation statistics are printed during training. Requested plots are displayed after training completes.

## Configuration

Edit `config.yml` in the repository root. Relative track paths are resolved against the directory containing the YAML file. Omitted settings use the defaults defined in `src/config/models.py`.

The following example shows the current model defaults. Reduce population size, generations and iterations for quick development runs.

```yaml
simulation:
  population_size: 500
  generations: 20
  max_iterations: 1000
  use_neural_network: true
  use_physics: true

neural_network:
  hidden_size: 16
  activation: relu

genetics:
  keep_percentage: 40
  crossover_rate: 0.5
  mutation_intensity: 0.1
  mutation_rate: 0.03

environment:
  track_path: main_test_track.bmp

visualisation:
  show_graphs: true
  show_best_per_generation: true
  show_overall_best: true
  show_environment: false
```

- `keep_percentage` is a percentage in (0, 100]; crossover and mutation rates are probabilities between 0 and 1.
- `mutation_intensity` controls Gaussian neural parameter noise and the scale of physical attribute changes.
- Input and output sizes are fixed at eight and four respectively.
- Disable all four visualisation settings for a headless run. Enabling `show_environment` retains all agent routes and can increase memory usage considerably.

## Creating Tracks

Create a lossless BMP or PNG image using Microsoft Paint or another image editor. The loader reads the red channel as an exact 8-bit pixel code. Grayscale colours with matching RGB values are a convenient way to specify the codes.

| Pixel value | Meaning |
| --- | --- |
| 0 | Wall / out of bounds |
| 1 | Dry surface |
| 2 | Wet surface |
| 3 | Snow |
| 4 | Ice |
| 200 | Start line |
| 201–210 | Checkpoints 1–10 |
| 211 | Finish line |
| 255 | Standard road |

Every track must contain the start line, all ten checkpoints and the finish line. Other pixel values are rejected. Avoid antialiasing and lossy compression. Set `environment.track_path` to the image location.

## Repository Structure

```text
survival-environment/
├── src/
│   ├── agent/             # Agent behaviour, models and sensors
│   ├── neural_network/    # Feedforward network and activations
│   ├── environment/       # Track models, loading and collision detection
│   ├── genetics/          # Population evolution
│   ├── physics/           # Vehicle movement calculations
│   ├── config/            # YAML loading and validated settings
│   ├── simulation/        # Training lifecycle, fitness and result models
│   ├── visualisation/     # Track and statistics renderers
│   └── main.py            # Application entry point
├── config.yml
├── main_test_track.bmp    # Example track path; configurable
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```

Generated `.venv/`, `__pycache__/` and `*.egg-info/` directories should not be committed.

## Development

Add or remove dependencies with `uv add <package>` or `uv remove <package>`. Commit changes to both `pyproject.toml` and `uv.lock`.

If the project's test suite is present, run it from the repository root:

```bash
uv run python -m unittest discover -s tests
```

## Current Limitations

- Physics uses approximate simulation units and integer pixel positions, rather than a calibrated vehicle model.
- Fitness uses sequential checkpoint completion and straight-line proximity to the next checkpoint; completing the race awards 11 points. It is not a measurement of distance travelled along the track.
- Training is stochastic; there is no complete run-level seed or saved neural network checkpoint interface yet.
- Full-scale training and Python 3.15 integration still require verification.
