# Survival Environment V2

A neuro-evolution racing simulation in which autonomous agents learn to navigate custom tracks using genetic algorithms and feed-forward neural networks. Includes an integrated desktop dashboard, live training updates, persistent run archives and historical replay.

Agents use eight heading-relative distance sensors and a normalised speed input to produce continuous steering and acceleration/braking commands. Fitness rewards ordered checkpoint progression using track-aware shortest-path distances. One elite agent is preserved each generation; other offspring are produced through selection, optional crossover and mutation. Training does not use backpropagation. A completed race currently earns 11 fitness points, with no additional reward for faster completion.

## Setup

Requires Python 3.15 and uv. The Qt dashboard uses PySide6 Essentials 6.12 or newer. A working graphical desktop is required for GUI mode.

```bash
uv python install 3.15
uv sync
```

For development and testing, install the optional `dev` extra:

```bash
uv sync --extra dev
```

Commit `uv.lock` whenever dependencies change. The package is `survival-environment-v2`; the command remains `survival-environment`. The runtime uses NumPy, Numba, Pydantic, Pillow, PyYAML, tqdm, Matplotlib and PySide6 Essentials.

Create or update `config.yml` with the path to a valid track image before starting a run.

## Commands

```bash
# New training run with live dashboard
uv run survival-environment --config config.yml

# New run using the default config.yml
uv run survival-environment

# Train and save without a GUI
uv run survival-environment --headless --config config.yml

# View a previous run without starting training
uv run survival-environment --view runs/<run-directory>
```

Use a small population and iteration count for a first smoke test. `--view` uses the configuration and copied track in the run directory. The dashboard never starts training in view mode.

## Dashboard

- **Generation Viewer:** track with selectable best/top ten/all/individual agents, route overlays, sensor rays, pan/zoom, fitness distribution, status counts, generation navigation, and a recorded-iteration replay slider. Follow mode switches to the latest generation automatically. Turning it off keeps the chosen historical generation and iteration stable as training continues. Historical best/top-ten selections use final fitness so the same agents remain selected throughout playback.
- **Overall Statistics:** highest, average and best-ever fitness; fitness quantiles; agent outcomes; checkpoint progression; generation duration; iteration counts. A running generation is provisional until committed.
- **Configuration:** read-only effective configuration used for the archived run.
- **Controls:** pause/resume an active worker, stop and save a partial generation, or save a portable copy of committed results. Closing a training window asks whether to stop and save first. Closing a historical window does not change the archived run.

Training runs in a separate spawned process. Live frames are published at a maximum of `refresh_rate` updates per second, while live charts are throttled to approximately two updates per second. The queue is bounded and disposable; saved replay samples do not depend on the live queue. Large all-agent overlays are downsampled for display only. Pause/stop requests are cooperative at iteration boundaries; expensive track preprocessing or an in-progress iteration may take time to finish. Generation durations include paused wall-clock time.

## Configuration

The following shows the model defaults. Omitted settings use these defaults; unknown settings and invalid values are rejected. Change `environment.track_path` to your own track.

```yaml
simulation:
  population_size: 500
  generations: 20
  max_iterations: 1000
  stationary_iterations: 100
  stationary_distance: 1.0
  use_neural_network: true
  use_physics: true

neural_network:
  hidden_size: 16
  activation: relu

genetics:
  keep_percentage: 10
  crossover_rate: 0.0
  mutation_intensity: 0.1
  mutation_rate: 0.1

environment:
  track_path: main_test_track.bmp

visualisation:
  enabled: true
  live_updates: true
  refresh_rate: 10

persistence:
  enabled: true
  output_directory: runs
  save_agent_routes: true
  save_population: true
  recording_interval: 5
```

Relative track and output-directory paths are resolved against the configuration file's directory. The old `show_graphs`, `show_best_per_generation`, `show_overall_best` and `show_environment` keys are accepted for compatibility but no longer control the dashboard (`show_environment` still provides a route-retention fallback for direct simulation calls). Use `visualisation.enabled: false` or `--headless` instead.

`stationary_iterations: 0` disables stationary detection. The hidden activation can be `relu` or `sigmoid`. Mutation rate is a per-parameter probability; mutation intensity controls the magnitude of changes. Parent selection percentage is independent of the single preserved elite. `refresh_rate` accepts 1–30.

`recording_interval` controls replay sampling independently of wall-clock rendering. The first and last frame are always stored when route recording is enabled. Set it to `1` for every iteration. The generation winner's full route is always retained. Disabling `save_agent_routes` retains the final frame and winner's full route only; other agents cannot be replayed. Disabling `save_population` omits neural-network weights, biases and inherited vehicle characteristics. These arrays are for analysis, not recovery of interrupted training.

Disabling `persistence.enabled` uses a temporary archive while the dashboard is open; it is deleted on exit. Save a copy before closing if you want to retain it.

## Track Creation

Use lossless BMP or PNG images with exact pixel values in the red channel. Grayscale pixels (equal red, green and blue channels) are recommended; avoid anti-aliasing.

| Pixel value | Meaning |
| --- | --- |
| 0 | Wall / out of bounds |
| 1–4 | Dry, wet, snow and ice surfaces |
| 200 | Start |
| 201–210 | Ordered checkpoints |
| 211 | Finish |
| 255 | Standard road |

Every marker must exist as a single connected region. Consecutive markers must be reachable without crossing blocking markers or cutting diagonally through walls. All agents start at the same position and heading. Positions are continuous `(row, column)` coordinates, with heading 0 pointing down and 90 pointing right.

## Run Archive Format

```text
runs/<timestamp>_<unique-id>/
├── config.yml           # effective configuration, portable track reference
├── source.json          # original track path
├── metadata.json        # format version, lifecycle state and error information
├── track.bmp            # independent lossless copy of the input track
├── statistics.json      # committed generation summaries
└── generations/
    ├── generation_0001.npz
    └── generation_0002.npz
```

The compressed NPZ generation file contains iterations, elapsed seconds, row-column positions, headings, speeds, fitness, statuses, checkpoint counts, the full winner route and optional neural-network/population attributes. Agent indices are stable within each generation. Position, heading and fitness are stored as float64. Replay arrays can be read using `numpy.load(..., allow_pickle=False)`.

Generation files are atomically published before their summaries become visible. Readers only open committed generations. An ordinary Stop or confirmed window close saves the partial generation, labelled `partial`. A process crash or forced termination can lose the current uncommitted generation but does not invalidate previously committed ones. A standalone viewer of a run left with `running` metadata cannot determine whether its original process still exists. Saving a copy during training exports only committed generations and marks the copy interrupted. Interrupted training cannot be resumed; there is no `--resume` command.

## Source Layout

```text
src/
├── agent/
├── config/
├── environment/
├── exceptions/            # application exception hierarchy
├── genetics/
├── neural_network/
├── physics/
├── persistence/           # archive models, writer, reader
├── simulation/            # engine, fitness, result models, worker
├── visualisation/         # dashboard, generation viewer, embedded renderers
└── main.py                # CLI and run orchestration
```

## Tests

Install the development extra once, then run pytest from the repository root:

```bash
uv sync --extra dev
uv run pytest
```

The `tests/` directory mirrors `src/`, with 29 test modules covering the CLI, agents, sensors, configuration, logging, exceptions, environment, genetics, neural networks, physics, persistence, simulation and visualisation. Shared fixtures are in `tests/conftest.py`, reusable data factories in `tests/factories.py`, and figure cleanup in `tests/visualisation/conftest.py`.

Tests create their own synthetic tracks and temporary archives. No external tracks or saved runs are needed. Qt tests use the offscreen platform and are skipped if PySide6 is unavailable. Integration tests cover full simulations, archives, spawned workers and dashboard navigation.

### Running selected tests

```bash
uv run pytest tests/agent
uv run pytest tests/agent/test_sensors.py
uv run pytest -k sensor
uv run pytest -m "not integration"
uv run pytest -m integration
```

### Output and diagnostics

| Command | Purpose |
| --- | --- |
| `uv run pytest -q` | Quiet output |
| `uv run pytest -v` | Individual test names and results |
| `uv run pytest -vv -ra` | Detailed results and extra summary information |
| `uv run pytest -s` | Disable output capture (show live stdout/stderr) |
| `uv run pytest -vv -s --tb=long -ra` | Verbose results, live output and long failure tracebacks |
| `uv run pytest -x` | Stop at the first failure |
| `uv run pytest --durations=10` | Report the ten slowest test durations |
| `uv run pytest --collect-only` | List tests without running them |
| `uv run pytest --help` | List all supported options |

Pytest supports these flags directly; no custom scripts or additional dependencies are needed. If the development extra has not been installed, use `uv run --extra dev pytest` instead.

The `integration` marker is registered by the root test configuration. For manual GUI testing, run a small training configuration on a graphical desktop and check live updates, pause/stop, export and historical replay.
