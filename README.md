# Survival Environment

A neural-network and genetic-algorithm racing simulation with an integrated desktop dashboard, live training updates, persistent run archives and historical replay.

## Setup

Requires Python 3.15 and uv. The Qt dashboard uses PySide6 Essentials 6.12 or newer. A working graphical desktop is required for GUI mode.

```bash
uv python install 3.15
uv sync
```

Run `uv sync` rather than `uv sync --locked` the first time because the dependency specification has changed. Commit the updated `uv.lock` generated on your machine.

The supplied `config.example.yml` and `tracks/training_track.bmp` are ready to use. To preserve your own simulation settings, merge just the `visualisation` and `persistence` sections into your existing `config.yml` instead of replacing it.

## Commands

```bash
# New training run with live dashboard
uv run survival-environment --config config.example.yml

# New run using your existing config.yml
uv run survival-environment

# Train and save without a GUI
uv run survival-environment --headless --config config.example.yml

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

```yaml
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

Relative track and output-directory paths are resolved against the configuration file's directory. The old `show_graphs`, `show_best_per_generation`, `show_overall_best` and `show_environment` keys are accepted for compatibility but no longer control the dashboard. Use `visualisation.enabled: false` or `--headless` instead.

`recording_interval` controls replay sampling independently of wall-clock rendering. The first and last frame are always stored when route recording is enabled. Set it to `1` for every iteration. The generation winner's full route is always retained. Disabling `save_agent_routes` retains the final frame and winner's full route only; other agents cannot be replayed. Disabling `save_population` omits neural-network weights, biases and inherited vehicle characteristics. These arrays are for analysis, not recovery of interrupted training.

Disabling `persistence.enabled` uses a temporary archive while the dashboard is open; it is deleted on exit. Save a copy before closing if you want to retain it.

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
├── genetics/
├── neural_network/
├── physics/
├── persistence/           # archive models, writer, reader
├── simulation/            # engine, fitness, result models, worker
├── visualisation/         # dashboard, generation viewer, embedded renderers
└── main.py                # CLI and run orchestration
```

## Tests

```bash
uv run --with pytest python -m pytest -q tests
```

The Qt smoke test uses an offscreen platform and is skipped if PySide6 is unavailable. The remaining tests exercise persistence, process spawning, simulation, rendering, fitness, genetics, sensors, configuration and track validation. For interactive GUI testing, run a small training configuration on your desktop.
