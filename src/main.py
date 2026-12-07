"""Train racing agents, or reopen a saved run in the unified dashboard."""

from argparse import ArgumentParser
from pathlib import Path
from signal import SIGINT, signal
from tempfile import TemporaryDirectory
from threading import Event

from config import Config, load_config
from config.logger import SELogger
from exceptions.base import SEError
from persistence import create_run, finish_run
from simulation.worker import execute_run


def _headless(config: Config, path: Path) -> None:
    """Train without importing Qt, saving partial progress on Ctrl+C."""
    pause = Event()
    stop = Event()

    def request_stop(signum: int, frame: object) -> None:
        stop.set()
        SELogger.info("Stopping and saving current generation…")

    previous = signal(SIGINT, request_stop)
    try:
        result = execute_run(config, path, pause, stop, show_progress=True)
        SELogger.info(f"Total time: {result.elapsed_seconds:.2f}s")
    finally:
        signal(SIGINT, previous)


def main(
    config_path: str | Path = "config.yml", *, headless: bool = False
) -> Path | None:
    """Start a new run and return its archive path when persistence is enabled."""
    config = load_config(config_path)
    use_gui = config.visualisation.enabled and not headless
    if use_gui:
        from visualisation.dashboard import launch_dashboard

    def run(path: Path) -> None:
        SELogger.info(f"Run directory: {path}")
        try:
            if use_gui:
                launch_dashboard(path, config)
            else:
                _headless(config, path)
        except BaseException as error:
            from persistence.run_reader import RunReader

            if RunReader(path).metadata().status == "running":
                finish_run(path, "failed", f"{type(error).__name__}: {error}")
            raise

    if config.persistence.enabled:
        path = create_run(config)
        run(path)
        return path
    # Historical navigation within the active window still requires temporary data.
    with TemporaryDirectory(prefix="survival-environment-") as temporary:
        run(create_run(config, Path(temporary)))
    return None


def cli() -> None:
    """Parse mutually exclusive new-run and historical viewing modes."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML configuration (default: config.yml)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--headless", action="store_true", help="Train without a dashboard"
    )
    mode.add_argument(
        "--view",
        type=Path,
        metavar="RUN_DIRECTORY",
        help="Reopen a saved run without training",
    )
    args = parser.parse_args()
    try:
        if args.view is not None:
            if args.config is not None:
                parser.error(
                    "--config cannot be used with --view; the saved configuration is used."
                )
            from visualisation.dashboard import launch_dashboard

            launch_dashboard(args.view.expanduser().resolve())
        else:
            main(args.config or "config.yml", headless=args.headless)
    except SEError as exc:
        exc.log()
        # REVIEW: Review this - raise SystemExit(1) from exc or None etc?
        raise SystemExit(1) from None
    except Exception as exc:  # noqa: BLE001
        SELogger.error("Unexpected application failure.", exc=exc)
        raise SystemExit(1) from None


if __name__ == "__main__":
    cli()
