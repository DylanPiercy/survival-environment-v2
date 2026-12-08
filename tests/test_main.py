"""CLI argument handling without starting training.

Run with `uv run pytest tests/test_main.py`.
"""

from unittest.mock import patch

import pytest

from main import cli


@pytest.mark.parametrize(
    "arguments",
    [["--view", "run", "--config", "config.yml"], ["--view", "run", "--headless"]],
)
def test_incompatible_cli_options_exit_with_usage_error(arguments: list[str]) -> None:
    with (
        patch("sys.argv", ["survival-environment", *arguments]),
        pytest.raises(SystemExit) as captured,
    ):
        cli()

    assert captured.value.code == 2


def test_headless_cli_dispatches_to_main() -> None:
    with (
        patch(
            "sys.argv", ["survival-environment", "--headless", "--config", "test.yml"]
        ),
        patch("main.main") as run,
    ):
        cli()

    run.assert_called_once_with("test.yml", headless=True)
