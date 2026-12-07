"""Central application logging interface and handler configuration."""

import logging
import os
import sys
from threading import RLock
from typing import Never, TextIO

from config.log_formatter import ConsoleFormatter


class _ConsoleHandler(logging.StreamHandler):
    """Identify the console handler owned by the application."""


class SELogger:
    """Provide process-wide logging without requiring logger instances.

    Native logging records identify the calling module, function and line.
    Additional handlers can consume the same records independently.
    """

    LOGGER_NAME = "survival_environment"
    _logger = logging.getLogger(LOGGER_NAME)
    _lock = RLock()

    def __new__(cls) -> Never:
        """Prevent instantiation of this class."""
        raise TypeError("Use SELogger class methods directly.")

    @classmethod
    def configure(
        cls,
        *,
        level: int = logging.INFO,
        colour: bool | None = None,
        stream: TextIO | None = None,
    ) -> None:
        """Configure application-wide console logging.

        Replaces existing application console handlers without affecting
        additional handlers. Automatically detects colour support unless
        explicitly overridden.

        Args:
            level: Minimum logging severity.
            colour: Enable colours; None enables automatic detection.
            stream: Output stream; defaults to sys.stderr.
        """
        output = stream if stream is not None else sys.stderr

        # Determine whether to use colour in the output.
        use_colour: bool = (
            colour
            if colour is not None
            else (
                output.isatty()
                and "NO_COLOR" not in os.environ
                and os.environ.get("TERM") != "dumb"
            )
        )

        with cls._lock:
            cls._logger.setLevel(level)
            cls._logger.propagate = False

            # Remove existing application-owned console handlers.
            for handler in cls._logger.handlers[:]:
                if isinstance(handler, _ConsoleHandler):
                    cls._logger.removeHandler(handler)
                    handler.close()

            # Create and register the configured console handler.
            handler = _ConsoleHandler(output)
            handler.setFormatter(ConsoleFormatter(colour=use_colour))
            cls._logger.addHandler(handler)

    @classmethod
    def debug(cls, message: str, *args: object) -> None:
        """Log a diagnostic message."""
        cls._logger.debug(message, *args, stacklevel=2)

    @classmethod
    def info(cls, message: str, *args: object) -> None:
        """Log an informational message."""
        cls._logger.info(message, *args, stacklevel=2)

    @classmethod
    def warning(cls, message: str, *args: object) -> None:
        """Log a warning message."""
        cls._logger.warning(message, *args, stacklevel=2)

    @classmethod
    def error(cls, message: str, *args: object) -> None:
        """Log an error message."""
        cls._logger.error(message, *args, stacklevel=2)

    @classmethod
    def critical(cls, message: str, *args: object) -> None:
        """Log a critical failure."""
        cls._logger.critical(message, *args, stacklevel=2)

    @classmethod
    def exception(cls, error: BaseException, warning: bool = False) -> None:
        """Log an exception with its traceback and chained causes."""
        log = cls._logger.warning if warning else cls._logger.error
        log("%s", error, exc_info=error, stacklevel=3)


SELogger.configure()
