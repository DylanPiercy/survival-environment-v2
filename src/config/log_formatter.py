"""Human-readable console formatting for application log records."""

import logging


class ConsoleFormatter(logging.Formatter):
    """Format records consistently, optionally colouring their severity labels."""

    _RESET = "\033[0m"
    _COLOURS = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;31m",
    }

    def __init__(self, *, colour: bool = False) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | %(component)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        self._colour = colour

    def format(self, record: logging.LogRecord) -> str:
        """Format a copy so other handlers receive unmodified record fields."""
        formatted_record = logging.makeLogRecord(record.__dict__.copy())
        formatted_record.component = record.module
        if self._colour and record.levelno in self._COLOURS:
            formatted_record.levelname = (
                f"{self._COLOURS[record.levelno]}{record.levelname:<8}{self._RESET}"
            )
        return super().format(formatted_record)
