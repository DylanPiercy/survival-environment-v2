"""Common interface for Survival Environment exceptions."""

from typing import Never


class SEError(Exception):
    """Abstract base exception for application-specific failures; never instantiate directly."""

    def __init__(
        self,
        message: str,
        warning: bool = False,
        traceback: bool = False,
    ) -> None:
        if type(self) is SEError:
            raise TypeError("SEError is abstract; use a concrete subclass.")

        super().__init__(message)
        self.warning = warning
        self.traceback = traceback

    def raise_from(self, error: BaseException) -> Never:
        """Raise this exception while preserving the original cause.

        Args:
            error: Original exception and its traceback.
        """
        self.traceback = True
        raise self from error

    def log(self) -> None:
        """Log this exception, its traceback and any chained causes."""
        from config.logger import SELogger

        log = SELogger.warning if self.warning else SELogger.error
        log(str(self), exc=self if self.traceback else None)
