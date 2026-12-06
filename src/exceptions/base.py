"""Common interface for Survival Environment exceptions."""

import logging
from typing import Never


class SEError(Exception):
    """Abstract base exception for application-specific failures; never instantiate directly."""

    def __init__(self, *args: object) -> None:
        if type(self) is SEError:
            raise TypeError("SEError is abstract; use a concrete subclass.")
        super().__init__(*args)

    def raise_from(self, error: BaseException) -> Never:
        """Raise this exception with the original exception as its explicit cause.

        Args:
            error: Original exception, including its captured traceback.
        """
        raise self from error

    def log(self, warning: bool = False) -> None:
        """Log this exception and its traceback, including any chained causes.

        Args:
            warning: Use WARNING rather than ERROR severity when true.
        """
        logger = logging.getLogger("survival_environment")
        logger.log(
            logging.WARNING if warning else logging.ERROR,
            "%s",
            self,
            exc_info=(type(self), self, self.__traceback__),
        )
