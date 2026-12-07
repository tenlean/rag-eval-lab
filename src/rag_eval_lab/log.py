"""Logging setup and stage timing (N5).

Log lines are `key=value` pairs after the logger name, e.g.
`stage=save duration_ms=3.1`, so they're readable by people and easy to grep
or parse.
"""

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

PACKAGE_LOGGER = "rag_eval_lab"

logger = logging.getLogger(__name__)


def configure_logging(verbose: bool) -> None:
    """Send the package's logs to stderr: debug and above if verbose, otherwise warnings only."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    package_logger = logging.getLogger(PACKAGE_LOGGER)
    package_logger.handlers = [handler]
    package_logger.setLevel(logging.DEBUG if verbose else logging.WARNING)
    package_logger.propagate = False


@contextmanager
def timed(stage: str) -> Iterator[None]:
    """Log how long the wrapped block took, at debug level."""
    start = time.perf_counter()
    try:
        yield
    finally:
        duration_ms = (time.perf_counter() - start) * 1000
        logger.debug("stage=%s duration_ms=%.1f", stage, duration_ms)
