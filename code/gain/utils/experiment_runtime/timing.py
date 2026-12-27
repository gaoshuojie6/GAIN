"""Local timing for a new run, without writing machine or job metadata."""
from contextlib import contextmanager
import logging
import time

@contextmanager
def record_stage(path, stage, *, synchronize=None, **metadata):
    start = time.perf_counter()
    try:
        yield
    finally:
        if synchronize:
            synchronize()
        logging.debug("%s: %.2fs", stage, time.perf_counter() - start)
