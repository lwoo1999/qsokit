"""Module-level SED workers for the process-pool regression test.

Spawned workers import this module by name. Keep the functions at module
level so they can be pickled.
"""

from __future__ import annotations

import os


def exit_fit(phot, *, include_cal):
    """Kill the worker without returning a row."""
    os._exit(1)


def raise_fit(phot, *, include_cal):
    """Per-source failure. The pool stays up and the row is checkpointed."""
    raise RuntimeError("fit blew up")
