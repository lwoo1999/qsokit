"""RunDir.log as it was before the held file handle.

The body opens ``pipeline.log``, appends one line and closes it. Timestamps
and the printed line match ``RunDir.log``. Do not delete this module: the
byte-identity test and the benchmark both call it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path


def log_open_each_time(path: Path, msg: str) -> None:
    line = f"{datetime.now(UTC).isoformat()} {msg}"
    print(line, flush=True)
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
