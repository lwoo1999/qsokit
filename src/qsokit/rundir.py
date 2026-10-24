"""Versioned run directory.

Project identity is not defined here. A subclass supplies it through
``config_metadata`` and ``strict_counts_default``; the base class writes
``config.json``, ``assertions.json`` and ``logs/pipeline.log`` and stamps the
timestamp and hostname itself.

Choosing ``runs/<id>`` and writing the project config is left to the
analysis repository.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path


def evaluate(name: str, expected, got, tol) -> dict:
    if tol == 0:
        ok = got == expected
    else:
        ok = abs(got - expected) <= tol
    return {
        "name": name,
        "expected": expected,
        "got": got,
        "tol": tol,
        "ok": bool(ok),
    }


class RunDir:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "logs").mkdir(exist_ok=True)
        (self.root / "tables").mkdir(exist_ok=True)
        (self.root / "figures").mkdir(exist_ok=True)
        self._log_path = self.root / "logs" / "pipeline.log"
        self._log_fh = None
        self._assertions: list[dict] = []

    def config_metadata(self) -> tuple[dict, dict]:
        """Project fields placed before and after the runtime stamp.

        The stamp is always ``hostname``, ``utc``, ``cwd``, ``python``, in
        that order. A subclass returns e.g. ``({"tag": TAG}, {"target": ...})``.
        """
        return {}, {}

    def strict_counts_default(self) -> bool:
        """Used when ``require_counts(strict=None)``.

        A subclass can read this from its project config.
        """
        return False

    def write_config(self, cfg: dict, *, extra: dict | None = None) -> None:
        prefix, suffix = self.config_metadata()
        payload = {
            **prefix,
            "hostname": socket.gethostname(),
            "utc": datetime.now(UTC).isoformat(),
            "cwd": os.getcwd(),
            "python": sys.executable,
            **suffix,
            **cfg,
        }
        if extra:
            payload = {**payload, **extra}
        path = self.root / "config.json"
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n")

    def sources(self) -> Path:
        return self.root / "tables" / "sources.parquet"

    def log(self, msg: str) -> None:
        """Append one line. The file stays open across calls.

        A ``pipeline.log`` replaced or truncated underneath this handle is
        not followed until the handle is closed and ``log`` opens it again.
        """
        line = f"{datetime.now(UTC).isoformat()} {msg}"
        print(line, flush=True)
        fh = self._log_fh
        if fh is None or fh.closed:
            fh = self._log_path.open("a", encoding="utf-8")
            self._log_fh = fh
        fh.write(line + "\n")
        fh.flush()

    def __del__(self) -> None:
        fh = getattr(self, "_log_fh", None)
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass

    def record_assertion(self, name: str, expected, got, tol) -> None:
        row = evaluate(name, expected, got, tol)
        self._assertions.append(row)
        path = self.root / "assertions.json"
        path.write_text(json.dumps(self._assertions, indent=2, default=str) + "\n")

    def require_counts(self, *, strict: bool | None = None) -> None:
        failed = [a for a in self._assertions if not a["ok"]]
        if not failed:
            return
        delta = ", ".join(f"{a['name']} {a['got']}!={a['expected']}" for a in failed)
        self.log(f"count delta vs paper: {delta}")
        if strict is None:
            strict = self.strict_counts_default()
        if strict:
            names = ", ".join(a["name"] for a in failed)
            raise SystemExit(f"count assertions failed: {names}")


__all__ = ["RunDir", "evaluate"]
