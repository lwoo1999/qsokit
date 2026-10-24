"""Content hashes for files and JSON-like objects."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from qsokit.errors import ContractError


def file_sha256(path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"missing hash target {path}")
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_dumps(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256_obj(obj) -> str:
    return hashlib.sha256(canonical_dumps(obj)).hexdigest()
