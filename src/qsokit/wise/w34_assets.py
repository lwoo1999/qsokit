"""Packaged W3/W4 forced-photometry assets (``qsokit/assets/w34``)."""

from __future__ import annotations

import json
from importlib.resources import as_file, files
from pathlib import Path

_HELD: dict[str, tuple[object, Path]] = {}


def w34_dir() -> Path:
    """Directory of the packaged W3/W4 assets. Held open for the process."""
    got = _HELD.get("dir")
    if got is not None:
        return got[1]
    resource = files("qsokit").joinpath("assets", "w34")
    context = as_file(resource)
    path = Path(context.__enter__())
    _HELD["dir"] = (context, path)
    return path


def transfer_k_record() -> dict:
    """Packaged W4 transfer record, including ``scientific_acceptance: false``."""
    return json.loads((w34_dir() / "w4_transfer_k.json").read_text())


def packaged_k_w4() -> float:
    """K_W4 from the packaged transfer record."""
    return float(transfer_k_record()["K"])
