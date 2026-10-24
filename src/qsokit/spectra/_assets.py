"""Packaged spectral templates. Tests lock the bytes by sha256."""

from __future__ import annotations

from importlib.resources import as_file, files
from pathlib import Path

_HELD: dict[str, tuple[object, Path]] = {}


def packaged_template(name: str) -> Path:
    """Filesystem path of ``qsokit/assets/templates/<name>``."""
    got = _HELD.get(name)
    if got is not None:
        return got[1]
    resource = files("qsokit").joinpath("assets", "templates", name)
    context = as_file(resource)
    path = Path(context.__enter__())
    _HELD[name] = (context, path)
    return path
