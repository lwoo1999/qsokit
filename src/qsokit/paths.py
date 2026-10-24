"""Project-relative paths. No survey root is hardcoded.

``env_var``, when set and non-empty in the environment, replaces ``root``
at construction time. Data and configs stay under that root.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml


class ProjectPaths:
    def __init__(self, root: str | Path, *, env_var: str | None = None) -> None:
        chosen: str | Path = root
        if env_var:
            override = os.environ.get(env_var)
            if override:
                chosen = override
        self.root = Path(chosen).expanduser().resolve()
        self.env_var = env_var

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    def data_path(self, *parts: str) -> Path:
        return self.data_dir.joinpath(*parts)

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    def load_yaml(self, name: str, *, example: str | None = None) -> dict:
        """Load ``configs/<name>``. If it is missing, load ``example``.

        An empty document becomes ``{}``.
        """
        path = self.configs_dir / name
        if not path.is_file() and example is not None:
            path = self.configs_dir / example
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return data


__all__ = ["ProjectPaths"]
