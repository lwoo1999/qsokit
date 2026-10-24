"""ProjectPaths resolution. The library source names no survey root."""

from __future__ import annotations

import pytest

from qsokit.paths import ProjectPaths


def test_dirs_yaml_and_env_override(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    configs = root / "configs"
    configs.mkdir(parents=True)
    (configs / "data_paths.yaml").write_text("a: 1\n", encoding="utf-8")
    (configs / "data_paths.example.yaml").write_text(
        "a: 0\nexample: true\n", encoding="utf-8"
    )
    (configs / "empty.yaml").write_text("", encoding="utf-8")
    real = tmp_path / "real-data"
    real.mkdir()
    (root / "data").symlink_to(real, target_is_directory=True)

    paths = ProjectPaths(root)
    assert paths.root == root.resolve()
    assert paths.data_dir == root.resolve() / "data"
    assert paths.data_dir.is_symlink()
    assert paths.data_path("maps", "s250.fits") == paths.data_dir / "maps" / "s250.fits"
    assert paths.configs_dir == root.resolve() / "configs"
    assert paths.load_yaml("data_paths.yaml", example="data_paths.example.yaml") == {
        "a": 1
    }
    assert paths.load_yaml("missing.yaml", example="data_paths.example.yaml") == {
        "a": 0,
        "example": True,
    }
    assert paths.load_yaml("empty.yaml") == {}
    with pytest.raises(FileNotFoundError):
        paths.load_yaml("missing.yaml")
    with pytest.raises(FileNotFoundError):
        paths.load_yaml("missing.yaml", example="also-missing.yaml")

    other = tmp_path / "from-env"
    (other / "configs").mkdir(parents=True)
    monkeypatch.setenv("QSOKIT_TEST_ROOT", str(other))
    overridden = ProjectPaths(root, env_var="QSOKIT_TEST_ROOT")
    assert overridden.root == other.resolve()
    monkeypatch.setenv("QSOKIT_TEST_ROOT", "")
    assert ProjectPaths(root, env_var="QSOKIT_TEST_ROOT").root == root.resolve()
