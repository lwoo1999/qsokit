import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qsokit.errors import ContractError

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return runpy.run_path(str(ROOT / "examples" / name))["main"]


def test_coordinate_replay_and_own_photometry_keep_missing_sources_and_equal_cf(
    tmp_path,
):
    source_file = tmp_path / "sources.csv"
    sources = pd.read_csv(ROOT / "examples/data/sources.csv")
    sources.loc[len(sources)] = ["no-catalog", 180.0, 60.0, 1.0]
    sources.to_csv(source_file, index=False)
    recorded = pd.read_csv(ROOT / "tests/data/ls_dr9_quasars.csv")
    coordinate_dir = tmp_path / "coordinates"
    coordinate = example("01_sed_cf_from_coordinates.py")(
        [
            str(source_file),
            "--out-dir",
            str(coordinate_dir),
            "--n-workers",
            "1",
        ],
        tap=lambda query, **kwargs: recorded.copy(),
    )
    # Replay the photometry actually fitted above. The bundled CSV was
    # generated on a different platform, where the optical correction can
    # differ by an ulp before either route reaches the fitter.
    own = example("02_sed_cf_own_photometry.py")(
        [
            str(source_file),
            str(coordinate_dir / "photometry_long.csv"),
            "--out-dir",
            str(tmp_path / "own"),
            "--n-workers",
            "1",
        ],
    )
    expected_ids = ["ext:" + name for name in sources["name"]]
    assert coordinate.source_id.tolist() == expected_ids
    assert own.source_id.tolist() == expected_ids
    assert coordinate.success.tolist() == [True, True, True, False]
    assert coordinate.nband.tolist() == [6, 6, 6, 0]
    assert pd.isna(coordinate.log_cf.iloc[-1])
    columns = [
        "source_id",
        "status",
        "success",
        "nband",
        "log_cf",
        "log_l5100",
        "chi2",
        "n_censored",
    ]
    pd.testing.assert_frame_equal(coordinate[columns], own[columns], check_exact=True)
    for col in ("log_cf", "log_l5100", "chi2"):
        np.testing.assert_array_equal(
            coordinate[col].to_numpy(float).view(np.uint64),
            own[col].to_numpy(float).view(np.uint64),
        )
    matches = pd.read_parquet(coordinate_dir / "ls_dr9_matches.parquet")
    assert matches.matched.tolist() == [True, True, True, False]
    assert matches.ls_id.iloc[:3].tolist() == [
        9906620662284445,
        9906621039773512,
        9906620945401594,
    ]
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "own/results.parquet"), own
    )


def test_cf_residual_uses_identity_join_and_preserves_failed_rows(tmp_path):
    logl = np.array([45.0, 46.0, 45.2, 44.9, 46.1, 45.4, 45.7, 46.4])
    z = np.array([0.3, 0.5, 1.0, 1.7, 0.8, 1.2, 0.9, 1.5])
    mass = np.array([8.0, 8.9, 8.2, 8.6, 9.1, 8.7, 9.3, 8.1])
    design = np.column_stack([logl, np.log10(1 + z), mass, np.ones(len(z))])
    coefficients = np.array([-0.2, 0.3, 0.1, 7.0])
    perturbation = np.array([0.03, -0.07, 0.02, 0.04, -0.01, 0.06, -0.05, 0.01])
    expected = (
        perturbation - design @ np.linalg.lstsq(design, perturbation, rcond=None)[0]
    )
    frame = pd.DataFrame(
        {
            "source_id": [f"ext:r{i}" for i in range(8)],
            "log_cf": design @ coefficients + expected,
            "log_l5100": logl,
            "z": z,
            "success": True,
        }
    )
    frame.loc[len(frame)] = ["ext:failed", 100.0, 45.0, 1.0, False]
    metadata = pd.DataFrame(
        {"name": [f"r{i}" for i in range(8)] + ["failed"], "log_mbh": [*mass, 8.0]}
    ).iloc[::-1]
    frame.to_csv(tmp_path / "fits.csv", index=False)
    metadata.to_csv(tmp_path / "metadata.csv", index=False)
    result = example("04_cf_residual.py")(
        [
            str(tmp_path / "fits.csv"),
            "--sources",
            str(tmp_path / "metadata.csv"),
            "--out-dir",
            str(tmp_path / "residual"),
        ]
    )
    assert result.source_id.tolist() == frame.source_id.tolist()
    np.testing.assert_array_equal(result.log_mbh.to_numpy(), [*mass, 8.0])
    np.testing.assert_allclose(result.log_cf_k.iloc[:8], expected, rtol=0, atol=2e-13)
    assert pd.isna(result.log_cf_k.iloc[-1])
    saved = json.loads((tmp_path / "residual/cf_k_coefficients.json").read_text())
    np.testing.assert_allclose(
        [saved[k] for k in ("k1", "k2", "k3", "b")], coefficients, rtol=0, atol=2e-12
    )


def test_cf_residual_never_invents_black_hole_masses(tmp_path):
    path = tmp_path / "fits.csv"
    pd.DataFrame(
        {"source_id": ["ext:q"], "log_cf": [-0.3], "log_l5100": [45.0], "z": [1.0]}
    ).to_csv(path, index=False)
    with pytest.raises(ContractError, match="log_mbh must be supplied"):
        example("04_cf_residual.py")([str(path), "--out-dir", str(tmp_path / "unused")])
    assert not (tmp_path / "unused").exists()


def test_synthetic_w4_example_is_offline(tmp_path):
    measured = example("05_w34_forced_synthetic.py")(
        ["--workdir", str(tmp_path / "work"), "--n-workers", "1"]
    )
    assert len(measured) == 1
    assert measured.loc[0, "source_id"] == "ext:synthetic"
    assert measured.loc[0, "band"] == "wise_w4"
