"""Offline tests for the W3/W4 forced-photometry driver.

Real-tile tests read ``QSOKIT_W34_FIXTURE`` and skip when it is unset or the
directory is absent. They do not download tiles or query Data Lab.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from qsokit.errors import ContractError
from qsokit.hashing import file_sha256
from qsokit.wise.w34_assets import packaged_k_w4, w34_dir
from qsokit.wise.w34_assign_run import assign_from_nearest
from qsokit.wise.w34_fetch import fetch_tile_band
from qsokit.wise.w34_measure import run_tiles
from qsokit.wise.w34_neighbours import fetch_tile


def _fixture_dir() -> Path:
    raw = os.environ.get("QSOKIT_W34_FIXTURE")
    if not raw:
        pytest.skip("QSOKIT_W34_FIXTURE is not set")
    return Path(raw)


ASSET_SHA256 = {
    "allsky-atlas.fits": (
        "dcc8d57d9f40ff27ce141e101631b19c9870c694ce1e816e9edc1059e66d089f"
    ),
    "core_pooled_w4.json": (
        "ce08b7c75473198ef59c118e0c17a4cecb0c729b9135770afe68796d443e3091"
    ),
    "core_pooled_w4.npy": (
        "6dd4977a83224e2eb027097b716717c47e658748ed120c179f6e9af37127a866"
    ),
    "psf_model_w3.fits": (
        "bf39449b91233173f051ce4cc5aa2220740f809d58d6a637ee1365633bb949f1"
    ),
    "psf_model_w4.fits": (
        "8161020dfca6dde22644bb3f0298b78110b6819918bfab12ebf6af6525a954f1"
    ),
    "w4_transfer_k.json": (
        "3a0ff43e715a4b96fe6b9dbd71a9405276305b574276747d490517f6a09c35eb"
    ),
}


def _example():
    path = (
        Path(__file__).resolve().parents[1] / "examples" / "03_w34_forced_photometry.py"
    )
    spec = importlib.util.spec_from_file_location("example_03_w34", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wcs_header(ra: float, dec: float, n: int) -> fits.Header:
    from qsokit.wise.w34_forced import PIX_ARCSEC

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.crpix = [(n + 1) / 2.0, (n + 1) / 2.0]
    wcs.wcs.cdelt = [-PIX_ARCSEC / 3600.0, PIX_ARCSEC / 3600.0]
    return wcs.to_header()


def _write_image(path: Path, data: np.ndarray, header: fits.Header) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(path, data, header, overwrite=True)


def _download_writer(ra: float, dec: float, n: int = 2048):
    header = _wcs_header(ra, dec, n)

    def download(url: str, dest: Path) -> bool:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.name.endswith("img-m.fits"):
            _write_image(dest, np.zeros((n, n), np.float32), header)
        elif dest.name.endswith("invvar-m.fits.gz"):
            _write_image(dest, np.ones((n, n), np.float32), header)
        elif dest.name.endswith("n-m.fits.gz"):
            _write_image(dest, np.ones((n, n), np.int16), header)
        else:
            raise AssertionError(url)
        return True

    return download


def _atlas(path: Path, tile: str, ra: float, dec: float) -> None:
    primary = fits.PrimaryHDU()
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="coadd_id", format="8A", array=np.array([tile])),
            fits.Column(name="ra", format="D", array=np.array([ra], dtype=float)),
            fits.Column(name="dec", format="D", array=np.array([dec], dtype=float)),
            fits.Column(name="row", format="J", array=np.array([0], dtype=np.int32)),
        ]
    )
    fits.HDUList([primary, table]).writeto(path, overwrite=True)


def _ls_frame(ra: float, dec: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ls_id": np.array([11], dtype=np.int64),
            "ra": [ra],
            "dec": [dec],
            "type": ["PSF"],
            "flux_w1": [8.0],
            "flux_ivar_w1": [100.0],
        }
    )


def test_packaged_asset_sha256_and_acceptance():
    folder = w34_dir()
    for name, digest in ASSET_SHA256.items():
        assert file_sha256(folder / name) == digest
    record = json.loads((folder / "w4_transfer_k.json").read_text())
    assert record["scientific_acceptance"] is False
    assert record["frozen_A2_A3"].startswith("FAILED")
    assert packaged_k_w4() == record["K"]
    readme = (folder / "README.md").read_text()
    assert "BSD 3-clause" in readme
    assert "legacysurvey/unwise_psf" in readme


def test_fetch_failed_product_leaves_no_done_file(tmp_path):
    tile = "syn0000b"

    def download(url: str, dest: Path) -> bool:
        dest.write_bytes(b"not a fits file")
        return True

    rec = fetch_tile_band(
        tmp_path, tile, "w3", download=download, base="https://invalid.example"
    )
    assert rec["status"] == "failed"
    assert not (tmp_path / tile / "done_w3.json").is_file()
    assert not (tmp_path / tile / rec["file"]).exists()


def test_neighbours_failure_is_recorded(tmp_path):
    parents = pd.DataFrame({"source_id": ["s"], "ra": [0.0], "dec": [0.0]})

    def tap(query: str) -> pd.DataFrame:
        raise RuntimeError("tap down")

    rec = fetch_tile(tmp_path, "tile0002", 0.0, 0.0, parents, tap=tap)
    assert rec["status"] == "failed"
    assert "tap down" in rec["error"]
    text = (tmp_path / "neighbours" / "failed.jsonl").read_text()
    assert "tile0002" in text
    assert not (tmp_path / "neighbours" / "tile0002.parquet").is_file()


def test_assign_from_nearest_keeps_an_interior_source(tmp_path):
    ra, dec, tile, n = 20.0, 5.0, "syn0000c", 128
    root = tmp_path / "root"
    header = _wcs_header(ra, dec, n)
    tile_dir = root / tile
    _write_image(
        tile_dir / f"unwise-{tile}-w4-img-m.fits", np.zeros((n, n), np.float32), header
    )
    _write_image(
        tile_dir / f"unwise-{tile}-w4-invvar-m.fits.gz",
        np.ones((n, n), np.float32),
        header,
    )
    _write_image(
        tile_dir / f"unwise-{tile}-w4-n-m.fits.gz", np.ones((n, n), np.int16), header
    )
    (tile_dir / "done_w4.json").write_text("{}")
    atlas = tmp_path / "allsky-atlas.fits"
    _atlas(atlas, tile, ra, dec)
    parents = pd.DataFrame(
        {"source_id": ["s"], "ra": [ra], "dec": [dec], "tile": [tile]}
    )
    assigned = assign_from_nearest(
        parents, root, atlas_path=atlas, band="w4", n_workers=1
    )
    assert assigned.loc[0, "tile"] == tile
    assert assigned.loc[0, "tile_nearest"] == tile
    assert assigned.loc[0, "assign_reason"] == "nearest_interior"
    assert float(assigned.loc[0, "edge_px"]) >= 30.0


def test_duplicate_source_id_is_refused(tmp_path):
    from qsokit.wise.w34_pipeline import run_w34_forced

    sources = pd.DataFrame(
        {"source_id": ["ext:s", "ext:s"], "ra": [0.0, 1.0], "dec": [0.0, 1.0]}
    )
    with pytest.raises(ContractError, match="duplicate source_id"):
        run_w34_forced(
            sources, tmp_path, fetch=lambda url, dest: False, tap=lambda query: None
        )


def test_example_synthetic_tile_is_offline(tmp_path):
    ra, dec, tile = 33.0, -2.0, "syn0000d"
    atlas = tmp_path / "atlas.fits"
    _atlas(atlas, tile, ra, dec)
    sources = tmp_path / "sources.csv"
    pd.DataFrame({"source_id": ["ext:s1"], "ra": [ra], "dec": [dec]}).to_csv(
        sources, index=False
    )
    calls = {"fetch": 0, "tap": 0}

    def download(url: str, dest: Path) -> bool:
        calls["fetch"] += 1
        assert url.startswith("https://invalid.example/")
        return _download_writer(ra, dec)(url, dest)

    def tap(query: str) -> pd.DataFrame:
        calls["tap"] += 1
        assert "ls_dr9.tractor" in query
        return _ls_frame(ra, dec)

    work = tmp_path / "work"
    measured = _example().main(
        [
            "--sources",
            str(sources),
            "--workdir",
            str(work),
            "--bands",
            "w4",
            "--atlas",
            str(atlas),
            "--workers",
            "1",
        ],
        fetch=lambda url, dest: download("https://invalid.example/" + url, dest),
        tap=tap,
    )
    assert calls["fetch"] == 3
    assert calls["tap"] >= 2
    assert len(measured) == 1
    assert measured.loc[0, "source_id"] == "ext:s1"
    assert measured.loc[0, "band"] == "wise_w4"
    assert "flux_jy" in measured.columns
    note = json.loads((work / "w34_run.json").read_text())
    assert note["scientific_acceptance"] is False
    assert "k_w4" not in note
    done_note = json.loads((work / "measurements" / f"{tile}.w4.done").read_text())
    assert "k_w4" not in done_note
    assert (work / "w34_manifest.json").is_file()
    tile_parquet = work / "measurements" / f"{tile}.w4.parquet"
    blob = tile_parquet.read_bytes()
    again = _example().main(
        [
            "--sources",
            str(sources),
            "--workdir",
            str(work),
            "--bands",
            "w4",
            "--atlas",
            str(atlas),
            "--n-workers",
            "1",
        ],
        fetch=lambda url, dest: (_ for _ in ()).throw(AssertionError(url)),
        tap=lambda query: (_ for _ in ()).throw(AssertionError(query)),
    )
    assert again.loc[0, "source_id"] == "ext:s1"
    assert tile_parquet.read_bytes() == blob
    rows = pd.read_parquet(work / "photometry_long.parquet")
    assert rows.loc[0, "cal_version"] == "unwise_allwise_forced_allwiseK_v2"
    assert rows.loc[0, "source"] == "unwise_image_forced"
    raw = float(measured.loc[0, "flux_jy"])
    if np.isfinite(raw):
        assert rows.loc[0, "fnu_jy"] == pytest.approx(raw * packaged_k_w4())


def _ready_synthetic_w4(
    root: Path, tile: str, ra: float, dec: float, n: int = 96
) -> None:
    """One small W4 tile whose ``done_w4.json`` hashes match the files on disk."""
    header = _wcs_header(ra, dec, n)
    tile_dir = root / tile
    arrays = {
        f"unwise-{tile}-w4-img-m.fits": np.zeros((n, n), np.float32),
        f"unwise-{tile}-w4-invvar-m.fits.gz": np.ones((n, n), np.float32),
        f"unwise-{tile}-w4-n-m.fits.gz": np.full((n, n), 20, np.int16),
    }
    files = {}
    for name, data in arrays.items():
        path = tile_dir / name
        _write_image(path, data, header)
        files[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    (tile_dir / "done_w4.json").write_text(json.dumps({"files": files}))
    neighbours = root / "neighbours"
    neighbours.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "ls_id": pd.Series(dtype="int64"),
            "ra": pd.Series(dtype="float64"),
            "dec": pd.Series(dtype="float64"),
            "type": pd.Series(dtype="object"),
            "flux_w1": pd.Series(dtype="float64"),
            "set": pd.Series(dtype="object"),
        }
    ).to_parquet(neighbours / f"{tile}.parquet")


def _synthetic_w4_jobs(tiles: tuple[tuple[str, float, float], ...]):
    return [
        (
            tile,
            "w4",
            pd.DataFrame({"source_id": [tile], "ra": [ra], "dec": [dec]}),
        )
        for tile, ra, dec in tiles
    ]


def test_run_tiles_spawn_matches_serial(tmp_path, monkeypatch):
    """Spawned synthetic tiles match the in-process measurement.

    ``start_method`` is forced to return ``"spawn"``. Two tiles go through
    ``worker_pool``. Their frames and ``.done`` files match ``n_workers=1``.
    """
    import shutil

    import qsokit.parallel as parallel

    monkeypatch.setattr(parallel, "start_method", lambda: "spawn")
    contexts: list[object] = []
    real_get_context = parallel.mp.get_context

    def track(method=None):
        contexts.append(method)
        return real_get_context(method)

    monkeypatch.setattr(parallel.mp, "get_context", track)
    tiles = (("synw0001", 12.0, 3.0), ("synw0002", 48.0, -6.0))
    built = tmp_path / "built"
    for tile, ra, dec in tiles:
        _ready_synthetic_w4(built, tile, ra, dec)
    serial_root = tmp_path / "serial"
    spawn_root = tmp_path / "spawn"
    shutil.copytree(built, serial_root)
    shutil.copytree(built, spawn_root)
    assets = w34_dir()
    centres = {tile: (ra, dec) for tile, ra, dec in tiles}
    common = {
        "psf_dir": assets,
        "core_dir": assets,
        "centres": centres,
        "out_name": "measurements",
        "pooled": True,
    }
    serial = run_tiles(
        _synthetic_w4_jobs(tiles), root=serial_root, n_workers=1, **common
    )
    spawned = run_tiles(
        _synthetic_w4_jobs(tiles), root=spawn_root, n_workers=2, **common
    )
    assert contexts == ["spawn"]
    assert serial == spawned
    assert [state for _, _, state in serial] == ["done", "done"]
    for tile, band, _state in serial:
        name = f"{tile}.{band}"
        pd.testing.assert_frame_equal(
            pd.read_parquet(spawn_root / "measurements" / f"{name}.parquet"),
            pd.read_parquet(serial_root / "measurements" / f"{name}.parquet"),
            check_exact=True,
        )
        spawn_done = spawn_root / "measurements" / f"{name}.done"
        serial_done = serial_root / "measurements" / f"{name}.done"
        assert spawn_done.read_bytes() == serial_done.read_bytes()


def _stage_fixture(work: Path) -> pd.DataFrame:
    fixture = _fixture_dir()
    if not fixture.is_dir():
        pytest.skip(f"w34 fixture directory is not available: {fixture}")
    if not (fixture / "parents_0000m016.parquet").is_file():
        pytest.skip("w34 fixture is not available")
    root = fixture / "root"
    work.mkdir()
    (work / "0000m016").symlink_to(root / "0000m016")
    (work / "neighbours").symlink_to(root / "neighbours")
    (work / "allsky-atlas.fits").symlink_to(root / "allsky-atlas.fits")
    return pd.read_parquet(fixture / "parents_0000m016.parquet")


def _forbid_fetch(url: str, dest: Path) -> bool:
    raise AssertionError(f"unexpected download {url}")


def _forbid_tap(query: str) -> pd.DataFrame:
    raise AssertionError("unexpected TAP query")


def _assert_production_w4(got: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Cross-platform check against the cluster production parquet.

    The file was written on the cluster. On another platform, libm and BLAS
    change float columns by at most a few parts in 1e9. Statuses, ids, partner
    counts, and the PSF id stay exact. ``check_exact`` is attempted first and
    is enough when the platform matches.
    """
    try:
        pd.testing.assert_frame_equal(got, expected, check_exact=True)
        return
    except AssertionError:
        pass
    for column in got.columns:
        if got[column].dtype.kind == "f":
            close = np.allclose(
                got[column].to_numpy(dtype=float),
                expected[column].to_numpy(dtype=float),
                rtol=1e-8,
                atol=1e-12,
                equal_nan=True,
            )
            if not close:
                pd.testing.assert_frame_equal(
                    got[[column]], expected[[column]], check_exact=True
                )
        else:
            pd.testing.assert_series_equal(
                got[column], expected[column], check_exact=True
            )


def test_fixture_measurement_note_matches_files_on_disk():
    """A production ``.done`` with an ``inputs`` map is still a cache hit.

    This only reads. It does not call ``measure_ready_tile`` on the fixture.
    """
    from qsokit.wise.w34_measure import _inputs_match_disk, _note_inputs

    fixture = _fixture_dir()
    note = fixture / "root" / "measurements_provisional_w4" / "0000m016.w4.done"
    if not note.is_file():
        pytest.skip("measurement note is not in the fixture")
    recorded = _note_inputs(note, "w4")
    assert recorded is not None
    assert _inputs_match_disk(recorded, fixture / "root" / "0000m016")


def test_w4_fixture_matches_production_parquet(tmp_path):
    """Cross-platform check of the stored production W4 parquet."""
    from qsokit.parallel import _limit_blas_fork_safe, capture_cpu_affinity

    fixture = _fixture_dir()
    parents = _stage_fixture(tmp_path / "work")
    work = tmp_path / "work"
    # Parquet keeps the coordinates exact; pandas < 3.1 parses CSV floats
    # with a last-digit error, which moves separations past the tolerance.
    csv_path = tmp_path / "parents.parquet"
    parents.to_parquet(csv_path, index=False)
    assets = w34_dir()
    _limit_blas_fork_safe(1, capture_cpu_affinity())
    _example().main(
        [
            "--sources",
            str(csv_path),
            "--workdir",
            str(work),
            "--bands",
            "w4",
            "--workers",
            "1",
            "--psf-dir",
            str(assets),
            "--core-dir",
            str(assets),
            "--atlas",
            str(work / "allsky-atlas.fits"),
        ],
        fetch=_forbid_fetch,
        tap=_forbid_tap,
    )
    got = pd.read_parquet(work / "measurements" / "0000m016.w4.parquet")
    expected = pd.read_parquet(
        fixture / "root" / "measurements_provisional_w4" / "0000m016.w4.parquet"
    )
    _assert_production_w4(got, expected)
    assert not (work / "measurements_provisional_w4").exists()


def test_example_name_and_workers_fail_before_download(tmp_path):
    sources = tmp_path / "sources.csv"
    pd.DataFrame({"name": ["Q1"], "ra": [np.nan], "dec": [-2.0]}).to_csv(
        sources, index=False
    )

    def fetch(url, dest):
        raise AssertionError(url)

    def tap(query):
        raise AssertionError(query)

    for flag in ("--n-workers", "--workers"):
        with pytest.raises(ContractError, match="ext:Q1"):
            _example().main(
                [
                    "--sources",
                    str(sources),
                    "--workdir",
                    str(tmp_path / flag.strip("-")),
                    flag,
                    "1",
                ],
                fetch=fetch,
                tap=tap,
            )


def test_tile_seed_is_the_production_hash():
    from qsokit.wise.w34_measure import tile_seed

    tile = "0000m016"
    assert tile_seed(tile) == int(hashlib.sha256(tile.encode()).hexdigest(), 16) % 2**31
