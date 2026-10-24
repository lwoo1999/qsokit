"""W3/W4 manifest refusal, measurement-cache invalidation, and input checks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from qsokit.errors import ContractError
from qsokit.hashing import file_sha256
from qsokit.ids import SourceId
from qsokit.wise import w34_pipeline as pipe
from qsokit.wise.w34_assets import packaged_k_w4, w34_dir
from qsokit.wise.w34_forced import PIX_ARCSEC
from qsokit.wise.w34_measure import measure_ready_tile
from qsokit.wise.w34_pipeline import forced_photometry_rows, run_w34_forced
from qsokit.wise.w34_rows import LONG_COLUMNS, w34_rows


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


def _sources(ids, ra, dec) -> pd.DataFrame:
    return pd.DataFrame({"source_id": ids, "ra": ra, "dec": dec})


def _fail_fetch(url: str, dest: Path) -> bool:
    return False


def _run(sources, work, atlas, **kwargs):
    return run_w34_forced(
        sources,
        work,
        atlas_path=atlas,
        fetch=kwargs.pop("fetch", _fail_fetch),
        tap=kwargs.pop("tap", lambda query: pd.DataFrame()),
        **kwargs,
    )


def test_manifest_names_changed_sources_atlas_and_core(tmp_path):
    atlas = tmp_path / "atlas.fits"
    _atlas(atlas, "tile0001", 10.0, 0.0)
    work = tmp_path / "work"
    calls = {"n": 0}

    def fetch(url, dest):
        calls["n"] += 1
        return False

    sources = _sources(["ext:a"], [10.0], [0.0])
    with pytest.raises(ContractError, match="tile download failed"):
        _run(sources, work, atlas, fetch=fetch)
    manifest = (work / "w34_manifest.json").read_bytes()
    body = json.loads(manifest)
    assert body["kind"] == "w34_run_v1"
    assert list(body["files"]) == ["core_pooled_w4.npy"]
    assert "k_w4" not in body
    calls["n"] = 0
    extra = _sources(["ext:a", "ext:b"], [10.0, 10.1], [0.0, 0.1])
    with pytest.raises(ContractError, match=r"differs \(sources\)") as raised:
        _run(extra, work, atlas, fetch=fetch)
    assert "refusing resume" in str(raised.value)
    assert "new workdir" in str(raised.value)
    assert calls["n"] == 0
    assert (work / "w34_manifest.json").read_bytes() == manifest

    _atlas(atlas, "tile0001", 12.0, 1.0)
    with pytest.raises(ContractError, match="atlas_sha256"):
        _run(sources, work, atlas, fetch=fetch)
    assert (work / "w34_manifest.json").read_bytes() == manifest

    core = tmp_path / "core"
    core.mkdir()
    shutil.copyfile(w34_dir() / "core_pooled_w4.npy", core / "core_pooled_w4.npy")
    core_work = tmp_path / "corework"
    _atlas(atlas, "tile0001", 10.0, 0.0)
    with pytest.raises(ContractError, match="tile download failed"):
        _run(sources, core_work, atlas, fetch=fetch, core_dir=core)
    (core / "core_pooled_w4.npy").write_bytes(b"different-core")
    saved = (core_work / "w34_manifest.json").read_bytes()
    with pytest.raises(ContractError, match="files"):
        _run(sources, core_work, atlas, fetch=fetch, core_dir=core)
    assert (core_work / "w34_manifest.json").read_bytes() == saved


def test_same_manifest_does_not_refuse(tmp_path):
    atlas = tmp_path / "atlas.fits"
    _atlas(atlas, "tile0001", 10.0, 0.0)
    work = tmp_path / "work"
    sources = _sources(["ext:a"], [10.0], [0.0])
    with pytest.raises(ContractError, match="tile download failed"):
        _run(sources, work, atlas)
    blob = (work / "w34_manifest.json").read_bytes()
    with pytest.raises(ContractError, match="tile download failed"):
        _run(sources, work, atlas)
    assert (work / "w34_manifest.json").read_bytes() == blob


def test_unreadable_manifest_is_not_overwritten(tmp_path):
    atlas = tmp_path / "atlas.fits"
    _atlas(atlas, "tile0001", 10.0, 0.0)
    work = tmp_path / "work"
    work.mkdir()
    path = work / "w34_manifest.json"
    path.write_text("{")
    with pytest.raises(ContractError, match="unreadable"):
        _run(_sources(["ext:a"], [10.0], [0.0]), work, atlas)
    assert path.read_text() == "{"


def test_short_table_names_a_new_workdir(tmp_path, monkeypatch):
    atlas = tmp_path / "atlas.fits"
    _atlas(atlas, "tile0001", 10.0, 0.0)

    monkeypatch.setattr(pipe, "_fetch_missing", lambda *args, **kwargs: None)

    def assign(staged, workdir, *, atlas_path, band, n_workers):
        return staged.loc[:, ["source_id", "tile"]].copy()

    monkeypatch.setattr(pipe, "assign_from_nearest", assign)
    monkeypatch.setattr(
        pipe,
        "fetch_tile",
        lambda *args, **kwargs: {"status": "cached"},
    )

    def run_tiles(jobs, **kwargs):
        assert kwargs["on_stale"] == "remeasure"
        root = Path(kwargs["root"])
        for tile, band, _group in jobs:
            dest = root / "measurements"
            dest.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {"source_id": ["ext:other"], "band": [f"wise_{band}"]}
            ).to_parquet(dest / f"{tile}.{band}.parquet")
        return [(tile, band, "done") for tile, band, _group in jobs]

    monkeypatch.setattr(pipe, "run_tiles", run_tiles)
    sources = _sources(["ext:Q1"], [10.0], [0.0])
    with pytest.raises(ContractError, match="one per") as raised:
        _run(sources, tmp_path / "work", atlas)
    assert "new workdir" in str(raised.value)


def test_source_ids_and_coordinates_are_named(tmp_path):
    work = tmp_path / "unused"

    def refuse(frame, match):
        with pytest.raises(ContractError, match=match):
            run_w34_forced(frame, work, fetch=_fail_fetch, tap=lambda query: None)

    refuse(_sources(["s"], [1.0], [0.0]), r"non-canonical source_id: \['s'\]")
    refuse(
        _sources(["desi:00011"], [1.0], [0.0]),
        r"non-canonical source_id: \['desi:00011'\]",
    )
    refuse(
        _sources(["ext:s", "ext:s"], [0.0, 1.0], [0.0, 1.0]),
        r"duplicate source_id: \['ext:s'\]",
    )
    refuse(
        _sources(["ext:Q2"], [np.nan], [-2.0]),
        r"non-finite or out-of-range ra/dec: \['ext:Q2'\]",
    )
    refuse(
        _sources(["ext:Q2"], [360.1], [0.0]),
        r"non-finite or out-of-range ra/dec: \['ext:Q2'\]",
    )
    refuse(
        _sources(["ext:Q2"], [0.0], [-90.1]),
        r"non-finite or out-of-range ra/dec: \['ext:Q2'\]",
    )
    with pytest.raises(TypeError):
        run_w34_forced(
            _sources(["ext:a"], [1.0], [0.0]), work, k_w4=1.0, fetch=_fail_fetch
        )


def test_edge_coordinates_and_source_id_instance_pass_validation(tmp_path):
    atlas = tmp_path / "atlas.fits"
    _atlas(atlas, "tile0001", 0.0, 0.0)
    sources = pd.DataFrame(
        {"source_id": [SourceId.ext("edge")], "ra": [360.0], "dec": [-90.0]}
    )
    with pytest.raises(ContractError, match="tile download failed"):
        _run(sources, tmp_path / "work", atlas)


def test_empty_long_table_keeps_columns_and_user_k_is_labeled():
    meas = pd.DataFrame(
        [{"source_id": "ext:a", "band": "wise_w4", "status": "no_coverage"}]
    )
    rows = w34_rows(meas)
    assert list(rows.columns) == list(LONG_COLUMNS)
    assert rows[rows["band"] == "wise_w4"].empty
    detected = pd.DataFrame(
        [
            {
                "source_id": "ext:a",
                "band": "wise_w4",
                "status": "detection",
                "flux_jy": 2.0,
                "sigma_jy": 0.5,
                "blend_flux_jy": 0.0,
                "blend_sigma_jy": 0.1,
                "threshold_nsigma": 3.0,
            }
        ]
    )
    packaged = forced_photometry_rows(detected)
    assert packaged.loc[0, "cal_version"] == "unwise_allwise_forced_allwiseK_v2"
    same = forced_photometry_rows(detected, k_w4=packaged_k_w4())
    assert same.loc[0, "cal_version"] == "unwise_allwise_forced_allwiseK_v2"
    user_k = packaged_k_w4() + 1.0
    user = forced_photometry_rows(detected, k_w4=user_k)
    assert user.loc[0, "cal_version"] == "unwise_allwise_forced_userK"
    assert user.loc[0, "fnu_jy"] == pytest.approx(2.0 * user_k)


def _wcs_header(ra: float, dec: float, n: int) -> fits.Header:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.crpix = [(n + 1) / 2.0, (n + 1) / 2.0]
    wcs.wcs.cdelt = [-PIX_ARCSEC / 3600.0, PIX_ARCSEC / 3600.0]
    return wcs.to_header()


def _ready_tile(root: Path, tile: str, ra: float, dec: float, n: int = 96) -> Path:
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
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.writeto(path, data, header, overwrite=True)
        files[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    (tile_dir / "done_w4.json").write_text(json.dumps({"files": files}))
    neighbours = root / "neighbours"
    neighbours.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "ls_id": np.array([11], dtype=np.int64),
            "ra": [ra],
            "dec": [dec],
            "type": ["PSF"],
            "flux_w1": [8.0],
            "flux_ivar_w1": [100.0],
            "set": ["outer"],
        }
    ).to_parquet(neighbours / f"{tile}.parquet")
    return tile_dir


def _measure(root: Path, tile: str, ra: float, dec: float, **kwargs):
    assets = w34_dir()
    parents = _sources(["ext:Q1"], [ra], [dec])
    return measure_ready_tile(
        root,
        tile,
        "w4",
        parents,
        psf_dir=assets,
        core_dir=assets,
        centres={tile: (ra, dec)},
        pooled=True,
        **kwargs,
    )


def _pair(root: Path, tile: str, image_name: str, image: bytes) -> tuple[Path, Path]:
    tile_dir = root / tile
    tile_dir.mkdir(parents=True)
    path = tile_dir / image_name
    path.write_bytes(image)
    out = root / "measurements"
    out.mkdir()
    parquet = out / f"{tile}.w4.parquet"
    pd.DataFrame({"flux_jy": [1.0]}).to_parquet(parquet)
    note = {
        "inputs": {
            "w4": {
                image_name: {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
            }
        }
    }
    done = parquet.with_suffix(".done")
    done.write_text(json.dumps(note))
    return parquet, done


def test_legacy_note_without_inputs_stays_cached(tmp_path):
    root = tmp_path / "legacy"
    tile = "tileleg1"
    tile_dir = root / tile
    tile_dir.mkdir(parents=True)
    image = tile_dir / f"unwise-{tile}-w4-img-m.fits"
    image.write_bytes(b"original")
    out = root / "measurements"
    out.mkdir()
    parquet = out / f"{tile}.w4.parquet"
    pd.DataFrame({"flux_jy": [1.0]}).to_parquet(parquet)
    (parquet.with_suffix(".done")).write_text(json.dumps({"tile": tile, "band": "w4"}))
    blob = parquet.read_bytes()
    image.write_bytes(b"changed-but-legacy-note")
    status = _measure(root, tile, 33.0, -2.0)
    assert status == (tile, "w4", "cached")
    assert parquet.read_bytes() == blob


def test_missing_recorded_file_keeps_the_parquet(tmp_path):
    root = tmp_path / "missing"
    tile = "tilemiss"
    out = root / "measurements"
    out.mkdir(parents=True)
    parquet = out / f"{tile}.w4.parquet"
    pd.DataFrame({"flux_jy": [1.0]}).to_parquet(parquet)
    note = {
        "inputs": {
            "w4": {"missing.fits": {"bytes": 4, "sha256": "abc"}},
        }
    }
    done = parquet.with_suffix(".done")
    done.write_text(json.dumps(note))
    (root / tile).mkdir()
    blob = parquet.read_bytes()
    note_blob = done.read_bytes()
    status = _measure(root, tile, 33.0, -2.0)
    assert status[2] == "failed"
    assert parquet.read_bytes() == blob
    assert done.read_bytes() == note_blob
    text = (out / "failed.jsonl").read_text()
    assert "stale_inputs:missing.fits" in text


def test_changed_image_is_refused_and_kept(tmp_path):
    root = tmp_path / "refuse"
    tile = "tileref1"
    parquet, done = _pair(root, tile, "img.fits", b"original")
    blob = parquet.read_bytes()
    note_blob = done.read_bytes()
    image = root / tile / "img.fits"
    image.write_bytes(b"changed")
    status = _measure(root, tile, 33.0, -2.0)
    assert status == (tile, "w4", "failed")
    assert parquet.read_bytes() == blob
    assert done.read_bytes() == note_blob
    text = (root / "measurements" / "failed.jsonl").read_text()
    assert "stale_inputs:img.fits" in text


def test_unreadable_note_is_kept(tmp_path):
    root = tmp_path / "garbled"
    tile = "tilebad1"
    tile_dir = root / tile
    tile_dir.mkdir(parents=True)
    out = root / "measurements"
    out.mkdir()
    parquet = out / f"{tile}.w4.parquet"
    pd.DataFrame({"flux_jy": [1.0]}).to_parquet(parquet)
    done = parquet.with_suffix(".done")
    done.write_text("{")
    blob = parquet.read_bytes()
    status = _measure(root, tile, 33.0, -2.0)
    assert status == (tile, "w4", "failed")
    assert parquet.read_bytes() == blob
    assert done.read_text() == "{"
    text = (out / "failed.jsonl").read_text()
    assert "unreadable_note" in text


def test_changed_image_is_remeasured(tmp_path, monkeypatch):
    from qsokit.io import write_json_atomic, write_parquet_atomic

    root = tmp_path / "remeasure"
    tile, ra, dec = "syntile1", 33.0, -2.0
    tile_dir = _ready_tile(root, tile, ra, dec)
    first = _measure(root, tile, ra, dec)
    parquet = root / "measurements" / f"{tile}.w4.parquet"
    flux_1 = float(pd.read_parquet(parquet).flux_jy.iloc[0])
    blob = parquet.read_bytes()
    assert first[2] == "done"
    assert _measure(root, tile, ra, dec)[2] == "cached"
    assert parquet.read_bytes() == blob
    receipt = (tile_dir / "done_w4.json").read_bytes()
    image = tile_dir / f"unwise-{tile}-w4-img-m.fits"
    with fits.open(image, mode="update") as hdul:
        hdul[0].data *= 10
        hdul[0].data[40, 40] = 50
    published: list[str] = []
    real_parquet = write_parquet_atomic
    real_json = write_json_atomic

    def spy_parquet(path, frame):
        published.append("parquet")
        real_parquet(path, frame)

    def spy_json(path, rec):
        published.append("json")
        real_json(path, rec)

    monkeypatch.setattr("qsokit.wise.w34_measure.write_parquet_atomic", spy_parquet)
    monkeypatch.setattr("qsokit.wise.w34_measure.write_json_atomic", spy_json)
    second = _measure(root, tile, ra, dec, on_stale="remeasure")
    flux_2 = float(pd.read_parquet(parquet).flux_jy.iloc[0])
    assert second[2] == "done"
    assert flux_2 != flux_1
    assert published == ["parquet", "json"]
    assert (tile_dir / "done_w4.json").read_bytes() == receipt
    done = json.loads(parquet.with_suffix(".done").read_text())
    recorded = done["inputs"]["w4"][image.name]
    assert recorded["sha256"] == file_sha256(image)


def test_remeasure_exception_keeps_the_old_pair(tmp_path, monkeypatch):
    root = tmp_path / "boom"
    tile = "tileboom"
    parquet, done = _pair(root, tile, "img.fits", b"original")
    blob = parquet.read_bytes()
    note_blob = done.read_bytes()
    (root / tile / "img.fits").write_bytes(b"changed")
    neighbours = root / "neighbours"
    neighbours.mkdir()
    pd.DataFrame({"ls_id": [1]}).to_parquet(neighbours / f"{tile}.parquet")

    def boom(*_args, **_kwargs):
        raise RuntimeError("measure blew up")

    monkeypatch.setattr("qsokit.wise.w34_forced.measure_tile", boom)
    status = _measure(root, tile, 33.0, -2.0, on_stale="remeasure")
    assert status == (tile, "w4", "failed")
    assert parquet.read_bytes() == blob
    assert done.read_bytes() == note_blob
    text = (root / "measurements" / "failed.jsonl").read_text()
    assert "measure blew up" in text
