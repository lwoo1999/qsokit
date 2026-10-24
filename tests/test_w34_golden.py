"""Frozen synthetic contracts for W3/W4 downloads, neighbours, and row conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from goldenutil import GoldenCase, same
from qsokit.sed.censoring import threshold_censor
from qsokit.wise.w34_assets import packaged_k_w4
from qsokit.wise.w34_fetch import fetch_tile_band
from qsokit.wise.w34_measure import core_cell
from qsokit.wise.w34_neighbours import fetch_tile
from qsokit.wise.w34_rows import suspect_negative_flags, w34_rows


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
    if path.name.endswith(".gz"):
        with path.open("r+b") as fh:
            fh.seek(4)
            fh.write((0).to_bytes(4, "little"))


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


def _meas_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_id": ["a", "b", "c", "d"],
            "band": ["wise_w4", "wise_w4", "wise_w3", "wise_w4"],
            "status": ["detection", "upper_limit", "blend_upper", "no_coverage"],
            "flux_jy": [1.25, -0.2, 9.0, 0.0],
            "sigma_jy": [0.1, 0.4, 1.0, 0.1],
            "blend_flux_jy": [0.0, 0.0, 0.5, 0.0],
            "blend_sigma_jy": [0.1, 0.1, 0.2, 0.1],
            "threshold_nsigma": [3.0, 3.0, 3.0, 3.0],
        }
    )


def test_fetch_file_receipts_match_frozen(tmp_path):
    golden = GoldenCase("w34_fetch__files")
    expected = golden("state")
    rec = fetch_tile_band(
        tmp_path,
        "syn0000a",
        "w4",
        download=_download_writer(12.0, -3.0),
        base="https://invalid.example/unwise",
    )
    assert rec["status"] == "done"
    assert not any(tmp_path.rglob("*.part"))
    same(rec["files"], expected["files"])
    again = fetch_tile_band(
        tmp_path,
        "syn0000a",
        "w4",
        download=lambda url, dest: (_ for _ in ()).throw(AssertionError(url)),
    )
    assert again["status"] == "cached"
    golden.finish()


def test_neighbour_queries_counts_and_frame_match_frozen(tmp_path):
    golden = GoldenCase("w34_neighbours__fetch")
    expected = golden("state")
    parents = pd.DataFrame({"source_id": ["s"], "ra": [10.0], "dec": [1.0]})
    seen = []

    def tap(query):
        seen.append(query)
        return _ls_frame(10.0, 1.0)

    rec = fetch_tile(tmp_path, "tile0001", 10.0, 1.0, parents, tap=tap)
    assert rec["status"] == "done"
    same(seen, expected["queries"])
    counts = {key: rec[key] for key in ("n_outer", "n_inner", "n_parents")}
    same(counts, expected["counts"])
    got = pd.read_parquet(tmp_path / "neighbours" / "tile0001.parquet")
    same(got, expected["frame"])
    cached = fetch_tile(
        tmp_path,
        "tile0001",
        10.0,
        1.0,
        parents,
        tap=lambda query: (_ for _ in ()).throw(AssertionError(query)),
    )
    assert cached["status"] == "cached"
    golden.finish()


def test_rows_flags_and_censoring_match_frozen():
    golden = GoldenCase("w34_rows__convert")
    expected = golden("state")
    meas = _meas_frame()
    scale = {"wise_w3": 1.0, "wise_w4": packaged_k_w4()}
    scaled = w34_rows(meas, scale)
    same(scaled, expected["scaled"])
    same(w34_rows(meas), expected["unscaled"])
    same(suspect_negative_flags(scaled), expected["flags"])
    rows = pd.DataFrame(
        {
            "fnu_jy": [1.0, 0.2, 0.4],
            "sigma_stat_jy": [0.1, 0.1, 0.2],
            "kind": ["gaussian", "gaussian", "blend_upper"],
        }
    )
    same(threshold_censor(rows, 3.0), expected["censored"])
    golden.finish()


def test_core_cell_boundaries_match_frozen():
    golden = GoldenCase("w34_core__cell")
    expected = golden("state")
    pairs = ((0.0, 0.0), (19.9, 14.9), (20.0, 15.0), (80.0, 100.0))
    same([core_cell(beta, nobs) for beta, nobs in pairs], expected)
    golden.finish()
