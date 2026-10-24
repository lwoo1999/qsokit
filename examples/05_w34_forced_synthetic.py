"""Offline W4 forced photometry on a synthetic unWISE tile.

No network. The script builds a 2048x2048 tile at run time and injects
``fetch(url, dest) -> bool`` and ``tap(query) -> DataFrame``. Nothing large
is stored in the repository. The image is zeros, so the measurement is
deterministic for the fixed tile id, coordinates, and neighbour.

Run::

    python examples/05_w34_forced_synthetic.py --workdir /tmp/qsokit-w34-synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from qsokit.wise.w34_forced import PIX_ARCSEC
from qsokit.wise.w34_pipeline import forced_photometry_rows, run_w34_forced

TILE = "synth001"
RA = 33.0
DEC = -2.0
SOURCE_ID = "ext:synthetic"
N_PIX = 2048


def _header() -> fits.Header:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [RA, DEC]
    wcs.wcs.crpix = [(N_PIX + 1) / 2.0, (N_PIX + 1) / 2.0]
    wcs.wcs.cdelt = [-PIX_ARCSEC / 3600.0, PIX_ARCSEC / 3600.0]
    return wcs.to_header()


def _write_atlas(path: Path) -> None:
    primary = fits.PrimaryHDU()
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="coadd_id", format="8A", array=np.array([TILE])),
            fits.Column(name="ra", format="D", array=np.array([RA], dtype=float)),
            fits.Column(name="dec", format="D", array=np.array([DEC], dtype=float)),
            fits.Column(name="row", format="J", array=np.array([0], dtype=np.int32)),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([primary, table]).writeto(path, overwrite=True)


def synthetic_fetch(url: str, dest: Path) -> bool:
    """Write one synthetic coadd product. The URL is not contacted."""
    header = _header()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.name.endswith("img-m.fits"):
        data = np.zeros((N_PIX, N_PIX), np.float32)
    elif dest.name.endswith("invvar-m.fits.gz"):
        data = np.ones((N_PIX, N_PIX), np.float32)
    elif dest.name.endswith("n-m.fits.gz"):
        data = np.full((N_PIX, N_PIX), 20, np.int16)
    else:
        raise RuntimeError(f"unexpected product {url}")
    fits.writeto(dest, data, header, overwrite=True)
    return True


def synthetic_tap(query: str) -> pd.DataFrame:
    """One LS neighbour at the source. The query text is not sent anywhere."""
    if "ls_dr9.tractor" not in query:
        raise RuntimeError("unexpected TAP query")
    return pd.DataFrame(
        {
            "ls_id": np.array([11], dtype=np.int64),
            "ra": [RA],
            "dec": [DEC],
            "type": ["PSF"],
            "flux_w1": [8.0],
            "flux_ivar_w1": [100.0],
        }
    )


def main(argv=None, *, fetch=None, tap=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--n-workers", type=int, default=1)
    args = parser.parse_args(argv)
    args.workdir.mkdir(parents=True, exist_ok=True)
    atlas = args.workdir / "synthetic-atlas.fits"
    _write_atlas(atlas)
    sources = pd.DataFrame({"source_id": [SOURCE_ID], "ra": [RA], "dec": [DEC]})
    measured = run_w34_forced(
        sources,
        args.workdir,
        bands=("w4",),
        n_workers=args.n_workers,
        fetch=synthetic_fetch if fetch is None else fetch,
        tap=synthetic_tap if tap is None else tap,
        atlas_path=atlas,
    )
    rows = forced_photometry_rows(measured)
    measured.to_parquet(args.workdir / "measurements.parquet", index=False)
    rows.to_parquet(args.workdir / "photometry_long.parquet", index=False)
    print(
        f"W34_SYNTHETIC {len(measured)} rows source_id={SOURCE_ID} "
        f"band=wise_w4 wrote {args.workdir}",
        flush=True,
    )
    return measured


if __name__ == "__main__":
    main()
