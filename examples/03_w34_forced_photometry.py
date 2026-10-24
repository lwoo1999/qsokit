"""Forced unWISE W3/W4 photometry for a source list.

Reads a CSV or parquet file with columns ``name, ra, dec`` (the same shape as
examples 01 and 02; ``name`` becomes ``ext:<name>``) or ``source_id, ra, dec``.
Use parquet when coordinates must survive bit for bit (some pandas versions
parse CSV floats with a last-digit error). Writes into --workdir:

- w34_manifest.json                   (source set, bands, atlas/PSF/core hashes)
- measurements/<tile>.<band>.parquet  (unscaled measurement rows)
- measurements.parquet                (the same rows, input order)
- photometry_long.parquet             (long table, W4 flux and sigma times K)
- w34_run.json                        (scientific_acceptance: false; K is not stored)

A different source set, atlas, PSF, or core refuses this workdir and names the
keys. Pass K to ``forced_photometry_rows``, not to this script.

The packaged W4 kernel and K were fit on an SDSS/DESI quasar sample and are
not scientifically accepted (held-out T1-T3 passed; frozen A2/A3 injection
tests did not). No W3 image-photometry K is packaged. See
qsokit.wise.w34_pipeline.

``--n-workers`` sets the pool size (``--workers`` is the same flag). Offline
tests inject fetch= and tap=. The default clients download unWISE tiles from
NERSC and query the NOIRLab Data Lab.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.wise.w34_pipeline import forced_photometry_rows, run_w34_forced


def _load_sources(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        sources = pd.read_parquet(path)
    else:
        sources = pd.read_csv(path, dtype={"name": str, "source_id": str})
    if "source_id" not in sources.columns:
        if "name" not in sources.columns:
            raise ContractError("source file needs name or source_id")
        sources = sources.copy()
        sources["source_id"] = [str(SourceId.ext(name)) for name in sources["name"]]
    return sources


def main(argv=None, *, fetch=None, tap=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--bands", nargs="+", default=["w4"])
    parser.add_argument("--atlas", type=Path, default=None)
    parser.add_argument("--psf-dir", type=Path, default=None)
    parser.add_argument("--core-dir", type=Path, default=None)
    parser.add_argument(
        "--n-workers",
        "--workers",
        dest="n_workers",
        type=int,
        default=None,
        help="Worker processes. --workers is the same option.",
    )
    args = parser.parse_args(argv)
    sources = _load_sources(args.sources)
    measured = run_w34_forced(
        sources,
        args.workdir,
        bands=tuple(args.bands),
        n_workers=args.n_workers,
        fetch=fetch,
        tap=tap,
        psf_dir=args.psf_dir,
        atlas_path=args.atlas,
        core_dir=args.core_dir,
    )
    rows = forced_photometry_rows(measured)
    args.workdir.mkdir(parents=True, exist_ok=True)
    measured.to_parquet(args.workdir / "measurements.parquet", index=False)
    rows.to_parquet(args.workdir / "photometry_long.parquet", index=False)
    print(
        f"W34_FORCED {len(measured)} rows, "
        f"scientific_acceptance=false, wrote {args.workdir}",
        flush=True,
    )
    return measured


if __name__ == "__main__":
    main()
