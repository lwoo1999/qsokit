"""Caller-owned signed-flux photometry -> validated native SED/CF results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from astropy.cosmology import Planck15

from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.sed.fit import fit_sources
from qsokit.sed.photometry_table import validate_photometry
from qsokit.table import SourceTable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", type=Path, help="CSV: name (or source_id), z; other metadata allowed"
    )
    parser.add_argument(
        "photometry", type=Path, help="Long CSV, flux and statistical sigma in Jy"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-workers", type=int, default=None)
    args = parser.parse_args(argv)
    sources = pd.read_csv(args.sources, dtype={"name": str, "source_id": str})
    if "source_id" not in sources:
        if "name" not in sources:
            raise ContractError("source CSV needs name or source_id")
        sources["source_id"] = [str(SourceId.ext(name)) for name in sources["name"]]
    sources = SourceTable(sources).frame
    # Preserve quality strings; let the validator's Python float conversion
    # round-trip numeric CSV values without pandas' deprecated float_precision.
    long = validate_photometry(pd.read_csv(args.photometry, dtype=str))
    # Planck15 is an example choice; fit_sources has no default cosmology.
    result = fit_sources(
        sources, long, cosmo=Planck15, out_dir=args.out_dir, n_workers=args.n_workers
    )
    sources.to_csv(args.out_dir / "sources.csv", index=False)
    result.to_csv(args.out_dir / "cf.csv", index=False)
    print(
        result[["source_id", "status", "log_cf", "log_l5100", "av_physical"]].to_string(
            index=False
        )
    )
    return result


if __name__ == "__main__":
    main()
