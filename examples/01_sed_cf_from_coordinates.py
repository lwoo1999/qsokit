"""Known source coordinates -> primary LS DR9 photometry -> native SED/CF fits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from astropy.cosmology import Planck15

from qsokit.catalogs.datalab import tap_csv
from qsokit.catalogs.ls_dr9_tap import query_ls_dr9
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.sed.fit import fit_sources
from qsokit.sed.ls_photometry import ls_dr9_photometry
from qsokit.table import SourceTable


def main(argv=None, *, tap=tap_csv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", type=Path, help="CSV: name (or source_id), ra, dec, z"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-workers", type=int, default=None)
    parser.add_argument("--radius-arcsec", type=float, default=1.0)
    parser.add_argument("--w3-censor-nsigma", type=float, default=3.0)
    parser.add_argument(
        "--include-ls-w4",
        action="store_true",
        help="Opt in to LS W4, known to be ~40%% higher than AllWISE",
    )
    args = parser.parse_args(argv)
    sources = pd.read_csv(args.sources, dtype={"name": str, "source_id": str})
    if "source_id" not in sources:
        if "name" not in sources:
            raise ContractError("source CSV needs name or source_id")
        sources["source_id"] = [str(SourceId.ext(name)) for name in sources["name"]]
    sources = SourceTable(sources).frame
    if "z" not in sources:
        raise ContractError("source CSV needs z")
    matches = query_ls_dr9(sources, radius_arcsec=args.radius_arcsec, tap=tap)
    long = ls_dr9_photometry(
        matches,
        w3_censor_nsigma=args.w3_censor_nsigma,
        include_ls_w4=args.include_ls_w4,
    )
    # Planck15 is an example choice; fit_sources has no default cosmology.
    result = fit_sources(
        sources, long, cosmo=Planck15, out_dir=args.out_dir, n_workers=args.n_workers
    )
    sources.to_csv(args.out_dir / "sources.csv", index=False)
    matches.to_parquet(args.out_dir / "ls_dr9_matches.parquet", index=False)
    long.to_csv(args.out_dir / "photometry_long.csv", index=False)
    result.to_csv(args.out_dir / "cf.csv", index=False)
    print(
        f"LS DR9: {int(matches.matched.sum())}/{len(sources)} matched; "
        f"{int(result.success.sum())} successful fits"
    )
    print(
        result[["source_id", "status", "log_cf", "log_l5100", "av_physical"]].to_string(
            index=False
        )
    )
    return result


if __name__ == "__main__":
    main()
