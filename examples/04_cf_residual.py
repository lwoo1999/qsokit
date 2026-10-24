"""Fit CF residuals using caller-supplied black-hole masses, never invented ones."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.cf import residual_cf_k
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.io import write_json_atomic
from qsokit.table import SourceTable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results",
        type=Path,
        help="CF CSV or parquet with source_id, log_cf, log_l5100, z",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        help="Optional source CSV with name (or source_id), log_mbh",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    frame = (
        pd.read_parquet(args.results)
        if args.results.suffix == ".parquet"
        else pd.read_csv(args.results)
    )
    frame = SourceTable(frame).frame
    if "log_mbh" not in frame and args.sources is not None:
        metadata = pd.read_csv(args.sources, dtype={"name": str, "source_id": str})
        if "source_id" not in metadata:
            if "name" not in metadata:
                raise ContractError("source CSV needs name or source_id")
            metadata["source_id"] = [
                str(SourceId.ext(name)) for name in metadata["name"]
            ]
        metadata = SourceTable(metadata).frame
        if "log_mbh" not in metadata:
            raise ContractError("source CSV needs caller-supplied log_mbh")
        frame = frame.merge(
            metadata[["source_id", "log_mbh"]],
            on="source_id",
            how="left",
            validate="one_to_one",
            sort=False,
        )
    missing = {"log_cf", "log_l5100", "z", "log_mbh"} - set(frame.columns)
    if missing:
        raise ContractError(
            f"CF residual input missing {sorted(missing)}; "
            "log_mbh must be supplied by the caller"
        )
    cf = frame["log_cf"].to_numpy(float)
    if "success" in frame:
        cf = np.where(frame["success"].eq(True), cf, np.nan)
    residual, coef = residual_cf_k(cf, frame["log_l5100"], frame["z"], frame["log_mbh"])
    frame["log_cf_k"] = residual
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / "cf_residual.csv", index=False)
    coefficients = dict(zip(("k1", "k2", "k3", "b"), coef.tolist(), strict=True))
    write_json_atomic(args.out_dir / "cf_k_coefficients.json", coefficients)
    print(f"CF_k coefficients: {coefficients}")
    print(frame[["source_id", "log_cf_k"]].to_string(index=False))
    return frame


if __name__ == "__main__":
    main()
