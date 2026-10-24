"""Fit caller-owned source/photometry tables with resumable native SED workers."""

from __future__ import annotations

import operator
import os
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import Cosmology

from qsokit.errors import ContractError
from qsokit.parallel import capture_cpu_affinity
from qsokit.sed.parallel_fit import run_parallel_records
from qsokit.sed.photometry_table import validate_photometry
from qsokit.sed.resume_hash import build_sed_model_contract, num_token
from qsokit.sed.sample_photometry import source_photometry_from_products
from qsokit.table import SourceTable


def _cosmology_contract(cosmo):
    parameters = {}
    for name, value in cosmo.parameters.items():
        parameters[name] = {
            "value": np.asarray(getattr(value, "value", value)).tolist(),
            "unit": str(getattr(value, "unit", "")),
        }
    return {
        "class": f"{type(cosmo).__module__}.{type(cosmo).__qualname__}",
        "parameters": parameters,
    }


def fit_sources(
    sources, photometry, *, cosmo, out_dir, n_workers=None, include_cal=True
) -> pd.DataFrame:
    """Return one native result_row per source in input identity order.

    ``sources`` is a DataFrame or SourceTable with source_id and positive z;
    photometry is the long exchange table accepted by validate_photometry.
    ``cosmo`` is a mandatory Astropy Cosmology; there is no default.
    The default worker count is min(4, available affinity cores / CPU count).
    Existing workers manage BLAS limits and affinity; this entry point does
    not create a second parallel implementation.

    ``out_dir`` contains resumable chunks, model_contract.json and
    results.parquet. Changing cosmology or censor thresholds refuses stale
    reuse, as do existing native model/input contracts. Use a new directory
    for a changed model contract. Worker diagnostics accompany scientific
    result columns. Failed/insufficient-band sources remain explicit rows;
    callers must inspect status/success rather than treating every CF as valid.
    """
    if not isinstance(cosmo, Cosmology):
        raise ContractError("cosmo must be an explicitly supplied Astropy Cosmology")
    frame = (
        sources.frame
        if isinstance(sources, SourceTable)
        else SourceTable(sources).frame
    )
    if "z" not in frame:
        raise ContractError("sources missing required column: z")
    try:
        z = frame["z"].to_numpy(float)
    except (TypeError, ValueError) as exc:
        raise ContractError("source z must be numeric, finite and > 0") from exc
    if not (np.isfinite(z).all() and (z > 0).all()):
        raise ContractError("source z must be finite and > 0")
    if n_workers is None:
        affinity = capture_cpu_affinity()
        n_workers = min(4, len(affinity) if affinity else (os.cpu_count() or 1))
    try:
        workers = operator.index(n_workers)
    except TypeError as exc:
        raise ContractError("n_workers must be a positive integer") from exc
    if isinstance(n_workers, bool) or workers <= 0:
        raise ContractError("n_workers must be a positive integer")
    long = validate_photometry(photometry)
    records = source_photometry_from_products(long, frame)
    contract = build_sed_model_contract(include_cal=include_cal)
    # The legacy hash omits cosmology and per-band limit_nsigma. Bind both
    # here, without changing the oracle-compatible native hash API.
    contract["fit_sources"] = {
        "version": 1,
        "cosmology": _cosmology_contract(cosmo),
        "upper_limits": [
            [r.source_id, b.band, num_token(b.limit_nsigma)]
            for r in records
            for b in r.bands
            if b.kind == "upper_limit"
        ],
    }
    result, _ = run_parallel_records(
        records,
        out_dir=Path(out_dir),
        n_workers=workers,
        include_cal=include_cal,
        model_contract=contract,
        cosmo=cosmo,
    )
    return result
