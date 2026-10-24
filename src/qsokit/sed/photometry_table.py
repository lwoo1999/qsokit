"""Validate the common long-table exchange format without censoring data."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from qsokit.errors import ContractError
from qsokit.ids import as_source_id
from qsokit.sed.linear import ALLOWED_NONIR_BANDS, BandMeasurement

PHOTOMETRY_COLUMNS = (
    "source_id",
    "band",
    "fnu_jy",
    "sigma_stat_jy",
    "kind",
    "cal_frac",
    "cal_version",
    "source",
    "limit_nsigma",
    "ph_qual",
    "cc_flag",
)
_REQUIRED = frozenset(PHOTOMETRY_COLUMNS) - {
    "cal_frac",
    "limit_nsigma",
    "ph_qual",
    "cc_flag",
}


def _optional_float(value):
    return None if pd.isna(value) else float(value)


def _optional_string(value):
    return None if pd.isna(value) or value == "" else str(value)


def validate_photometry(long: pd.DataFrame) -> pd.DataFrame:
    """Return a validated copy, with canonical identities and all exchange columns.

    Required columns are source_id, band, fnu_jy, sigma_stat_jy, kind,
    cal_version and source. Missing optional cal_frac, limit_nsigma, ph_qual and
    cc_flag columns are filled with nulls. Extra metadata columns are retained.
    Flux remains signed. A positive finite limit_nsigma is mandatory only for
    upper_limit; gaussian and blend_upper must leave it null. No measurement
    is dropped, reclassified, or assigned an invented limit.
    """
    if not isinstance(long, pd.DataFrame):
        raise ContractError("photometry must be a pandas DataFrame")
    if not long.columns.is_unique:
        raise ContractError("photometry has duplicate column names")
    missing = _REQUIRED - set(long.columns)
    if missing:
        raise ContractError(f"photometry missing required columns: {sorted(missing)}")
    frame = long.copy()
    for name in PHOTOMETRY_COLUMNS:
        if name not in frame:
            frame[name] = None
    validated = []
    seen = set()
    for pos, row in enumerate(frame.to_dict("records")):
        try:
            sid = str(as_source_id(row["source_id"]))
            if (
                not isinstance(row["band"], str)
                or row["band"] not in ALLOWED_NONIR_BANDS
            ):
                raise ContractError(
                    f"band {row['band']!r} is not an allowed no-NIR band"
                )
            for name in ("cal_version", "source"):
                if not isinstance(row[name], str) or not row[name].strip():
                    raise ContractError(f"{name} must be a nonempty provenance string")
            measurement = BandMeasurement(
                band=row["band"],
                fnu_jy=float(row["fnu_jy"]),
                sigma_stat_jy=float(row["sigma_stat_jy"]),
                kind=row["kind"],
                cal_frac=_optional_float(row["cal_frac"]),
                cal_version=row["cal_version"],
                source=row["source"],
                limit_nsigma=_optional_float(row["limit_nsigma"]),
                ph_qual=_optional_string(row["ph_qual"]),
                cc_flag=_optional_string(row["cc_flag"]),
            )
            key = (sid, measurement.band)
            if key in seen:
                raise ContractError(f"duplicate source_id/band: {key!r}")
            seen.add(key)
            validated.append({**row, **asdict(measurement), "source_id": sid})
        except (ContractError, TypeError, ValueError) as exc:
            raise ContractError(
                f"photometry row {pos} (source_id={row['source_id']!r}): {exc}"
            ) from exc
    columns = list(PHOTOMETRY_COLUMNS) + [
        c for c in frame if c not in PHOTOMETRY_COLUMNS
    ]
    return pd.DataFrame(validated, columns=columns, index=frame.index)
