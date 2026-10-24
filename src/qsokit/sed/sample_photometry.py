"""Assemble no-NIR SourcePhotometry from catalog rows and AllWISE nearest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.catalogs.ls_dr9_w34 import LsW12Rows, LsW34Rows
from qsokit.catalogs.photometry_rows import (
    FOLD_RULE,
    DesiOpticalRows,
    DesiW12Rows,
    SdssRows,
    align_frame_by_source_id,
    load_desi_bl_w12_by_id,
    load_desi_optical_by_id,
    load_sdss_photometry_by_id,
    wanted_source_ids,
)
from qsokit.errors import AlignmentError, ContractError
from qsokit.ids import SourceId
from qsokit.sed.linear import (
    BandMeasurement,
    SourcePhotometry,
    allwise_w34_bands,
    assemble_source_photometry,
    desi_bl_w12_bands,
    desi_optical_bands,
    ls_dr9_w12_bands,
    ls_dr9_w34_bands,
    sdss_optical_bands,
    unwise_w12_bands,
)
from qsokit.table import SOURCE_ID_COL, SourceTable


def _map_ids(ids) -> dict[str, int]:
    out: dict[str, int] = {}
    for i, sid in enumerate(ids):
        key = str(SourceId.parse(str(sid)))
        if key in out:
            raise ContractError(f"duplicate source_id: {key}")
        out[key] = i
    return out


def _lookup(mapping: dict[str, int], source_id: str, *, label: str) -> int:
    if source_id not in mapping:
        raise AlignmentError(f"{label} missing source_id {source_id}")
    return mapping[source_id]


def _allwise_w34(row: pd.Series) -> tuple[BandMeasurement, ...]:
    n_matches = row["n_matches"] if "n_matches" in row.index else 1
    if pd.isna(n_matches) or int(n_matches) <= 0:
        return ()
    return allwise_w34_bands(
        w3flux=row.get("w3flux", np.nan),
        w3sigflux=row.get("w3sigflux", np.nan),
        w4flux=row.get("w4flux", np.nan),
        w4sigflux=row.get("w4sigflux", np.nan),
        ph_qual="" if pd.isna(row.get("ph_qual", "")) else str(row.get("ph_qual", "")),
        cc_flags=""
        if pd.isna(row.get("cc_flags", ""))
        else str(row.get("cc_flags", "")),
    )


def build_sample_photometry(
    parents: SourceTable,
    *,
    sdss: SdssRows,
    desi_opt: DesiOpticalRows,
    desi_w12: DesiW12Rows | None,
    allwise: pd.DataFrame | None = None,
    ls_w34: LsW34Rows | None = None,
    desi_ls_w12: LsW12Rows | None = None,
    sdss_ls_w12: LsW12Rows | None = None,
) -> list[SourcePhotometry]:
    if (allwise is None) == (ls_w34 is None):
        raise ContractError("exactly one of allwise / ls_w34 must be given")
    if (desi_w12 is None) == (desi_ls_w12 is None):
        raise ContractError(
            "exactly one DESI W1/W2 source (BL or LS DR9) must be given"
        )
    ids = wanted_source_ids(parents.id_strings())
    if list(parents.id_strings()) != ids:
        raise AlignmentError("parent source_id failed SourceId parse roundtrip")
    aw = align_frame_by_source_id(allwise, ids) if allwise is not None else None
    ls_map = _map_ids(ls_w34.source_id) if ls_w34 is not None else None
    sdss_map = _map_ids(sdss.source_id)
    sdss_w12_map = _map_ids(sdss_ls_w12.source_id) if sdss_ls_w12 is not None else None
    opt_map = _map_ids(desi_opt.source_id)
    w12_map = _map_ids((desi_w12 if desi_w12 is not None else desi_ls_w12).source_id)
    z = parents.column("z")
    survey = parents.column("survey")
    records: list[SourcePhotometry] = []
    for i, sid in enumerate(ids):
        kind = str(survey[i])
        if kind == "sdss":
            j = _lookup(sdss_map, sid, label="DR16Q")
            optical = sdss_optical_bands(
                psfflux=sdss.psfflux[j],
                psfflux_ivar=sdss.psfflux_ivar[j],
                extinction=sdss.extinction[j],
            )
            if sdss_ls_w12 is not None:  # LS DR9; unfilled -> absent, no DR16Q fallback
                assert sdss_w12_map is not None
                js = _lookup(sdss_w12_map, sid, label="SDSS LS DR9 W1/W2")
                w12 = ls_dr9_w12_bands(
                    w1_flux=sdss_ls_w12.flux_w1[js],
                    w1_ivar=sdss_ls_w12.ivar_w1[js],
                    w2_flux=sdss_ls_w12.flux_w2[js],
                    w2_ivar=sdss_ls_w12.ivar_w2[js],
                )
            else:
                w12 = unwise_w12_bands(
                    w1_flux=sdss.w1_flux[j],
                    w1_ivar=sdss.w1_ivar[j],
                    w2_flux=sdss.w2_flux[j],
                    w2_ivar=sdss.w2_ivar[j],
                )
        elif kind == "desi":
            j = _lookup(opt_map, sid, label="BL optical")
            k = _lookup(
                w12_map,
                sid,
                label="BL WISE" if desi_w12 is not None else "LS DR9 W1/W2",
            )
            optical = desi_optical_bands(
                flux_g=desi_opt.flux_g[j],
                flux_r=desi_opt.flux_r[j],
                flux_z=desi_opt.flux_z[j],
                ivar_g=desi_opt.ivar_g[j],
                ivar_r=desi_opt.ivar_r[j],
                ivar_z=desi_opt.ivar_z[j],
                ebv=desi_opt.ebv[j],
                ls_id=desi_opt.ls_id[j],
            )
            if desi_ls_w12 is not None:  # no BL fallback for missing/invalid LS
                w12 = ls_dr9_w12_bands(
                    w1_flux=desi_ls_w12.flux_w1[k],
                    w1_ivar=desi_ls_w12.ivar_w1[k],
                    w2_flux=desi_ls_w12.flux_w2[k],
                    w2_ivar=desi_ls_w12.ivar_w2[k],
                )
            else:
                w12 = desi_bl_w12_bands(
                    w1=desi_w12.w1[k],
                    w1_err=desi_w12.w1_err[k],
                    w2=desi_w12.w2[k],
                    w2_err=desi_w12.w2_err[k],
                )
        elif kind == "ext":
            raise ContractError(
                "catalog assembly does not support ext; use photometry products"
            )
        else:
            raise ContractError(f"unknown survey {kind!r} for {sid}")
        if ls_w34 is not None:
            assert ls_map is not None
            jw = _lookup(ls_map, sid, label="LS DR9 W34")
            w34 = ls_dr9_w34_bands(
                w3_flux=ls_w34.flux_w3[jw],
                w3_ivar=ls_w34.ivar_w3[jw],
                w4_flux=ls_w34.flux_w4[jw],
                w4_ivar=ls_w34.ivar_w4[jw],
            )
            w34_source = "ls_dr9_tractor"
        else:
            assert aw is not None
            w34 = _allwise_w34(aw.iloc[i])
            w34_source = "allwise_dn"
        records.append(
            assemble_source_photometry(
                sid,
                z=float(z[i]),
                optical=optical,
                w12=w12,
                w34=w34,
                w34_source=w34_source,
            )
        )
    return records


def photometry_products(
    records: list[SourcePhotometry],
    *,
    parents: SourceTable,
    sdss: SdssRows,
    desi_opt: DesiOpticalRows,
    desi_w12: DesiW12Rows | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ids = wanted_source_ids(parents.id_strings())
    rec_ids = [r.source_id for r in records]
    if len(set(rec_ids)) != len(rec_ids):
        raise ContractError("duplicate source_id in photometry records")
    if len(records) != len(ids):
        raise AlignmentError(
            f"photometry records len {len(records)} vs parents {len(ids)}"
        )
    if rec_ids != ids:
        raise AlignmentError("photometry records not aligned to parent SourceId order")
    rec_map = {r.source_id: r for r in records}
    sdss_mult = {
        str(s): int(m)
        for s, m in zip(sdss.source_id, sdss.raw_multiplicity, strict=True)
    }
    opt_mult = {
        str(s): int(m)
        for s, m in zip(desi_opt.source_id, desi_opt.raw_multiplicity, strict=True)
    }
    w12_mult = (
        {}
        if desi_w12 is None  # LS DR9 W1/W2: unique targetid -> ls_id rows
        else {
            str(s): int(m)
            for s, m in zip(desi_w12.source_id, desi_w12.raw_multiplicity, strict=True)
        }
    )
    long_rows: list[dict] = []
    source_rows: list[dict] = []
    n_neg_by_band: dict[str, int] = {}
    n_missing_w12 = 0
    n_missing_w34 = 0
    n_incomplete_w12 = 0
    n_incomplete_w34 = 0
    n_missing_optical = 0
    n_zero_bands = 0
    for sid, survey, z in zip(
        ids, parents.column("survey"), parents.column("z"), strict=True
    ):
        rec = rec_map[sid]
        names = [b.band for b in rec.bands]
        n_opt = sum(1 for b in rec.bands if not b.band.startswith("wise_"))
        n_w12 = sum(1 for b in rec.bands if b.band in {"wise_w1", "wise_w2"})
        n_w34 = sum(1 for b in rec.bands if b.band in {"wise_w3", "wise_w4"})
        n_neg = sum(1 for b in rec.bands if b.fnu_jy < 0)
        if n_opt == 0:
            n_missing_optical += 1
        if n_w12 == 0:
            n_missing_w12 += 1
        if n_w12 < 2:
            n_incomplete_w12 += 1
        if n_w34 == 0:
            n_missing_w34 += 1
        if n_w34 < 2:
            n_incomplete_w34 += 1
        if len(rec.bands) == 0:
            n_zero_bands += 1
        source_rows.append(
            {
                SOURCE_ID_COL: sid,
                "survey": str(survey),
                "z": float(z),
                "n_bands": len(rec.bands),
                "n_optical": n_opt,
                "n_w12": n_w12,
                "n_w34": n_w34,
                "n_negative": n_neg,
                "raw_multiplicity_optical": sdss_mult.get(sid, opt_mult.get(sid, 1)),
                "raw_multiplicity_wise": sdss_mult.get(sid, w12_mult.get(sid, 1)),
                "bands": ",".join(names),
            }
        )
        for band in rec.bands:
            if band.fnu_jy < 0:
                n_neg_by_band[band.band] = n_neg_by_band.get(band.band, 0) + 1
            long_rows.append(
                {
                    SOURCE_ID_COL: sid,
                    "survey": str(survey),
                    "z": float(z),
                    "band": band.band,
                    "fnu_jy": band.fnu_jy,
                    "sigma_stat_jy": band.sigma_stat_jy,
                    "cal_version": band.cal_version,
                    "source": band.source,
                    "kind": band.kind,
                    "cal_frac": np.nan if band.cal_frac is None else band.cal_frac,
                    "ph_qual": band.ph_qual,
                    "cc_flag": band.cc_flag,
                    "limit_nsigma": np.nan
                    if band.limit_nsigma is None
                    else band.limit_nsigma,
                }
            )
    long = pd.DataFrame(long_rows)
    sources = pd.DataFrame(source_rows)
    if list(sources[SOURCE_ID_COL]) != ids:
        raise AlignmentError("sources table not aligned to parent SourceId order")
    band_counts = long["band"].value_counts().to_dict() if len(long) else {}
    summary = {
        "n_source": len(ids),
        "n_sdss": int((parents.frame["survey"] == "sdss").sum()),
        "n_desi": int((parents.frame["survey"] == "desi").sum()),
        "n_band_rows": int(len(long)),
        "n_source_zero_bands": n_zero_bands,
        "n_missing_optical": n_missing_optical,
        "n_missing_w12": n_missing_w12,
        "n_missing_w34": n_missing_w34,
        "n_incomplete_w12": n_incomplete_w12,
        "n_incomplete_w34": n_incomplete_w34,
        "n_negative_fnu": int(sum(n_neg_by_band.values())),
        "n_negative_by_band": n_neg_by_band,
        "n_band_by_name": {str(k): int(v) for k, v in band_counts.items()},
        "long_fields": list(long.columns) if len(long) else [],
        "source_fields": list(sources.columns),
        "source_ids": ids,
        "desi_n_optical_folded": int((desi_opt.raw_multiplicity > 1).sum()),
        "desi_n_wise_folded": 0
        if desi_w12 is None
        else int((desi_w12.raw_multiplicity > 1).sum()),
        "desi_optical_multiplicity_max": int(desi_opt.raw_multiplicity.max())
        if len(desi_opt.source_id)
        else 0,
        "desi_wise_multiplicity_max": int(desi_w12.raw_multiplicity.max())
        if desi_w12 is not None and len(desi_w12.source_id)
        else 0,
        "fold_rule": FOLD_RULE,
    }
    n_ext = int((parents.frame["survey"] == "ext").sum())
    if n_ext:
        summary["n_ext"] = n_ext
    return long, sources, summary


def linear_sample_from_loaded(
    parents: SourceTable,
    *,
    sdss: SdssRows,
    desi_opt: DesiOpticalRows,
    desi_w12: DesiW12Rows | None,
    allwise: pd.DataFrame | None = None,
    ls_w34: LsW34Rows | None = None,
    desi_ls_w12: LsW12Rows | None = None,
    sdss_ls_w12: LsW12Rows | None = None,
) -> tuple[list[SourcePhotometry], pd.DataFrame, pd.DataFrame, dict]:
    """Join already-loaded catalog rows. Does not re-read FITS."""
    records = build_sample_photometry(
        parents,
        sdss=sdss,
        desi_opt=desi_opt,
        desi_w12=desi_w12,
        allwise=allwise,
        ls_w34=ls_w34,
        desi_ls_w12=desi_ls_w12,
        sdss_ls_w12=sdss_ls_w12,
    )
    long, sources, summary = photometry_products(
        records, parents=parents, sdss=sdss, desi_opt=desi_opt, desi_w12=desi_w12
    )
    return records, long, sources, summary


def linear_sample_from_catalogs(
    parents: SourceTable,
    *,
    allwise: pd.DataFrame,
    lyke_path: Path,
    bl_optical_path: Path,
    bl_wise_path: Path,
) -> tuple[list[SourcePhotometry], pd.DataFrame, pd.DataFrame, dict]:
    ids = wanted_source_ids(parents.id_strings())
    if any(s.startswith("ext:") for s in ids):
        raise ContractError(
            "catalog assembly does not support ext; use coordinate photometry"
        )
    sdss_ids = [s for s in ids if s.startswith("sdss:")]
    desi_ids = [s for s in ids if s.startswith("desi:")]
    sdss = load_sdss_photometry_by_id(lyke_path, sdss_ids)
    desi_opt = load_desi_optical_by_id(bl_optical_path, desi_ids)
    desi_w12 = load_desi_bl_w12_by_id(bl_wise_path, desi_ids)
    return linear_sample_from_loaded(
        parents,
        sdss=sdss,
        desi_opt=desi_opt,
        desi_w12=desi_w12,
        allwise=allwise,
    )


def _optional_str(val) -> str | None:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return None
    text = str(val)
    if text in {"", "nan", "None"}:
        return None
    return text


def source_photometry_from_products(
    long: pd.DataFrame, sources: pd.DataFrame
) -> list[SourcePhotometry]:
    """Rebuild SourcePhotometry in sources SourceId order. z from sources."""
    if SOURCE_ID_COL not in sources.columns or SOURCE_ID_COL not in long.columns:
        raise ContractError("missing source_id")
    ids = wanted_source_ids(sources[SOURCE_ID_COL])
    if list(sources[SOURCE_ID_COL]) != ids:
        raise AlignmentError("sources source_id failed SourceId parse roundtrip")
    needed = {"band", "fnu_jy", "sigma_stat_jy", "cal_version", "source", "kind"}
    missing = needed - set(long.columns)
    if missing:
        raise ContractError(f"long missing {sorted(missing)}")
    zmap = {sid: float(z) for sid, z in zip(ids, sources["z"], strict=True)}
    parsed_long = [str(SourceId.parse(str(s))) for s in long[SOURCE_ID_COL]]
    extra = [s for s in parsed_long if s not in zmap]
    if extra:
        raise AlignmentError(f"long has source_id not in sources, e.g. {extra[0]}")
    buckets: dict[str, list[BandMeasurement]] = {sid: [] for sid in ids}
    has_cal = "cal_frac" in long.columns
    has_qph = "ph_qual" in long.columns
    has_cc = "cc_flag" in long.columns
    has_lim = "limit_nsigma" in long.columns
    for i, sid in enumerate(parsed_long):
        row = long.iloc[i]
        cal = row["cal_frac"] if has_cal else np.nan
        buckets[sid].append(
            BandMeasurement(
                band=str(row["band"]),
                fnu_jy=float(row["fnu_jy"]),
                sigma_stat_jy=float(row["sigma_stat_jy"]),
                cal_version=str(row["cal_version"]),
                source=str(row["source"]),
                kind=str(row["kind"]),
                cal_frac=None if pd.isna(cal) else float(cal),
                ph_qual=_optional_str(row["ph_qual"]) if has_qph else None,
                cc_flag=_optional_str(row["cc_flag"]) if has_cc else None,
                limit_nsigma=(
                    float(row["limit_nsigma"])
                    if has_lim and pd.notna(row["limit_nsigma"])
                    else None
                ),
            )
        )
    return [
        SourcePhotometry(source_id=sid, z=zmap[sid], bands=tuple(buckets[sid]))
        for sid in ids
    ]
