"""Inverse-Lbol unWISE stamp stacks. Tile download stays out of this module."""

from __future__ import annotations

import numpy as np

from qsokit.constants import UNWISE_PIXSCALE
from qsokit.fir.stacking import combine_stamps, inverse_lbol_weights
from qsokit.wise.photometry import measure_aperture


def cut_stamps(img, wcs, ra, dec, size: int):
    half = size // 2
    stamps, keep = [], []
    xy = wcs.all_world2pix(np.column_stack([ra, dec]), 0)
    ny, nx = img.shape
    for i, (x, y) in enumerate(xy):
        xi, yi = int(round(x)), int(round(y))
        if xi - half < 0 or yi - half < 0 or xi + half >= nx or yi + half >= ny:
            continue
        stamps.append(img[yi - half : yi + half, xi - half : xi + half].copy())
        keep.append(i)
    if not stamps:
        return np.empty((0, size, size)), np.array([], dtype=int)
    return np.asarray(stamps), np.asarray(keep, dtype=int)


def _as_tiledirs(tiledir):
    from pathlib import Path

    if isinstance(tiledir, (list, tuple)):
        return [Path(p) for p in tiledir]
    return [Path(tiledir)]


def _tile_centers(tiledir):
    ids, ra, dec = [], [], []
    seen = set()
    for root in _as_tiledirs(tiledir):
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if not p.is_dir():
                continue
            tid = p.name
            if tid in seen or len(tid) < 8 or tid[4] not in "pm":
                continue
            try:
                ra_i = int(tid[:4]) / 10.0
                sign = 1.0 if tid[4] == "p" else -1.0
                dec_i = sign * int(tid[5:]) / 10.0
            except ValueError:
                continue
            seen.add(tid)
            ids.append(tid)
            ra.append(ra_i)
            dec.append(dec_i)
    if not ids:
        raise FileNotFoundError(f"no unWISE tiles in {tiledir}")
    return np.array(ids), np.array(ra), np.array(dec)


def assign_tiles(ra, dec, tile_ids, tile_ra, tile_dec):
    ra = np.radians(np.asarray(ra, dtype=float))[:, None]
    dec = np.radians(np.asarray(dec, dtype=float))[:, None]
    tra = np.radians(tile_ra)[None, :]
    tdec = np.radians(tile_dec)[None, :]
    cosd = np.sin(dec) * np.sin(tdec) + np.cos(dec) * np.cos(tdec) * np.cos(ra - tra)
    return tile_ids[np.argmax(cosd, axis=1)]


def bootstrap_aperture(
    stamps,
    weights,
    band: str,
    *,
    n_boot: int,
    seed: int = 2,
    draws=None,
    estimator: str = "legacy",
    w_bol=None,
):
    """Bootstrap of the unWISE image list. Returns (p16, p84) in mJy.

    Legacy: internal RNG seeded per band, weighted-mean combine.
    Estimator "A"/"B": ``draws`` is a sequence of per-draw stamp-row index
    arrays shared across bands; the combine is the estimator's statistic
    (B recomputes median(w_bol) per draw).
    """
    stamps = np.asarray(stamps, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = stamps.shape[0]
    if n == 0 or (draws is None and n_boot <= 0):
        return np.nan, np.nan
    if draws is None:
        rng = np.random.default_rng(seed)
        draw_list = [rng.integers(0, n, n) for _ in range(int(n_boot))]
    else:
        draw_list = [np.asarray(d, dtype=int) for d in draws]
    if estimator != "legacy":
        from qsokit.fir.estimators import stack_image
    fluxes = np.full(len(draw_list), np.nan)
    for i, idx in enumerate(draw_list):
        if estimator == "legacy":
            stacked = combine_stamps(stamps[idx], weights=weights[idx])
        else:
            if idx.size == 0:
                continue
            wb = None if w_bol is None else np.asarray(w_bol, dtype=float)[idx]
            stacked = stack_image(stamps[idx], estimator, w_bol=wb)
        fluxes[i] = measure_aperture(stacked, band)["flux_mJy"]
    ok = fluxes[np.isfinite(fluxes)]
    if ok.size < 2:
        return np.nan, np.nan
    return float(np.percentile(ok, 16)), float(np.percentile(ok, 84))


def _stack_task(task: tuple) -> tuple[dict, object, list]:
    """One (band, bin) unWISE stack + bootstrap. Pure: no file writes.

    Draws come from ``bin_draw_seed(bidx)`` (A/B) or the legacy per-band seed,
    so the result is identical whether tasks run serially or in a pool.
    Returns (csv row, SourceId audit frame or None, used SourceIds).
    """
    import pandas as pd
    from astropy.io import fits
    from astropy.wcs import WCS

    from qsokit.errors import ContractError
    from qsokit.fir.estimators import (
        bin_draw_seed,
        member_draw_rows,
        shared_bootstrap_draws,
        stack_image,
    )
    from qsokit.ids import SourceId

    band, bidx, packed, tiledir, tile_table, n_boot, est, stamp_pix = task
    tids, tra, tdec = tile_table
    if len(packed) not in {3, 4, 5}:
        raise ContractError("unWISE bin must be (ra, dec, weight[, SourceId[, w_bol]])")
    ra, dec, w = packed[:3]
    source_ids = packed[3] if len(packed) >= 4 else None
    w_bol_in = np.asarray(packed[4], dtype=float) if len(packed) == 5 else None
    if est == "B" and w_bol_in is None:
        raise ContractError("estimator B needs w_bol in the unWISE bin")
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    w = np.asarray(w, dtype=float)
    if not (ra.shape == dec.shape == w.shape):
        raise ContractError("unWISE ra/dec/weight shapes differ")
    audit = None
    if source_ids is not None:
        source_ids = np.asarray(
            [str(SourceId.parse(s)) for s in source_ids], dtype=object
        )
        if source_ids.shape != ra.shape:
            raise ContractError("unWISE SourceId length differs from coordinates")
        if len(set(source_ids.tolist())) != len(source_ids):
            raise ContractError("duplicate SourceId in unWISE input bin")
        audit = pd.DataFrame(
            {
                "source_id": source_ids,
                "weight": w,
                "status": np.full(len(source_ids), "invalid_input", dtype=object),
                "tile_id": np.full(len(source_ids), "", dtype=object),
            }
        )
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(w) & (w > 0)
    valid_idx = np.flatnonzero(ok)
    ra, dec, w = ra[ok], dec[ok], w[ok]
    w_bol_ok = None if w_bol_in is None else w_bol_in[ok]
    if audit is not None:
        audit.loc[valid_idx, "status"] = "no_stamp"
    assigned = assign_tiles(ra, dec, tids, tra, tdec)
    stamps, ww, used_ids, kept_members, kept_w_bol = [], [], [], [], []
    for tid in np.unique(assigned):
        path = None
        name = f"unwise-{tid}-{band}-img-m.fits"
        for root in _as_tiledirs(tiledir):
            cand = root / tid / name
            if cand.is_file():
                path = cand
                break
        sel = assigned == tid
        local_idx = np.flatnonzero(sel)
        original_idx = valid_idx[local_idx]
        if audit is not None:
            audit.loc[original_idx, "tile_id"] = str(tid)
        if path is None:
            if audit is not None:
                audit.loc[original_idx, "status"] = "missing_tile"
            continue
        with fits.open(path) as hdu:
            img = np.asarray(hdu[0].data, dtype=np.float64)
            wcs = WCS(hdu[0].header)
        cut, used = cut_stamps(img, wcs, ra[sel], dec[sel], int(stamp_pix))
        if used.size == 0:
            if audit is not None:
                audit.loc[original_idx, "status"] = "outside_tile_edge"
            continue
        stamps.append(cut)
        ww.append(w[sel][used])
        kept_members.append(original_idx[used])
        if w_bol_ok is not None:
            kept_w_bol.append(w_bol_ok[sel][used])
        if audit is not None:
            used_original = original_idx[used]
            audit.loc[original_idx, "status"] = "outside_tile_edge"
            audit.loc[used_original, "status"] = "used"
            used_ids.extend(source_ids[used_original].tolist())
    if not stamps:
        raise FileNotFoundError(f"no {band} stamps for bin {bidx} in {tiledir}")
    stamps = np.concatenate(stamps, axis=0)
    ww = np.concatenate(ww)
    if est == "legacy":
        stacked = combine_stamps(stamps, weights=ww)
        lo, hi = bootstrap_aperture(
            stamps, ww, band, n_boot=n_boot, seed=2 + 10 * bidx + (band == "w4")
        )
    else:
        kept_idx = np.concatenate(kept_members)
        w_bol = np.concatenate(kept_w_bol) if kept_w_bol else None
        stacked = stack_image(stamps, est, w_bol=w_bol)
        draws = shared_bootstrap_draws(int(ok.size), n_boot, seed=bin_draw_seed(bidx))
        draw_rows = member_draw_rows(draws, kept_idx, n_members=int(ok.size))
        lo, hi = bootstrap_aperture(
            stamps,
            ww,
            band,
            n_boot=n_boot,
            draws=draw_rows,
            estimator=est,
            w_bol=w_bol,
        )
    phot = measure_aperture(stacked, band)
    row = {
        "bin": bidx,
        "band": band,
        "n_input": int(ok.size),
        "n_valid": int(ok.sum()),
        "n_src": int(stamps.shape[0]),
        "n_missing": int(ok.size - stamps.shape[0]),
        "flux_mJy": float(phot["flux_mJy"]),
        "err16_mJy": lo,
        "err84_mJy": hi,
    }
    return row, audit, used_ids


def stack_bins_from_tiles(
    bins,
    tiledir,
    dest_csv,
    *,
    bands=("w3", "w4"),
    n_boot: int,
    stamp_pix: int,
    membership_dir=None,
    estimator: str = "legacy",
    n_proc: int = 1,
):
    """Inverse-Lbol unWISE stacks with optional SourceId stamp audit.

    Bins are (ra, dec, weight[, SourceId[, w_bol]]). estimator "A"/"B" stacks
    with the estimator combine (B needs the w_bol element) and bootstraps
    with ONE member-level draw set per bin (seed 2 + 10*bin) shared by every
    band; legacy keeps the per-band seeds and weighted mean.

    ``n_proc > 1`` runs the independent (band, bin) tasks in a fork pool; the
    draws are per-bin deterministic, so the output is identical to the serial
    path. Only this process writes the CSV and the membership audits.
    """
    import csv
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from pathlib import Path

    from qsokit.errors import ContractError
    from qsokit.fir.estimators import parse_estimator

    est = parse_estimator(estimator)
    dest_csv = Path(dest_csv)
    tile_table = _tile_centers(tiledir)
    tasks = [
        (band, bidx, packed, tiledir, tile_table, int(n_boot), est, int(stamp_pix))
        for band in bands
        for bidx, packed in enumerate(bins)
    ]
    workers = max(1, min(int(n_proc), len(tasks)))
    if workers == 1:
        results = [_stack_task(t) for t in tasks]
    else:
        ctx = get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            results = list(pool.map(_stack_task, tasks))  # task order preserved
    rows = []
    for (band, bidx, *_), (row, audit, used_ids) in zip(tasks, results, strict=True):
        rows.append(row)
        if audit is not None and membership_dir is not None:
            if int((audit["status"] == "used").sum()) != len(used_ids):
                raise ContractError("unWISE used SourceId audit count mismatch")
            member_path = (
                Path(membership_dir) / f"bin{bidx}" / f"{band}_members.parquet"
            )
            member_path.parent.mkdir(parents=True, exist_ok=True)
            audit.to_parquet(member_path, index=False)
    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    with dest_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "bin",
                "band",
                "n_input",
                "n_valid",
                "n_src",
                "n_missing",
                "flux_mJy",
                "err16_mJy",
                "err84_mJy",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return dest_csv


def stack_bin(img, wcs, ra, dec, log_lbol, band: str, *, stamp_pix: int) -> dict:
    stamps, used = cut_stamps(img, wcs, ra, dec, stamp_pix)
    if used.size == 0:
        return {"n_used": 0, "flux_jy": float("nan")}
    w = inverse_lbol_weights(np.asarray(log_lbol)[used])
    stacked = combine_stamps(stamps, weights=w)
    phot = measure_aperture(stacked, band, pixscale=UNWISE_PIXSCALE)
    phot["n_used"] = int(used.size)
    phot["stacked"] = stacked
    return phot
