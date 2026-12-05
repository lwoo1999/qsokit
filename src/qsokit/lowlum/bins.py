"""Stratified cells, OLS covariate residualization, and equal-n bin assignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from qsokit.binning import bin_equal_n
from qsokit.errors import ContractError
from qsokit.table import SourceTable

from .twins import _require


@dataclass(frozen=True, kw_only=True)
class CellConfig:
    """Configuration for within-group host and Balmer-decrement cells."""

    group_key: str
    host_key: str
    eligible_key: str | None
    n_host: int
    n_decrement: int | None
    ha_flux_key: str | None
    hb_flux_key: str | None
    hb_snr_key: str | None
    hb_snr_min: float | None
    decrement_key: str | None
    hb_detected_key: str | None
    stratify_undetected_by_host: bool
    host_missing_cell: bool

    def __post_init__(self) -> None:
        if self.n_host < 1:
            raise ContractError(f"n_host must be >= 1, got {self.n_host}")
        if self.n_decrement is None:
            return
        if self.n_decrement < 1:
            raise ContractError(f"n_decrement must be >= 1, got {self.n_decrement}")
        has_pre = self.decrement_key is not None or self.hb_detected_key is not None
        has_raw = any(
            x is not None
            for x in (
                self.ha_flux_key,
                self.hb_flux_key,
                self.hb_snr_key,
                self.hb_snr_min,
            )
        )
        if has_pre and has_raw:
            raise ContractError(
                "Supply precomputed decrement keys or raw Hα/Hβ keys, not both"
            )
        if has_pre:
            if self.decrement_key is None or self.hb_detected_key is None:
                raise ContractError(
                    "Both decrement_key and hb_detected_key are required"
                )
        elif has_raw:
            if (
                self.ha_flux_key is None
                or self.hb_flux_key is None
                or self.hb_snr_key is None
                or self.hb_snr_min is None
                or not np.isfinite(self.hb_snr_min)
            ):
                raise ContractError(
                    "Raw decrements require ha_flux_key, hb_flux_key, "
                    "hb_snr_key and finite hb_snr_min"
                )
        else:
            raise ContractError(
                "Decrement cells require either precomputed or raw Hα/Hβ inputs"
            )


def _eligible_mask(sources: SourceTable, eligible_key: str | None) -> np.ndarray:
    if eligible_key is None:
        return np.ones(len(sources), dtype=bool)
    _require(sources, (eligible_key,), context="eligibility")
    series = sources.frame[eligible_key]
    if series.isna().any() or not pd.api.types.is_bool_dtype(series):
        raise ContractError(f"{eligible_key!r} must be a non-null boolean column")
    return series.to_numpy(dtype=bool)


def make_cells(sources: SourceTable, *, config: CellConfig) -> SourceTable:
    """Assign within-group host or host-by-decrement cells on eligible rows.

    Row order within each cell is preserved for deterministic tie breaking.
    Ineligible rows receive empty cell labels and nullable ``<NA>`` strata.
    """
    _require(sources, (config.group_key, config.host_key), context="cell-assignment")
    eligible = _eligible_mask(sources, config.eligible_key)
    n = len(sources)
    groups = sources.column(config.group_key)
    if any(not isinstance(g, str) or not g for g in groups[eligible]):
        raise ContractError(
            f"{config.group_key!r} must contain nonempty strings on eligible rows"
        )
    host = sources.frame[config.host_key].to_numpy(dtype=float, na_value=np.nan)

    host_stratum = pd.Series(pd.NA, index=sources.frame.index, dtype="Int64")
    cell = np.full(n, "", dtype=object)
    host_missing = np.zeros(n, dtype=bool)

    balmer_dec: np.ndarray | None = None
    hb_detected: np.ndarray | None = None
    ext_stratum: pd.Series | None = None

    if config.n_decrement is not None:
        ext_stratum = pd.Series(pd.NA, index=sources.frame.index, dtype="Int64")
        if config.decrement_key is not None:
            assert config.hb_detected_key is not None
            _require(
                sources,
                (config.decrement_key, config.hb_detected_key),
                context="cell-assignment",
            )
            balmer_dec = sources.frame[config.decrement_key].to_numpy(
                dtype=float, na_value=np.nan
            )
            det_series = sources.frame[config.hb_detected_key]
            if det_series.isna().any() or not pd.api.types.is_bool_dtype(det_series):
                raise ContractError(
                    f"{config.hb_detected_key!r} must be a non-null boolean column"
                )
            hb_detected = det_series.to_numpy(dtype=bool)
        else:
            assert (
                config.ha_flux_key is not None
                and config.hb_flux_key is not None
                and config.hb_snr_key is not None
                and config.hb_snr_min is not None
            )
            _require(
                sources,
                (config.ha_flux_key, config.hb_flux_key, config.hb_snr_key),
                context="cell-assignment",
            )
            ha = sources.frame[config.ha_flux_key].to_numpy(
                dtype=float, na_value=np.nan
            )
            hb = sources.frame[config.hb_flux_key].to_numpy(
                dtype=float, na_value=np.nan
            )
            snr = sources.frame[config.hb_snr_key].to_numpy(
                dtype=float, na_value=np.nan
            )
            pos = np.isfinite(ha) & (ha > 0) & np.isfinite(hb) & (hb > 0)
            balmer_dec = np.where(pos, ha / np.where(pos, hb, 1.0), np.nan)
            hb_detected = pos & np.isfinite(snr) & (snr >= config.hb_snr_min)

    work = sources
    log_dec_key = "_qsokit_log10_balmer_dec"
    if balmer_dec is not None:
        assert hb_detected is not None
        log_dec = np.full(n, np.nan, dtype=float)
        pos_dec = np.isfinite(balmer_dec) & (balmer_dec > 0)
        log_dec[pos_dec] = np.log10(balmer_dec[pos_dec])
        work = sources.assign(**{log_dec_key: log_dec})

    for group in dict.fromkeys(groups[eligible]):
        gmask = eligible & (groups == group)
        hmiss = gmask & (~np.isfinite(host))
        if hmiss.any():
            if not config.host_missing_cell:
                raise ContractError(
                    f"Non-finite {config.host_key!r} on eligible rows in {group!r}"
                )
            host_missing[hmiss] = True
            cell[hmiss] = f"{group}_host_missing"

        ghave = gmask & np.isfinite(host)
        if config.n_decrement is None:
            if ghave.any():
                h_arr = bin_equal_n(
                    sources, mask=ghave, key=config.host_key, n_bins=config.n_host
                )
                idx = np.flatnonzero(ghave)
                host_stratum.iloc[idx] = h_arr[idx]
                for i in idx:
                    cell[i] = f"{group}_h{int(h_arr[i])}"
            continue

        assert (
            hb_detected is not None
            and balmer_dec is not None
            and ext_stratum is not None
        )
        det = ghave & hb_detected
        undet = ghave & (~hb_detected)

        if det.any():
            if not (np.isfinite(balmer_dec[det]) & (balmer_dec[det] > 0)).all():
                raise ContractError(
                    f"Detected rows in {group!r} require finite positive decrements"
                )
            h_arr = bin_equal_n(
                work, mask=det, key=config.host_key, n_bins=config.n_host
            )
            det_idx = np.flatnonzero(det)
            host_stratum.iloc[det_idx] = h_arr[det_idx]
            for h in range(config.n_host):
                sub = det & (h_arr == h)
                if not sub.any():
                    continue
                e_arr = bin_equal_n(
                    work, mask=sub, key=log_dec_key, n_bins=config.n_decrement
                )
                sub_idx = np.flatnonzero(sub)
                ext_stratum.iloc[sub_idx] = e_arr[sub_idx]
                for i in sub_idx:
                    cell[i] = f"{group}_h{h}_e{int(e_arr[i])}"

        if undet.any():
            undet_idx = np.flatnonzero(undet)
            ext_stratum.iloc[undet_idx] = config.n_decrement
            if config.stratify_undetected_by_host:
                hu_arr = bin_equal_n(
                    sources, mask=undet, key=config.host_key, n_bins=config.n_host
                )
                host_stratum.iloc[undet_idx] = hu_arr[undet_idx]
                for i in undet_idx:
                    cell[i] = f"{group}_undet_h{int(hu_arr[i])}"
            else:
                cell[undet_idx] = f"{group}_undet"

    df = sources.frame.copy()
    df["host_stratum"] = host_stratum
    df["cell"] = cell
    if config.n_decrement is not None:
        df["balmer_dec"] = balmer_dec
        df["hb_detected"] = hb_detected
        df["ext_stratum"] = ext_stratum
    if config.host_missing_cell:
        df["host_missing"] = host_missing
    return SourceTable(df, copy=False)


def add_redshift_covariate(
    sources: SourceTable, *, z_key: str, out_key: str
) -> SourceTable:
    """Add ``log10(1 + z)`` as an explicit regression covariate column."""
    _require(sources, (z_key,), context="redshift-covariate")
    z = sources.frame[z_key].to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(z) & (z > -1.0)).all():
        raise ContractError(f"{z_key!r} must be finite and > -1")
    return sources.assign(**{out_key: np.log10(1.0 + z)})


@dataclass(frozen=True, kw_only=True)
class OLSConfig:
    """Configuration for per-group OLS residualization and pairs bootstrap."""

    add_intercept: bool
    n_boot: int
    interval: tuple[float, float]
    orthogonality_tol: float
    eligible_key: str | None
    residual_key: str

    def __post_init__(self) -> None:
        if self.n_boot < 0:
            raise ContractError(f"n_boot must be >= 0, got {self.n_boot}")
        lo, hi = self.interval
        if not (0.0 <= lo < hi <= 1.0):
            raise ContractError(f"Invalid bootstrap interval {self.interval}")
        if not (np.isfinite(self.orthogonality_tol) and self.orthogonality_tol > 0):
            raise ContractError("orthogonality_tol must be finite and positive")
        if not self.residual_key:
            raise ContractError("residual_key must be nonempty")


@dataclass(frozen=True)
class ResidualGroupFit:
    """Per-group OLS coefficients, diagnostics, and pairs-bootstrap intervals."""

    n: int
    parameter_names: tuple[str, ...]
    coefficients: dict[str, dict[str, float | list[float] | None]]
    r2: dict[str, float | list[float]]
    sd_raw: float
    sd_residual: float
    sd_ratio: float
    pearson_raw_vs_residual: float
    spearman_raw_vs_residual: float
    covariate_vif: dict[str, float]
    rank: int
    design_condition: float


@dataclass(frozen=True)
class ResidualFit:
    """Aligned source table with regression residuals and per-group fit records."""

    sources: SourceTable
    groups: dict[str, ResidualGroupFit]


def _fit_ols_group(
    y: np.ndarray,
    cov_arrays: list[np.ndarray],
    covariate_keys: tuple[str, ...],
    config: OLSConfig,
    rng: np.random.Generator | None,
) -> tuple[np.ndarray, ResidualGroupFit]:
    n = len(y)
    if not np.isfinite(y).all():
        raise ContractError("Non-finite response values on eligible rows")
    for key, arr in zip(covariate_keys, cov_arrays, strict=True):
        if not np.isfinite(arr).all():
            raise ContractError(f"Non-finite covariate {key!r} on eligible rows")

    cols = list(cov_arrays)
    names = list(covariate_keys)
    if config.add_intercept:
        cols.append(np.ones(n, dtype=float))
        names.append("intercept")
    X = np.column_stack(cols)
    p = X.shape[1]
    if n <= p:
        raise ContractError(
            f"OLS requires more eligible rows than parameters (n={n}, p={p})"
        )

    beta, _, rank, svals = np.linalg.lstsq(X, y, rcond=None)
    if int(rank) < p:
        raise ContractError(
            f"Rank-deficient OLS design matrix: rank={int(rank)} < p={p}"
        )
    yhat = X @ beta
    resid = y - yhat

    Q, _ = np.linalg.qr(X, mode="reduced")
    resid_qr = y - Q @ (Q.T @ y)
    if float(np.max(np.abs(resid - resid_qr))) > config.orthogonality_tol:
        raise ContractError("OLS residual failed QR projection orthogonality check")
    n_cov = len(covariate_keys)
    for j in range(n_cov):
        if np.std(X[:, j]) > 0 and np.std(resid) > 0:
            corr = abs(float(pearsonr(resid, X[:, j]).statistic))
            if corr > config.orthogonality_tol:
                raise ContractError(
                    f"OLS residual not orthogonal to {covariate_keys[j]!r} "
                    f"(|r|={corr:.3e})"
                )

    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum(resid**2))
    if ss_tot <= 0:
        raise ContractError("Zero variance in OLS response on eligible rows")
    r2 = float(1.0 - ss_res / ss_tot)
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - p))
    sd_y = float(np.std(y, ddof=1))
    sd_resid = float(np.std(resid, ddof=1))

    s2 = ss_res / (n - p)
    cov_ols = s2 * np.linalg.inv(X.T @ X)
    se_ols = np.sqrt(np.diag(cov_ols))

    if n_cov >= 2:
        corr_x = np.corrcoef(X[:, :n_cov].T)
        vif_vals = np.diag(np.linalg.inv(corr_x))
        vif = {covariate_keys[j]: float(vif_vals[j]) for j in range(n_cov)}
    else:
        vif = {covariate_keys[0]: 1.0}

    coef_summary: dict[str, dict[str, float | list[float] | None]] = {}
    if config.n_boot > 0:
        if rng is None:
            raise ContractError("rng is required when n_boot > 0")
        draws_b = np.empty((config.n_boot, p), dtype=float)
        draws_r2 = np.empty(config.n_boot, dtype=float)
        for k in range(config.n_boot):
            idx = rng.integers(0, n, size=n)
            Xk = X[idx]
            yk = y[idx]
            bk, _, _, _ = np.linalg.lstsq(Xk, yk, rcond=None)
            rk = yk - Xk @ bk
            draws_b[k] = bk
            tot_k = float(np.sum((yk - yk.mean()) ** 2))
            draws_r2[k] = 1.0 - float(np.sum(rk**2)) / tot_k if tot_k > 0 else np.nan
        for j, name in enumerate(names):
            lo, hi = np.quantile(draws_b[:, j], config.interval)
            sd_b = float(np.std(draws_b[:, j], ddof=1))
            coef_summary[name] = {
                "value": float(beta[j]),
                "ci": [float(lo), float(hi)],
                "boot_sd": sd_b,
                "z": float(beta[j] / sd_b) if sd_b > 0 else None,
                "ols_se": float(se_ols[j]),
            }
        r2_lo, r2_hi = np.quantile(draws_r2[np.isfinite(draws_r2)], config.interval)
        r2_summary: dict[str, float | list[float]] = {
            "value": r2,
            "ci": [float(r2_lo), float(r2_hi)],
            "adj_r2": adj_r2,
        }
    else:
        for j, name in enumerate(names):
            coef_summary[name] = {
                "value": float(beta[j]),
                "ols_se": float(se_ols[j]),
            }
        r2_summary = {"value": r2, "adj_r2": adj_r2}

    fit = ResidualGroupFit(
        n=int(n),
        parameter_names=tuple(names),
        coefficients=coef_summary,
        r2=r2_summary,
        sd_raw=sd_y,
        sd_residual=sd_resid,
        sd_ratio=float(sd_resid / sd_y),
        pearson_raw_vs_residual=float(pearsonr(y, resid).statistic),
        spearman_raw_vs_residual=float(spearmanr(y, resid).statistic),
        covariate_vif=vif,
        rank=int(rank),
        design_condition=float(svals[0] / svals[-1]),
    )
    return resid, fit


def residualize(
    sources: SourceTable,
    *,
    value_key: str,
    covariate_keys: tuple[str, ...],
    group_key: str | None,
    config: OLSConfig,
    rng: np.random.Generator | None,
) -> ResidualFit:
    """Regress ``value_key`` on ``covariate_keys`` per group via OLS.

    Uses ``np.linalg.lstsq(..., rcond=None)``, rejects non-finite inputs and
    rank-deficient designs on eligible rows, and verifies orthogonality via QR.
    """
    if not covariate_keys or len(set(covariate_keys)) != len(covariate_keys):
        raise ContractError("covariate_keys must be nonempty and distinct")
    required = [value_key, *covariate_keys]
    if group_key is not None:
        required.append(group_key)
    _require(sources, required, context="OLS residualization")

    eligible = _eligible_mask(sources, config.eligible_key)
    n = len(sources)
    values = sources.frame[value_key].to_numpy(dtype=float, na_value=np.nan)
    cov_full = [
        sources.frame[k].to_numpy(dtype=float, na_value=np.nan) for k in covariate_keys
    ]
    out_resid = np.full(n, np.nan, dtype=float)
    group_fits: dict[str, ResidualGroupFit] = {}

    if group_key is None:
        partitions: list[tuple[str, np.ndarray]] = [("all", eligible)]
    else:
        gvals = sources.column(group_key)
        if any(not isinstance(g, str) or not g for g in gvals[eligible]):
            raise ContractError(
                f"{group_key!r} must contain nonempty strings on eligible rows"
            )
        partitions = [
            (str(label), eligible & (gvals == label))
            for label in dict.fromkeys(gvals[eligible])
        ]

    for label, mask in partitions:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        resid, fit = _fit_ols_group(
            values[idx],
            [arr[idx] for arr in cov_full],
            covariate_keys,
            config,
            rng,
        )
        out_resid[idx] = resid
        group_fits[label] = fit

    return ResidualFit(
        sources=sources.assign(**{config.residual_key: out_resid}),
        groups=group_fits,
    )


def assign_bins(
    sources: SourceTable,
    *,
    value_key: str,
    cell_key: str,
    group_key: str | None,
    n_fine: int,
    merge_factor: int,
    eligible_key: str | None,
) -> SourceTable:
    """Assign 1-based equal-n fine bins per cell and merged coarse bins.

    Delegates tie-preserving equal-n ranking to :func:`qsokit.binning.bin_equal_n`.
    Ineligible rows receive nullable ``<NA>`` in all bin columns.
    """
    if n_fine < 1 or merge_factor < 1 or (n_fine % merge_factor) != 0:
        raise ContractError(
            f"n_fine ({n_fine}) must be a positive multiple of "
            f"merge_factor ({merge_factor})"
        )
    req = [value_key, cell_key]
    if group_key is not None:
        req.append(group_key)
    _require(sources, req, context="bin-assignment")

    eligible = _eligible_mask(sources, eligible_key)
    cells = sources.column(cell_key)
    if any(not isinstance(c, str) or not c for c in cells[eligible]):
        raise ContractError(
            f"{cell_key!r} must contain nonempty cell labels on eligible rows"
        )

    idx_index = sources.frame.index
    bin_fine = pd.Series(pd.NA, index=idx_index, dtype="Int64")
    bin_coarse = pd.Series(pd.NA, index=idx_index, dtype="Int64")
    extra_cols: dict[str, pd.Series] = {}

    if group_key is None:
        group_masks: list[tuple[str | None, np.ndarray]] = [(None, eligible)]
    else:
        gvals = sources.column(group_key)
        if any(not isinstance(g, str) or not g for g in gvals[eligible]):
            raise ContractError(
                f"{group_key!r} must contain nonempty strings on eligible rows"
            )
        group_masks = [
            (str(g), eligible & (gvals == g)) for g in dict.fromkeys(gvals[eligible])
        ]

    for g_label, g_mask in group_masks:
        g_fine = pd.Series(pd.NA, index=idx_index, dtype="Int64")
        g_coarse = pd.Series(pd.NA, index=idx_index, dtype="Int64")
        for c_label in dict.fromkeys(cells[g_mask]):
            cmask = g_mask & (cells == c_label)
            if not cmask.any():
                continue
            b0 = bin_equal_n(sources, mask=cmask, key=value_key, n_bins=n_fine)
            cidx = np.flatnonzero(cmask)
            fine_vals = b0[cidx].astype(np.int64) + 1
            coarse_vals = (fine_vals - 1) // merge_factor + 1
            bin_fine.iloc[cidx] = fine_vals
            bin_coarse.iloc[cidx] = coarse_vals
            if g_label is not None:
                g_fine.iloc[cidx] = fine_vals
                g_coarse.iloc[cidx] = coarse_vals
        if g_label is not None:
            extra_cols[f"bin_fine_{g_label}"] = g_fine
            extra_cols[f"bin_coarse_{g_label}"] = g_coarse

    df = sources.frame.copy()
    df["bin_fine"] = bin_fine
    df["bin_coarse"] = bin_coarse
    for col_name, series in extra_cols.items():
        df[col_name] = series
    return SourceTable(df, copy=False)
