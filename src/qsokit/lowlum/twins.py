"""Optical nuclear subtraction and redshift-limited host twins."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from astropy.cosmology import Cosmology
from scipy.spatial import cKDTree

from qsokit.constants import AB_NMGY_CGS, C_ANGSTROM_S
from qsokit.errors import ContractError
from qsokit.table import SourceTable

OPTICAL_BANDS = ("g", "r", "z")
MASKED_FEATURES = ((1, "concentration_r", "c_masked"), (2, "dn4000", "dn_masked"))


@dataclass(frozen=True, kw_only=True)
class OpticalConfig:
    """Point-source spectrum, aperture fractions and optical masks."""

    wavelengths_angstrom: tuple[float, float, float]
    fnu_power: float
    nuclear_scale: float
    fiber_fraction: float
    outer_fraction: float
    max_r_fraction: float
    max_4000_fraction: float
    nuclear_dn4000: float
    dn4000_range: tuple[float, float]

    def __post_init__(self):
        wave = np.asarray(self.wavelengths_angstrom, float)
        if wave.shape != (3,) or not (np.isfinite(wave) & (wave > 0)).all():
            raise ContractError(
                "wavelengths_angstrom must contain positive g/r/z values"
            )
        if not (np.diff(wave) > 0).all():
            raise ContractError("g/r/z wavelengths must be strictly increasing")
        fractions = np.array(
            [
                self.fiber_fraction,
                self.outer_fraction,
                self.max_r_fraction,
                self.max_4000_fraction,
            ]
        )
        if not ((0 <= fractions) & (fractions <= 1)).all():
            raise ContractError("Aperture fractions and mask limits must be in [0, 1]")
        lo, hi = self.dn4000_range
        if not 0 < lo <= hi < np.inf:
            raise ContractError("dn4000_range must be finite, positive and ordered")
        if not (
            np.isfinite(self.fnu_power)
            and 0 <= self.nuclear_scale < np.inf
            and 0 < self.nuclear_dn4000 < np.inf
        ):
            raise ContractError("Invalid point-source spectral parameters")


@dataclass(frozen=True, kw_only=True)
class MatchConfig:
    """Coordinates, search window and host scale estimator."""

    features: tuple[str, ...]
    k: int
    dz: float
    z_slice: float
    chunk_size: int
    mad_scale: float

    def __post_init__(self):
        if not self.features or len(set(self.features)) != len(self.features):
            raise ContractError("Matching coordinates must be nonempty and distinct")
        if self.k < 1 or self.chunk_size < 1:
            raise ContractError("k and chunk_size must be positive")
        if not all(0 < x < np.inf for x in (self.dz, self.z_slice, self.mad_scale)):
            raise ContractError("Matching windows and MAD scale must be positive")


@dataclass(frozen=True)
class HostPrediction:
    """Aligned source table and optional ranked neighbour relation."""

    sources: SourceTable
    neighbors: pd.DataFrame | None


def _require(table, keys, *, context="host-prediction"):
    missing = set(keys) - set(table.frame)
    if missing:
        raise ContractError(f"Missing {context} columns: {sorted(missing)}")


def _redshift(table):
    z = table.column("z").astype(float, copy=False)
    if not (np.isfinite(z) & (z > 0)).all():
        raise ContractError("z must be finite and positive")
    return z


def _divide(x, y, mask=True):
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    good = (y != 0) & np.isfinite(y) & mask
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=good)


def _positive_log(values):
    return np.log10(values, out=np.full(values.shape, np.nan), where=values > 0)


def _nuclear_amplitudes(z, log_l5100, cosmology, config):
    distance = cosmology.luminosity_distance(z).to_value("cm")
    lnu_5100 = 10**log_l5100 / (C_ANGSTROM_S / 5100)
    observed_lnu = (1 + z) * lnu_5100 / (4 * np.pi * distance**2)
    wavelength = np.asarray(config.wavelengths_angstrom)
    slope = ((1 + z[:, None]) * 5100 / wavelength) ** config.fnu_power
    return observed_lnu[:, None] * slope / AB_NMGY_CGS * config.nuclear_scale


def _line_flux_matrix(line_flux, n):
    """Broadcast caller-supplied per-band line fluxes (nmgy) to (n, 3)."""
    if not isinstance(line_flux, Mapping):
        raise ContractError("nuclear line flux must map g/r/z bands to values")
    unknown = set(line_flux) - set(OPTICAL_BANDS)
    if unknown:
        raise ContractError(f"Unknown nuclear line bands: {sorted(unknown)}")
    line = np.zeros((n, len(OPTICAL_BANDS)))
    for band, values in line_flux.items():
        arr = np.broadcast_to(np.asarray(values, dtype=float), (n,))
        if not (np.isfinite(arr) & (arr >= 0)).all():
            raise ContractError(
                f"Nuclear line flux in band {band!r} must be finite and >= 0"
            )
        line[:, OPTICAL_BANDS.index(band)] = arr
    return line


def host_features(
    sources: SourceTable,
    *,
    cosmology: Cosmology,
    config: OpticalConfig,
    nuclear_log_l5100_key: str | None,
    nuclear_line_flux_keys: Mapping[str, str] | None = None,
) -> SourceTable:
    """Prepare host optical features from already corrected fluxes.

    The two aperture fractions describe point-source throughput inside and
    outside the aperture for the caller's seeing and PSF. Pure controls pass
    `nuclear_log_l5100_key=None`. Output D4000 is the inferred host value.

    `nuclear_line_flux_keys` optionally maps g/r/z band names to columns of
    broad-line equivalent flux in AB-equivalent nanomaggies (see
    `qsokit.sed.photon.line_band_fnu_nmgy`). The line flux is added to the
    continuum amplitude for outer-flux and concentration subtraction, without
    `nuclear_scale`; the D4000 nuclear fraction uses the continuum only.
    Omitting it reproduces the continuum-only behavior exactly.
    """
    z = _redshift(sources)
    amplitude = None
    continuum = None
    if nuclear_log_l5100_key is not None:
        _require(sources, [nuclear_log_l5100_key], context="host-feature")
        log_l5100 = sources.column(nuclear_log_l5100_key).astype(float, copy=False)
        continuum = _nuclear_amplitudes(z, log_l5100, cosmology, config)
        amplitude = continuum
    if nuclear_line_flux_keys is not None:
        if not isinstance(nuclear_line_flux_keys, Mapping):
            raise ContractError("nuclear_line_flux_keys must map band names to columns")
        _require(sources, list(nuclear_line_flux_keys.values()), context="host-feature")
        columns = {
            band: sources.frame[column].to_numpy(dtype=float, na_value=np.nan)
            for band, column in nuclear_line_flux_keys.items()
        }
        line = _line_flux_matrix(columns, len(sources))
        if continuum is None:
            continuum = np.zeros_like(line)
        amplitude = line if amplitude is None else amplitude + line
    return _host_features(sources, z, config, amplitude, continuum=continuum)


def _continuum_4000(fiber, z, config):
    g, r, _ = config.wavelengths_angstrom
    a = (np.log(4000 * (1 + z)) - np.log(g)) / np.log(r / g)
    return 10 ** ((1 - a) * _positive_log(fiber[:, 0]) + a * _positive_log(fiber[:, 1]))


def _nuclear_4000(amplitude, z, config):
    g = config.wavelengths_angstrom[0]
    return amplitude[:, 0] * (4000.0 * (1.0 + z) / g) ** -config.fnu_power


def _host_features(sources, z, config, amplitude, *, continuum=None):
    total_keys = [f"flux_{b}" for b in OPTICAL_BANDS]
    fiber_keys = [f"fiber_flux_{b}" for b in OPTICAL_BANDS]
    _require(sources, [*total_keys, *fiber_keys], context="host-feature")
    total = sources.frame[total_keys].to_numpy(dtype=float)
    fiber = sources.frame[fiber_keys].to_numpy(dtype=float)
    outer = total - fiber
    amp_r = np.zeros(len(sources))
    fraction_4000 = np.zeros(len(sources))
    if amplitude is not None:
        if config.outer_fraction:
            outer -= config.outer_fraction * amplitude
        amp_r = amplitude[:, 1]
        cont = amplitude if continuum is None else continuum
        fraction_4000 = _divide(
            config.fiber_fraction * _nuclear_4000(cont, z, config),
            _continuum_4000(fiber, z, config),
        )
        fraction_4000 = np.where(np.all(amplitude == 0.0, axis=1), 0.0, fraction_4000)

    log_g, log_r, log_z = _positive_log(outer).T
    r_total, r_fiber = total[:, 1], fiber[:, 1]
    corrected_total = r_total - amp_r
    corrected_fiber = r_fiber - config.fiber_fraction * amp_r
    fraction_r = _divide(amp_r, r_total, r_total > 0)
    valid_c = (
        (fraction_r <= config.max_r_fraction)
        & (corrected_total > 0)
        & (corrected_fiber > 0)
    )
    c = _divide(corrected_fiber, corrected_total, valid_c)
    c = np.where((c > 0) & (c <= 1), c, np.nan)

    lo, hi = config.dn4000_range
    observed_dn = sources.frame.get(
        "dn4000", pd.Series(np.nan, index=sources.frame.index)
    )
    dn = observed_dn.to_numpy(dtype=float, na_value=np.nan)
    good_dn = (
        (dn >= lo)
        & (dn <= hi)
        & (fraction_4000 >= 0)
        & (fraction_4000 <= config.max_4000_fraction)
    )
    corrected_dn = _divide(
        dn - config.nuclear_dn4000 * fraction_4000, 1 - fraction_4000, good_dn
    )
    corrected_dn = np.where(
        (corrected_dn >= lo) & (corrected_dn <= hi), corrected_dn, np.nan
    )
    return sources.assign(
        log_outer_g=log_g,
        log_outer_r=log_r,
        log_outer_z=log_z,
        outer_r=outer[:, 1],
        outer_g_r=-2.5 * (log_g - log_r),
        outer_r_z=-2.5 * (log_r - log_z),
        observed_concentration_r=_divide(r_fiber, r_total, r_total > 0),
        concentration_r=c,
        dn4000=corrected_dn,
        c_masked=~np.isfinite(c),
        dn_masked=~np.isfinite(corrected_dn),
        nonpositive_host_outer=(outer <= 0).any(axis=1),
        nucleus_exceeds_total_r=amp_r > r_total,
        nonpositive_host_fiber_r=corrected_fiber <= 0,
        amplitude_r=amp_r,
    )


def _nearest(ref_values, ref_z, query_values, query_z, config, *, minimum=None):
    """Query exact redshift-window neighbours, expanding the candidate list."""
    k = config.k
    minimum = k if minimum is None else minimum
    dz = config.dz + np.finfo(float).eps
    indices = np.full((len(query_z), k), -1, dtype=np.int64)
    distances = np.full((len(query_z), k), np.nan)
    valid_query = np.isfinite(query_values).all(axis=1)
    slice_ids = np.floor(query_z / config.z_slice).astype(int)
    for slice_id in np.unique(slice_ids[valid_query]):
        rows = np.flatnonzero((slice_ids == slice_id) & valid_query)
        z_lo, z_hi = query_z[rows].min() - dz, query_z[rows].max() + dz
        candidates = np.flatnonzero((ref_z >= z_lo) & (ref_z <= z_hi))
        size = len(candidates)
        if size < minimum:
            continue
        tree = cKDTree(ref_values[candidates])
        limit = min(size, 2 * k)
        while len(rows):
            d, local = tree.query(query_values[rows], k=list(range(1, limit + 1)))
            selected = candidates[local]
            eligible = np.abs(ref_z[selected] - query_z[rows, None]) <= dz
            n_eligible = eligible.sum(axis=1)
            complete = (n_eligible >= k) | (limit == size)
            for i in np.flatnonzero(complete & (n_eligible >= minimum)):
                take = np.flatnonzero(eligible[i])[:k]
                indices[rows[i], : len(take)] = selected[i, take]
                distances[rows[i], : len(take)] = d[i, take]
            if limit == size:
                break
            rows = rows[~complete]
            limit = min(size, 2 * limit)
    return indices, distances


def predict_host(
    targets: SourceTable,
    reference: SourceTable,
    *,
    config: MatchConfig,
    bands: tuple[str, ...],
    return_neighbors: bool,
) -> HostPrediction:
    """Predict host flux and retain signed residuals for W1 and/or W2.

    The two prepared source tables must be disjoint. Empty `bands` requests
    distances only. When `bands` is nonempty, every reference row must have
    finite fluxes in the requested bands (filter the reference table first).
    Ranked neighbours carry source IDs and one-based ranks; sources with fewer
    than k eligible neighbours remain in the source table.
    """
    if set(bands) - {"w1", "w2"} or len(bands) != len(set(bands)):
        raise ContractError("bands must select distinct members of ('w1', 'w2')")
    z_outer = ["z", "outer_r"]
    flux_keys = [f"flux_{b}" for b in bands]
    ivar_keys = [f"ivar_{b}" for b in bands]
    _require(
        targets,
        [*config.features, *z_outer, *flux_keys, *ivar_keys],
        context="host-prediction target",
    )
    _require(
        reference,
        [*config.features, *z_outer, *flux_keys],
        context="host-prediction reference",
    )
    if reference.frame.source_id.isin(targets.id_strings()).any():
        raise ContractError("Targets and reference cannot share source IDs")
    if flux_keys:
        bad_flux = [
            key
            for key in flux_keys
            if not np.isfinite(
                reference.frame[key].to_numpy(dtype=float, na_value=np.nan)
            ).all()
        ]
        if bad_flux:
            raise ContractError(
                f"Reference table contains non-finite values in {bad_flux}; "
                "filter reference rows to finite band fluxes before calling "
                "predict_host"
            )
    target_z, ref_z = _redshift(targets), _redshift(reference)
    features = list(config.features)
    scale = reference.frame[features].std(ddof=0).to_numpy()
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ContractError("Insufficient reference dispersion for matching")
    out = targets.frame.copy()
    masks = np.zeros(len(out), dtype=np.int8)
    for bit, column, flag in MASKED_FEATURES:
        if column in features:
            _require(targets, [flag], context="host-prediction target")
            masks += bit * out[flag].to_numpy(np.int8)
    out["match_mask"] = masks
    out["distance_k"] = np.nan
    for band in bands:
        out[f"host_{band}"] = np.nan
        out[f"sigma_host_{band}"] = np.nan
    pairs = []
    for mask in np.unique(masks):
        excluded = {column for bit, column, _ in MASKED_FEATURES if mask & bit}
        active = np.array([column not in excluded for column in features])
        columns = [column for column in features if column not in excluded]
        if not columns:
            raise ContractError(
                "A masked match requires at least one retained coordinate"
            )
        ref_features = reference.frame[columns].to_numpy()
        ref_ok = np.isfinite(ref_features).all(axis=1)
        ref_values = ref_features[ref_ok] / scale[active]
        pool = reference.frame.loc[ref_ok]
        query_rows = np.flatnonzero(masks == mask)
        ordered = query_rows[np.argsort(target_z[query_rows], kind="stable")]
        for first in range(0, len(ordered), config.chunk_size):
            rows = ordered[first : first + config.chunk_size]
            target = out.loc[rows]
            found, distances = _nearest(
                ref_values,
                ref_z[ref_ok],
                target[columns].to_numpy() / scale[active],
                target_z[rows],
                config,
            )
            good = found[:, -1] >= 0
            saved_rows = rows[good]
            out.loc[saved_rows, "distance_k"] = distances[good, -1]
            twins = found[good]
            if return_neighbors and len(saved_rows):
                pairs.append(
                    pd.DataFrame(
                        {
                            "source_id": np.repeat(
                                out.loc[saved_rows, "source_id"], config.k
                            ),
                            "neighbor_source_id": pool.source_id.to_numpy()[
                                twins.ravel()
                            ],
                            "rank": np.tile(
                                np.arange(1, config.k + 1), len(saved_rows)
                            ),
                            "distance": distances[good].ravel(),
                        }
                    )
                )
            if bands:
                ratios = (
                    target.loc[saved_rows, "outer_r"].to_numpy()[:, None]
                    / pool.outer_r.to_numpy()[twins]
                )
                for band in bands:
                    scaled = pool[f"flux_{band}"].to_numpy()[twins] * ratios
                    median = np.median(scaled, axis=1)
                    mad = config.mad_scale * np.median(
                        np.abs(scaled - median[:, None]), axis=1
                    )
                    out.loc[saved_rows, f"host_{band}"] = median
                    out.loc[saved_rows, f"sigma_host_{band}"] = mad
    for band in bands:
        obs = out[f"flux_{band}"].to_numpy()
        ivar = out[f"ivar_{band}"].to_numpy()
        residual = obs - out[f"host_{band}"].to_numpy()
        sigma_host = out[f"sigma_host_{band}"].to_numpy()
        score_error = np.hypot(sigma_host, np.sqrt(_divide(1, ivar, ivar > 0)))
        sigma_meas = _divide(1, np.sqrt(np.where(ivar > 0, ivar, np.nan)))
        out[f"excess_{band}"] = residual
        out[f"sigma_meas_{band}"] = sigma_meas
        out[f"sigma_tot_{band}"] = np.hypot(sigma_host, sigma_meas)
        out[f"s_{band}"] = _divide(residual, score_error, score_error > 0)
        out[f"f_{band}"] = _divide(residual, obs)
    neighbors = None
    if return_neighbors:
        neighbors = (
            pd.concat(pairs, ignore_index=True)
            if pairs
            else pd.DataFrame(
                columns=["source_id", "neighbor_source_id", "rank", "distance"]
            )
        )
    return HostPrediction(SourceTable(out, copy=False), neighbors)
