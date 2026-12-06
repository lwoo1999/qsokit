"""Fit and serialize layer- and mask-specific Student-t noise distributions."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

from qsokit.errors import ContractError
from qsokit.table import SourceTable

from .twins import MatchConfig, OpticalConfig


@dataclass(frozen=True, kw_only=True)
class MixtureConfig:
    components: tuple[int, ...]
    nu_floor: float
    scale_floor: float
    center_quantiles: tuple[float, float]
    init_scale: float
    init_nu_above_floor: float
    starts: int
    perturbation: float
    maxiter: int
    xatol: float
    fatol: float
    adaptive: bool


@dataclass(frozen=True, kw_only=True)
class KernelConfig:
    layers: tuple[str, ...]
    min_weighted_native: int
    min_unique_preferred: int
    min_unique_available: int
    seed_offset: int
    layer_stride: int
    photometry_convention: str
    mixture: MixtureConfig

    def __post_init__(self):
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ContractError("Kernel layers must be nonempty and distinct")
        if (
            not 1 <= self.min_unique_available <= self.min_unique_preferred
            or self.min_weighted_native < 1
        ):
            raise ContractError("Invalid kernel population limits")
        mix = self.mixture
        if (
            not mix.components
            or min(mix.components) < 1
            or mix.starts < 1
            or min(
                mix.nu_floor, mix.scale_floor, mix.init_scale, mix.init_nu_above_floor
            )
            <= 0
            or not 0 <= mix.center_quantiles[0] <= mix.center_quantiles[1] <= 1
        ):
            raise ContractError("Invalid mixture configuration")


@dataclass(frozen=True)
class NoiseKernel:
    params: tuple[tuple[float, float, float, float], ...]
    native_n: int
    native_unique: int
    n: int
    n_unique: int
    source: str
    nll: float | None
    bic: dict[int, float]

    @property
    def available(self):
        return bool(self.params)


@dataclass(frozen=True)
class KernelSet:
    """Fitted distributions with ordered components and an explicit missing state."""

    kernels: dict[tuple[str, int], NoiseKernel]
    photometry_convention: str
    config_sha256: str

    def parameters(self, layer, mask):
        entry = self.kernels.get((layer, mask))
        if entry is None or not entry.available:
            raise ContractError(
                f"No available noise kernel for layer {layer!r}, mask {mask}"
            )
        return entry.params

    def to_dict(self):
        return {
            "version": 1,
            "photometry_convention": self.photometry_convention,
            "config_sha256": self.config_sha256,
            "kernels": [
                {"layer": layer, "mask": mode, **asdict(kernel)}
                for (layer, mode), kernel in self.kernels.items()
            ],
        }

    @classmethod
    def from_dict(cls, data):
        if data["version"] != 1:
            raise ContractError("Unsupported W2 noise kernel format")
        entries = {}
        for row in data["kernels"]:
            params = tuple(tuple(p) for p in row["params"])
            if params:
                arr = np.asarray(params, float)
                if (
                    arr.shape != (len(params), 4)
                    or not np.isfinite(arr).all()
                    or not (arr[:, [0, 2, 3]] > 0).all()
                    or not np.isclose(arr[:, 0].sum(), 1)
                ):
                    raise ContractError("Invalid Student-t mixture parameters")
            key = row["layer"], row["mask"]
            if key in entries or key[1] not in (0, 1, 2, 3):
                raise ContractError(f"Invalid or duplicate kernel key {key}")
            entries[key] = NoiseKernel(
                params,
                row["native_n"],
                row["native_unique"],
                row["n"],
                row["n_unique"],
                row["source"],
                row["nll"],
                {int(k): v for k, v in row["bic"].items()},
            )
        return cls(entries, data["photometry_convention"], data["config_sha256"])


@dataclass(frozen=True)
class KernelFit:
    """Serializable kernels and optional physical-source audit tables."""

    kernels: KernelSet
    draws: dict[tuple[str, int | None, str], SourceTable]


def _student_t_lognorm(nu):
    """Log normalization of the unit Student-t density.

    Uses -log B(nu/2, 1/2) - log(nu)/2, which equals
    log Gamma((nu+1)/2) - log Gamma(nu/2) - log(nu*pi)/2 but stays accurate
    for very large nu, where the difference of two log-gamma values cancels.
    """
    nu = np.asarray(nu, float)
    return -betaln(nu / 2, 0.5) - 0.5 * np.log(nu)


def mixture_logpdf(s, params):
    """Return log density in standardized flux residuals."""
    s = np.asarray(s, float)
    out = np.full(s.shape, -np.inf)
    for w, mu, sigma, nu in params:
        z = (s - mu) / sigma
        logt = (
            _student_t_lognorm(nu) - np.log(sigma) - (nu + 1) / 2 * np.log1p(z**2 / nu)
        )
        out = np.logaddexp(out, np.log(w) + logt)
    return out


def _fit_mixture(x, k, config, seed):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    scale = max(np.std(x), config.scale_floor)

    def unpack(p):
        logits = np.concatenate([p[: k - 1], [0.0]])
        w = np.exp(logits - np.logaddexp.reduce(logits))
        m, ls, ln = np.split(p[k - 1 :], 3)
        return [
            (w[i], m[i], np.exp(ls[i]), np.exp(ln[i]) + config.nu_floor)
            for i in range(k)
        ]

    def nll(p):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ll = mixture_logpdf(x, unpack(p))
        if not np.isfinite(ll).all():
            return 1e30
        return float(-ll.sum())

    init_mu = np.quantile(x, np.linspace(*config.center_quantiles, k)) / scale
    p0 = np.concatenate(
        [
            np.zeros(k - 1),
            init_mu,
            np.full(k, np.log(config.init_scale)),
            np.full(k, np.log(config.init_nu_above_floor)),
        ]
    )

    def expand(p):
        m = p[k - 1 : 2 * k - 1] * scale
        ls = p[2 * k - 1 : 3 * k - 1] + np.log(scale)
        return np.concatenate([p[: k - 1], m, ls, p[3 * k - 1 :]])

    rng = np.random.default_rng(seed)
    best = None
    for trial in range(config.starts):
        pp = (
            p0.copy()
            if trial == 0
            else p0 + rng.normal(0, config.perturbation, len(p0))
        )
        result = minimize(
            nll,
            expand(pp),
            method="Nelder-Mead",
            options={
                "maxiter": config.maxiter,
                "xatol": config.xatol,
                "fatol": config.fatol,
                "adaptive": config.adaptive,
            },
        )
        if best is None or result.fun < best.fun:
            best = result
    bic = 2 * float(best.fun) + len(best.x) * np.log(len(x))
    return tuple(unpack(best.x)), float(best.fun), float(bic)


def fit_noise_kernels(
    controls,
    reference,
    pairs,
    luminosity_by_layer,
    *,
    cosmology,
    optical_config: OpticalConfig,
    match_config: MatchConfig,
    injection_config,
    kernel_config: KernelConfig,
    seed,
    return_draws,
):
    """Fit W2 thermal-zero kernels from isolated controls and optical luminosities.

    Baseline matched draws are weighted by multiplicity per physical source.
    Sparse modes retry with additional masks on those same sources, then on
    the full kernel pool with unit weights. Preserve the input order of
    both the full pool and the selected paired hosts.
    """
    from .validate import _check_role, inject_nuclei

    _check_role(controls, "kernel")
    _check_role(reference, "reference")
    if not {
        "target_source_id",
        "control_source_id",
        "kernel_layer",
        "replicate",
        "draw",
    } <= set(pairs):
        raise ContractError("Invalid kernel pair table")
    if (
        not pairs["control_source_id"].isin(controls.id_strings()).all()
        or pairs.duplicated(["target_source_id", "replicate", "draw"]).any()
    ):
        raise ContractError("Kernel pair table has foreign IDs or duplicate draw keys")

    entries, draws = {}, {}
    by_id = controls.frame.set_index("source_id", drop=False)

    def simulate(target, lum, weight, layer, mode, source, random_seed):
        mask = 0 if mode is None else mode
        result = inject_nuclei(
            target,
            reference,
            log_l5100=lum,
            c_true=-np.inf,
            recovery_log_l5100=None,
            cosmology=cosmology,
            optical_config=optical_config,
            match_config=match_config,
            config=replace(injection_config, forced_mask=mask),
            rng=np.random.default_rng(random_seed),
        ).sources
        with np.errstate(divide="ignore", invalid="ignore"):
            score = result.column("delta_w2") / result.column("sigma_tot_w2")
        if return_draws:
            draws[layer, mode, source] = result.assign(weight=weight, noise_score=score)
        return score, result.column("match_mask")

    cfg = kernel_config
    for i, layer in enumerate(cfg.layers):
        lum = np.asarray(luminosity_by_layer[layer], float)
        if lum.ndim != 1 or not len(lum) or not np.isfinite(lum).all():
            raise ContractError(
                f"Missing finite optical luminosities for layer {layer!r}"
            )
        uses = (
            pairs.loc[pairs["kernel_layer"].eq(layer)]
            .groupby("control_source_id", sort=True)
            .size()
        )
        target = SourceTable(by_id.loc[by_id.index.isin(uses.index)])
        weights = uses.loc[target.id_strings()].to_numpy()
        draw_seed = seed + cfg.seed_offset + cfg.layer_stride * i
        sampled = np.random.default_rng(draw_seed).choice(
            lum, len(target), replace=True
        )
        n_score, n_mode = simulate(
            target, sampled, weights, layer, None, "native", draw_seed + 1
        )
        full_lum = None
        for mode in (0, 1, 2, 3):
            s, modes, w = n_score, n_mode, weights
            valid = np.isfinite(s) & (modes == mode)
            native_n, native_unique = int(weights[valid].sum()), int(valid.sum())
            source = "native"
            if (
                native_n < cfg.min_weighted_native
                or native_unique < cfg.min_unique_preferred
            ):
                source = "matched_forced_mask"
                s, modes = simulate(
                    target, sampled, w, layer, mode, source, draw_seed + 1
                )
                valid = np.isfinite(s) & (modes == mode)
            if valid.sum() < cfg.min_unique_preferred:
                source = "full_pool_forced_mask"
                if full_lum is None:
                    full_lum = np.random.default_rng(draw_seed + 2).choice(
                        lum, len(controls), replace=True
                    )
                w = np.ones(len(controls), dtype=int)
                s, modes = simulate(
                    controls, full_lum, w, layer, mode, source, draw_seed + 3
                )
                valid = np.isfinite(s) & (modes == mode)
            n, unique = int(w[valid].sum()), int(valid.sum())
            params, nll, bic = (), None, {}
            if unique >= cfg.min_unique_available:
                values = np.repeat(s[valid], w[valid])
                fits = [
                    _fit_mixture(values, k, cfg.mixture, seed + j)
                    for j, k in enumerate(cfg.mixture.components)
                ]
                params, nll, _ = min(fits, key=lambda fit: fit[2])
                bic = {
                    k: fit[2]
                    for k, fit in zip(cfg.mixture.components, fits, strict=True)
                }
            entries[layer, mode] = NoiseKernel(
                params, native_n, native_unique, n, unique, source, nll, bic
            )

    config_json = json.dumps(
        [asdict(c) for c in (optical_config, match_config, injection_config, cfg)],
        sort_keys=True,
        allow_nan=False,
    )
    fingerprint = sha256(
        (config_json + cosmology.to_format("yaml")).encode()
    ).hexdigest()
    return KernelFit(KernelSet(entries, cfg.photometry_convention, fingerprint), draws)
