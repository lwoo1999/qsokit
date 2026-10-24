"""Frozen numerical contracts for spectra."""

from __future__ import annotations

import hashlib
import inspect
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from goldenutil import GoldenCase, same
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.spectra import _assets
from qsokit.spectra.build import load_desi_fits, load_sdss_txt, resample_and_normalize
from qsokit.spectra.composite import (
    SPECM_NORM_MASK,
    WW,
    composite_from_indices,
    composites_for_bins,
    sigma_pix_from_bootstraps,
)
from qsokit.spectra.fe2 import fe2_optical, fe2_uv, set_templates_for_tests
from qsokit.spectra.gauss import l2v, multi_gauss, v2l
from qsokit.spectra.lines import (
    NEV_REF_UM,
    OII_REF_UM,
    fluxes_from_params,
    load_p0s,
    process_mcmc_chain,
    run_mcmc,
    to_gaussian_components,
)
from qsokit.spectra.specm import SpecmBundle, concat_specm

TEMPLATE_SHA256 = {
    "iwz1.fit": "4df4c0daff24ad450fa908c833563abb03aeacd0b928f5bf9d618d566016e22a",
    "uvtemp.tab": "0d5797aa1769d9ed0b64203895c6cb46852f8de4e7262429fd3f70c11581b4e7",
    "p0s_highl.npy": "2c38ecea71051877b745a23b9ef11d60b0f2f12832bff35aaa78d127bc3cc451",
}
NLR_R_FID = 0.5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _params():
    return np.array([1.0, 0.3727, 0.0001, 0.4, 0.2, 0.3, 0.342, 0.3426, 0.0002, 0.0015])


@pytest.mark.parametrize("name", sorted(TEMPLATE_SHA256))
def test_packaged_template_sha256(name):
    path = _assets.packaged_template(name)
    assert path.is_file()
    assert _sha256(path) == TEMPLATE_SHA256[name]
    resource = files("qsokit").joinpath("assets", "templates", name)
    assert hashlib.sha256(resource.read_bytes()).hexdigest() == TEMPLATE_SHA256[name]


def test_paper_kwargs_are_required():
    with pytest.raises(TypeError):
        fluxes_from_params(_params())
    with pytest.raises(TypeError):
        process_mcmc_chain(np.zeros((1, 1, 1, 10)))
    with pytest.raises(TypeError):
        composites_for_bins(np.zeros((4, 2, 8)), np.zeros(4, dtype=int))


def test_oii0_uses_explicit_r():
    p = _params()
    oii, nevn, _nevb, oii0 = fluxes_from_params(p, nlr_r_fid=NLR_R_FID)
    assert oii0 == pytest.approx(oii - NLR_R_FID * nevn)


def test_narrow_nev_flux_uses_the_tied_velocity_width():
    p = _params()
    _oii, nevn, _nevb, _oii0 = fluxes_from_params(p, nlr_r_fid=NLR_R_FID)
    _oii_components, nev_components = to_gaussian_components(p)
    sigma_nevn = nev_components[2]
    expected = p[3] * sigma_nevn * np.sqrt(2.0 * np.pi) / NEV_REF_UM
    old = p[3] * p[2] * np.sqrt(2.0 * np.pi) / NEV_REF_UM
    assert nevn == pytest.approx(expected)
    assert nevn / old == pytest.approx(NEV_REF_UM / OII_REF_UM)


def test_process_mcmc_chain_percentiles():
    rng = np.random.default_rng(0)
    chain = np.broadcast_to(_params(), (2, 3, 4, 10)).copy()
    chain += rng.normal(0, 1e-06, chain.shape)
    oii, nevn, nevb, oii0 = process_mcmc_chain(chain, nlr_r_fid=NLR_R_FID)
    for arr in (oii, nevn, nevb, oii0):
        assert arr.shape == (2, 3)
        assert arr.dtype == np.float64


def test_rejects_object_and_wrong_ndim():
    with pytest.raises(ContractError, match="object"):
        process_mcmc_chain(np.array([[_params()]], dtype=object), nlr_r_fid=NLR_R_FID)
    with pytest.raises(ContractError, match="shape"):
        process_mcmc_chain(np.zeros((10, 10)), nlr_r_fid=NLR_R_FID)


def test_specm_bundle_roundtrip(tmp_path):
    flux = np.arange(8, dtype=float).reshape(2, 2, 2)
    ids = [str(SourceId.sdss(1, 2, 3)), str(SourceId.desi(11))]
    bundle = SpecmBundle(flux, ids)
    npy = tmp_path / "specm.npy"
    parquet = tmp_path / "specm_ids.parquet"
    bundle.save(npy, parquet)
    loaded = SpecmBundle.load(npy, parquet)
    same(loaded.data, bundle.data)
    assert list(loaded.ids) == list(bundle.ids)
    joined = concat_specm([bundle, bundle])
    assert joined.data.shape == (4, 2, 2)


def test_golden_arrays_match():
    golden = GoldenCase("spectra__arrays_match", "")
    x = np.linspace(-2.0, 2.0, 21)
    params = (1.5, 0.1, 0.4, -0.2, -0.3, 0.2)
    same(multi_gauss(x, *params), golden("line_166_41"))
    lam0 = np.array([0.3727, 0.3426])
    vel = np.array([-200.0, 0.0, 350.0])
    same(v2l(lam0[:, None], vel), golden("line_169_41"))
    same(l2v(lam0[:, None], v2l(lam0[:, None], vel)), golden("line_172_8"))
    same(WW, golden("line_174_20"))
    same(SPECM_NORM_MASK, golden("line_175_33"))
    rng = np.random.default_rng(1)
    cube = rng.normal(size=(6, 2, WW.size))
    idx = np.array([0, 2, 4])
    q_flux, q_err = composite_from_indices(cube, idx)
    same(q_flux, golden("line_182_24"))
    same(q_err, golden("line_183_23"))
    bin_id = np.array([0, 0, 1, 1, 2, 2])
    for got in composites_for_bins(cube, bin_id, n_bins=3):
        for left in got:
            same(left, golden("line_191_30"))
    boots = rng.normal(size=(8, 20))
    boots[0, 0] = np.nan
    q_sig = sigma_pix_from_bootstraps(boots)
    same(q_sig[0], golden("line_197_26"))
    same(q_sig[1], golden("line_198_26"))
    same(q_sig[2], golden("line_199_23"))
    same(q_sig[3], golden("line_200_23"))
    wave = np.linspace(2000.0, 4000.0, 800)
    flux = np.linspace(1.0, 2.0, wave.size)
    err = np.full(wave.size, 0.05)
    q_res = resample_and_normalize(wave, flux, err)
    same(q_res[2], golden("line_207_23"))
    same(q_res[0], golden("line_208_26"))
    same(q_res[1], golden("line_209_26"))
    p = _params()
    for left in fluxes_from_params(p, nlr_r_fid=NLR_R_FID):
        same(left, golden("line_217_26"))
    chain = np.broadcast_to(p, (2, 3, 4, 10)).copy()
    chain += rng.normal(0, 1e-06, chain.shape)
    for left in process_mcmc_chain(chain, nlr_r_fid=NLR_R_FID):
        same(left, golden("line_225_26"))
    same(load_p0s(), golden("line_226_28"))
    assert (
        inspect.signature(fluxes_from_params).parameters["nlr_r_fid"].default
        is inspect.Parameter.empty
    )
    wav = np.linspace(0.36, 0.5, 40)
    same(fe2_optical(wav, 1.0, 0.001), golden("line_234_46"))
    uv = np.linspace(0.23, 0.3, 30)
    same(fe2_uv(uv, 1.0, 0.001), golden("line_236_40"))
    toy_w = np.linspace(0.3, 0.8, 50)
    toy_f = np.sin(toy_w) + 2.0
    set_templates_for_tests(toy_f, toy_w, toy_f, toy_w)
    grid = np.linspace(0.4, 0.6, 15)
    same(fe2_optical(grid, 1.5, 0.002), golden("line_243_47"))
    ids = [str(SourceId.sdss(7, 8, 9))]
    data = rng.normal(size=(1, 2, 4))
    q_bundle = SpecmBundle(data, ids)
    same(q_bundle.data, golden("line_249_31"))
    same(list(q_bundle.ids), golden("line_250_33"))
    golden.finish()


def _native_spectrum(n=180):
    wave = np.linspace(2100.0, 4000.0, n)
    flux = 1.0 + 0.02 * np.sin(wave / 80.0)
    err = np.full(n, 0.04)
    return (wave, flux, err)


def _same_loaded(got, exp):
    assert (got[0] is None) == (exp[0] is None)
    assert got[1] == exp[1]
    if got[0] is None:
        return
    for left, right in zip(got[0], exp[0], strict=True):
        same(left, right)


def _same_resampled(got, exp):
    assert got[2] == exp[2]
    if got[0] is None:
        assert exp[0] is None and exp[1] is None
        return
    same(got[0], exp[0])
    same(got[1], exp[1])


def test_run_mcmc_matches_golden_on_tiny_chain():
    golden = GoldenCase("spectra__run_mcmc_matches_on_tiny_chain", "")
    "One seeded stretch-move chain, small enough to run in the unit test."
    pytest.importorskip("emcee")
    xs_oii = np.linspace(0.3716, 0.3738, 24)
    xs_nev = np.linspace(0.3412, 0.3434, 24)
    ys_oii = 0.3 + 0.05 * np.exp(-0.5 * ((xs_oii - 0.3727) / 0.0001) ** 2)
    ys_nev = 0.1 + 0.02 * np.exp(-0.5 * ((xs_nev - 0.3426) / 0.0002) ** 2)
    err = np.full(xs_oii.shape, 0.02)
    line_args = ((xs_oii, ys_oii, err), (xs_nev, ys_nev, err.copy()))
    kwargs = {"n_walkers": 20, "n_steps": 2, "discard": 0, "thin": 1}
    state = np.random.get_state()
    try:
        np.random.seed(12345)
        got = run_mcmc(line_args, _params(), **kwargs)
        np.random.seed(12345)
    finally:
        np.random.set_state(state)
    assert got.shape == (40, 10)
    same(got, golden("line_299_21"))
    golden.finish()


def test_file_loaders_match_golden_on_synthetic_files(tmp_path):
    golden = GoldenCase(
        "spectra__file_loaders_match_on_synthetic_files", "", tmp_path=tmp_path
    )
    from astropy.io import fits

    wave, flux, err = _native_spectrum()
    txt = tmp_path / "0.txt"
    np.savetxt(txt, np.column_stack([wave, flux, err]))
    loaded = load_sdss_txt(txt)
    _same_loaded(loaded, golden("line_311_25"))
    _same_resampled(resample_and_normalize(*loaded[0]), golden("line_314_8"))
    cols = fits.ColDefs(
        [
            fits.Column(name="wave_prereduced", format="D", array=wave),
            fits.Column(name="flux_prereduced", format="D", array=flux),
            fits.Column(name="err_prereduced", format="D", array=err),
        ]
    )
    fits_path = tmp_path / "spec.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(),
            fits.ImageHDU(),
            fits.BinTableHDU.from_columns(cols),
        ]
    ).writeto(fits_path)
    loaded = load_desi_fits(fits_path)
    _same_loaded(loaded, golden("line_335_25"))
    _same_resampled(resample_and_normalize(*loaded[0]), golden("line_338_8"))
    golden.finish()
