"""Build rest-frame photometry tuples for the hot+cold fitter."""

from __future__ import annotations

import numpy as np

from qsokit.sed.filters import (
    _Ugriz,
    _Wise,
    decam_mag_to_lum,
    freq_ukidss,
    get_rsr_decam,
    get_rsr_ukidss,
    ukidss_zp_jy,
    wave_decam,
    wave_ukidss,
)

# Cardelli+1989 R_V=3.1 A/E(B-V) for UKIDSS YJHK (Y interpolated).
UKIDSS_A_OVER_EBV = np.array([1.13, 0.87, 0.54, 0.35])
_M_PER_MPC = 3.08568e22
_SYSTEMS: dict[int, tuple] = {}


def _systems(cosmo):
    """One ugriz/WISE pair per cosmology object. RSR files load once."""
    key = id(cosmo)
    hit = _SYSTEMS.get(key)
    if hit is not None and hit[0] is cosmo:
        return hit[1], hit[2]
    ugriz = _Ugriz(cosmo=cosmo)
    wise = _Wise(cosmo=cosmo)
    _SYSTEMS[key] = (cosmo, ugriz, wise)
    return ugriz, wise


def _flux_to_lum_ukidss(flux, flux_unc, z, *, cosmo):
    dist = cosmo.luminosity_distance(z).value * _M_PER_MPC
    lum = np.log10(flux) + np.log10(freq_ukidss) + np.log10(4 * np.pi * dist**2) + 7
    lum_unc = flux_unc / flux / np.log(10)
    return lum, lum_unc


def prepare_data_from_lyke20(data: dict, *, include_nir: bool = True, cosmo):
    """ugriz + UKIDSS YJHK (2MASS JHK fallback) + WISE from a Lyke20-like dict.

    ``include_nir=False`` drops every 2MASS/UKIDSS band so the infrared
    constraint is WISE only.
    """
    ugriz, wise = _systems(cosmo)
    z = data["z"]
    wavelength: list[float] = []
    rsr: list = []
    lum: list[float] = []
    lum_unc: list[float] = []

    ugriz_dered = data["psfmag"] - data["extinction"]
    ugriz_err = data["psfmagerr"]
    lum_ugriz, lum_ugriz_unc = ugriz.mag_to_lum(ugriz_dered, ugriz_err, z)
    for i in range(5):
        if ugriz_err[i] > 0:
            wavelength.append(ugriz.wavelength[i] / (1 + z))
            rsr.append(ugriz.rsr[i].redshift(z))
            lum.append(lum_ugriz[i])
            lum_unc.append(lum_ugriz_unc[i])

    if include_nir:
        rsr_ukidss = get_rsr_ukidss()
        ukidss = np.array(
            [data["yflux"], data["jflux"], data["hflux"], data["kflux"]], dtype=float
        )
        ukidss_err = np.array(
            [
                data["yflux_err"],
                data["jflux_err"],
                data["hflux_err"],
                data["kflux_err"],
            ],
            dtype=float,
        )

        tmass_mag = data.get("tmass_mag")
        if tmass_mag is not None:
            tmass_mag = np.asarray(tmass_mag, dtype=float)
            tmass_err = np.asarray(data["tmass_err"], dtype=float)
            extinction = np.asarray(data["extinction"], dtype=float)
            ebv = extinction[1] / 3.793 if extinction[1] > 0 else 0.0
            for i, b in enumerate((1, 2, 3)):
                if np.isfinite(ukidss[b]) and ukidss[b] > 0:
                    continue
                m, e = tmass_mag[i], tmass_err[i]
                if np.isfinite(m) and m > 0 and np.isfinite(e) and e > 0:
                    fnu = (
                        10 ** (-0.4 * (m - UKIDSS_A_OVER_EBV[b] * ebv))
                        * ukidss_zp_jy[b]
                        * 1e-26
                    )
                    ukidss[b] = fnu
                    ukidss_err[b] = fnu * e * np.log(10) / 2.5

        ok_uk = np.isfinite(ukidss) & (ukidss > 0)
        if ok_uk.any():
            lum_ukidss, lum_ukidss_unc = _flux_to_lum_ukidss(
                np.where(ok_uk, ukidss, 1.0),
                np.where(ok_uk, ukidss_err, 1.0),
                z,
                cosmo=cosmo,
            )
            for i in np.where(ok_uk)[0]:
                wavelength.append(wave_ukidss[i] / (1 + z))
                rsr.append(rsr_ukidss[i].redshift(z))
                lum.append(lum_ukidss[i])
                lum_unc.append(lum_ukidss_unc[i])

    wise1234 = np.array(
        [
            data["W1_MAG"],
            data["W2_MAG"],
            data.get("W3_MAG", -1),
            data.get("W4_MAG", -1),
        ],
        dtype=float,
    )
    wise1234_err = np.array(
        [
            data["W1_MAG_ERR"],
            data["W2_MAG_ERR"],
            data.get("W3_MAG_ERR", 0),
            data.get("W4_MAG_ERR", 0),
        ],
        dtype=float,
    )
    lum_wise, lum_wise_unc = wise.mag_to_lum(wise1234, wise1234_err, z)
    for i in range(4):
        if wise1234[i] > 0:
            wavelength.append(wise.wavelength[i] / (1 + z))
            rsr.append(wise.rsr[i].redshift(z))
            lum.append(lum_wise[i])
            lum_unc.append(lum_wise_unc[i])

    return rsr, wavelength, lum, lum_unc


def prepare_data_from_desi(data: dict, *, include_nir: bool = True, cosmo):
    """LS grz(i) + UKIDSS YJHK + WISE from a DESI photometry dict.

    ``include_nir=False`` drops UKIDSS/2MASS so the infrared constraint is WISE only.
    """
    _ugriz, wise = _systems(cosmo)
    z = data["z"]
    wavelength: list[float] = []
    rsr: list = []
    lum: list[float] = []
    lum_unc: list[float] = []

    rsr_decam = get_rsr_decam()
    decam_mag = np.asarray(data["decam_mag"], dtype=float)
    decam_err = np.asarray(data["decam_err"], dtype=float)
    ok = np.isfinite(decam_mag) & np.isfinite(decam_err) & (decam_err > 0)
    if ok.any():
        lum_griz, lum_griz_unc = decam_mag_to_lum(
            np.where(ok, decam_mag, 0.0),
            np.where(ok, decam_err, 1.0),
            z,
            cosmo=cosmo,
        )
        for i in np.where(ok)[0]:
            wavelength.append(wave_decam[i] / (1 + z))
            rsr.append(rsr_decam[i].redshift(z))
            lum.append(lum_griz[i])
            lum_unc.append(lum_griz_unc[i])

    if include_nir:
        rsr_ukidss = get_rsr_ukidss()
        uk_mag = np.asarray(data["uk_mag"], dtype=float)
        uk_err = np.asarray(data["uk_err"], dtype=float)
        ok = np.isfinite(uk_mag) & np.isfinite(uk_err) & (uk_err > 0)
        if ok.any():
            fnu = 10 ** (-0.4 * np.where(ok, uk_mag, 99.0)) * ukidss_zp_jy * 1e-26
            fnu_err = fnu * np.where(ok, uk_err, 0.0) * np.log(10) / 2.5
            lum_ukidss, lum_ukidss_unc = _flux_to_lum_ukidss(
                np.where(ok, fnu, 1.0),
                np.where(ok, fnu_err, 1.0),
                z,
                cosmo=cosmo,
            )
            for i in np.where(ok)[0]:
                wavelength.append(wave_ukidss[i] / (1 + z))
                rsr.append(rsr_ukidss[i].redshift(z))
                lum.append(lum_ukidss[i])
                lum_unc.append(lum_ukidss_unc[i])

    wise1234 = np.array(
        [data["w1"], data["w2"], data.get("w3", -1), data.get("w4", -1)],
        dtype=float,
    )
    wise1234_err = np.array(
        [
            data["w1_err"],
            data["w2_err"],
            data.get("w3_err", 0),
            data.get("w4_err", 0),
        ],
        dtype=float,
    )
    lum_wise, lum_wise_unc = wise.mag_to_lum(wise1234, wise1234_err, z)
    for i in range(4):
        if np.isfinite(wise1234[i]) and wise1234[i] > 0:
            wavelength.append(wise.wavelength[i] / (1 + z))
            rsr.append(wise.rsr[i].redshift(z))
            lum.append(lum_wise[i])
            lum_unc.append(lum_wise_unc[i])

    return rsr, wavelength, lum, lum_unc
