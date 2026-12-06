import numpy as np
import pytest
from scipy.integrate import trapezoid

from qsokit.lowlum.kernels import _student_t_lognorm, mixture_logpdf

# log Gamma((nu+1)/2) - log Gamma(nu/2) - log(nu*pi)/2,
# computed with mpmath at 50 digits.
REFERENCE = {
    0.5: -1.3105329259115095183,
    1.0: -1.1447298858494001741,
    10.0: -0.94389735215095225485,
    1e3: -0.91918853316300612511,
    1e8: -0.91893853570467274178,
    1e15: -0.91893853320467299178,
    1e30: -0.91893853320467274178,
}


@pytest.mark.parametrize("nu", sorted(REFERENCE))
def test_lognorm_matches_high_precision(nu):
    got = float(_student_t_lognorm(nu))
    assert abs(got - REFERENCE[nu]) <= 1e-12 * abs(REFERENCE[nu])


def test_large_nu_reaches_gaussian_limit():
    s = np.linspace(-6, 6, 25)
    gauss = -0.5 * s**2 - 0.5 * np.log(2 * np.pi)
    got = mixture_logpdf(s, [(1.0, 0.0, 1.0, 1e15)])
    np.testing.assert_allclose(got, gauss, rtol=0, atol=1e-10)


def test_mixture_normalizes():
    params = [(0.6, -0.3, 0.8, 3.0), (0.4, 0.5, 1.3, 1e12)]
    x = np.linspace(-400, 400, 800_001)
    total = trapezoid(np.exp(mixture_logpdf(x, params)), x)
    assert abs(total - 1) < 2e-3
