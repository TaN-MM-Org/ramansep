"""Tests for v0.18: the joint fit of two overlapping Voigt peaks
(`fit_two_modes(..., profile="voigt", joint=True)`)."""
import numpy as np
import pytest

import ramansep
from ramansep.fitting import (_two_voigts_model_and_jacobian, fit_two_modes,
                              voigt)

X = np.arange(360.0, 430.0, 0.25)
W1, W2 = (370.0, 394.0), (396.0, 420.0)


def _spec(peaks, b=50.0, m=0.0):
    return sum(voigt(X, *p) for p in peaks) + b + m * (X - 395.0)


PEAKS = [(385.0, 1.5, 1.2, 1000.0), (404.0, 1.3, 1.5, 1500.0)]


def test_jacobian_matches_finite_differences():
    p = np.array([385., 1.5, 1.2, 1000., 404., 1.3, 1.5, 1500., 50., 0.7])
    for lin in (False, True):
        q = p if lin else p[:9]
        _, J = _two_voigts_model_and_jacobian(X, q, 395.0, lin)
        fd = np.empty_like(J)
        for k in range(q.size):
            h = 1e-6 * max(1.0, abs(q[k]))
            a, b = q.copy(), q.copy()
            a[k] += h
            b[k] -= h
            fd[:, k] = (_two_voigts_model_and_jacobian(X, a, 395.0, lin)[0]
                        - _two_voigts_model_and_jacobian(X, b, 395.0,
                                                         lin)[0]) / (2 * h)
        assert np.max(np.abs(fd - J)) < 1e-6 * np.max(np.abs(J))


def test_noiseless_pair_is_recovered_and_the_tail_bias_is_gone():
    for m, base in ((0.0, "constant"), (0.8, "linear")):
        r = fit_two_modes(X, _spec(PEAKS, m=m), W1, W2, 385.0, 404.0,
                          baseline=base, joint=True, profile="voigt")
        f1, f2 = r[4], r[5]
        assert abs(r[0]) < 1e-8 and abs(r[1]) < 1e-8
        assert abs(f1.sigma - 1.5) < 1e-7 and abs(f1.gamma - 1.2) < 1e-7
        assert abs(f2.amplitude - 1500.0) < 1e-5
        assert abs(f1.slope - m) < 1e-8 and f1.converged
        assert isinstance(f1, ramansep.fitting.VoigtFit)
    # fitted alone in their windows, each Voigt peak is pulled by the
    # other's tail; a joint Lorentzian fit has the wrong shape
    sep = fit_two_modes(X, _spec(PEAKS), W1, W2, 385.0, 404.0,
                        profile="voigt")
    lor = fit_two_modes(X, _spec(PEAKS), W1, W2, 385.0, 404.0, joint=True)
    assert abs(sep[0]) > 0.01 and abs(lor[0]) > 0.01


def test_error_bars_and_correlation_match_repeats():
    """Seeded noisy spectra of a close pair (8 cm^-1 apart): the reported
    center errors and their correlation against the scatter of 300
    repeats."""
    peaks = [(392.0, 1.5, 1.2, 1000.0), (400.0, 1.3, 1.5, 1500.0)]
    w1, w2 = (380.0, 395.5), (396.5, 412.0)
    rng = np.random.default_rng(3)
    c, s, rho = [], [], []
    for _ in range(300):
        y = _spec(peaks) + rng.normal(0.0, 20.0, X.size)
        r = fit_two_modes(X, y, w1, w2, 392.0, 400.0, joint=True,
                          profile="voigt")
        c.append(r[:2])
        s.append(r[2:4])
        rho.append(r[4].center_correlation)
    c, s = np.array(c), np.array(s)
    ratio = c.std(axis=0) / s.mean(axis=0)
    assert np.all((ratio > 0.85) & (ratio < 1.2)), ratio
    assert np.all(np.abs(c.mean(axis=0)) < 4 * c.std(axis=0) / np.sqrt(300))
    mc = np.corrcoef(c.T)[0, 1]
    assert abs(mc - np.mean(rho)) < 0.12 and abs(np.mean(rho)) > 0.1


def test_shot_noise_needs_varying():
    ratio = {}
    for noise in ("constant", "varying"):
        rng = np.random.default_rng(4)
        c, s = [], []
        for _ in range(200):
            y = rng.poisson(_spec(PEAKS) * 20.0) / 20.0
            r = fit_two_modes(X, y, W1, W2, 385.0, 404.0, joint=True,
                              profile="voigt", noise=noise)
            c.append(r[0])
            s.append(r[2])
        ratio[noise] = np.std(c) / np.mean(s)
    assert ratio["constant"] > 1.2 and 0.85 < ratio["varying"] < 1.2


def test_refusals_and_version():
    y = _spec(PEAKS)
    with pytest.raises(ValueError, match="profile"):
        fit_two_modes(X, y, W1, W2, 385.0, 404.0, profile="gauss")
    with pytest.raises(ValueError, match="joint=True"):
        fit_two_modes(X, y, W1, W2, 385.0, 404.0, profile="voigt",
                      baseline="linear")
    assert ramansep.__version__ == "0.18.0"
