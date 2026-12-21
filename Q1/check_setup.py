"""Sanity checks for the shared Q1 code. Run before the experiments:  python check_setup.py"""
import math

import numpy as np

import q1_common as c


def main():
    w = c.load_windows()
    print(f"synthetic windows: {w.shape}, mean {w.mean():+.4f}, std {w.std():.4f}")
    x = w.reshape(-1)
    lag1 = float(np.mean(x[1:] * x[:-1]))
    print(f"lag-1 autocorrelation {lag1:.4f} (AR(1) coefficient {c.PHI})")
    assert w.shape == (c.N_SERIES_WINDOWS, c.T)
    assert abs(w.mean()) < 1e-9 and abs(w.std() - 1) < 1e-9
    assert abs(lag1 - c.PHI) < 0.01

    # 1. inflation with gamma = 1 returns the input; gamma scales exactly the top bins
    assert np.allclose(c.inflate(w[:100], 1.0), w[:100], atol=1e-12)
    k = c.n_inflated_bins()
    f0, f3 = np.fft.rfft(w[:100], axis=-1), np.fft.rfft(c.inflate(w[:100], 3.0), axis=-1)
    assert k == 5 and f0.shape[-1] == 26
    assert np.allclose(f3[:, :-k], f0[:, :-k]) and np.allclose(f3[:, -k:], 3.0 * f0[:, -k:])
    print(f"inflation: {k} of {f0.shape[-1]} rFFT bins are scaled, gamma = 1 is the identity")

    # 2. the FIDE noise covariance on integer times is the identity up to 1e-5
    t = np.arange(1, c.T + 1, dtype=float)
    cov = np.exp(-np.square((t[:, None] - t[None, :]) / 0.05)) + 1e-5 * np.eye(c.T)
    dev = float(np.abs(cov - np.eye(c.T)).max())
    assert dev <= 1.0001e-5
    print(f"FIDE noise covariance: max |K - I| = {dev:.1e}  -> white noise")

    # 3. schedule: the first STEPS steps of the standard 1000-step DDPM schedule
    betas, abar, abar_full = c.get_schedule()
    early = int(np.sum(abar >= 0.9))
    level_ellipse, level_last = 1 - abar[c.ELLIPSE_END - 1], 1 - abar[-1]
    assert len(betas) == len(abar) == c.STEPS and len(abar_full) == c.TOTAL_STEPS
    assert np.array_equal(abar, abar_full[:c.STEPS])
    assert early == 98
    assert abs(level_ellipse - 0.143) < 5e-4 and abs(level_last - 0.341) < 5e-4
    print(f"schedule: {c.TOTAL_STEPS} steps, beta {c.BETA_START:.0e} -> {c.BETA_END}; "
          f"the first {c.STEPS} steps are run")
    print(f"  alpha_bar >= 0.9 up to step {early}; noise level 1 - alpha_bar = "
          f"{level_ellipse:.3f} at n = {c.ELLIPSE_END}, {level_last:.3f} at n = {c.STEPS}, "
          f"{1 - abar_full[-1]:.5f} at n = {c.TOTAL_STEPS}")

    # 4. the Markov chain keeps unit variance and matches the closed-form marginal
    rng = np.random.default_rng(123)
    x0 = w[:5000]
    xn = x0.copy()
    for n in range(c.STEPS):
        xn = math.sqrt(1 - betas[n]) * xn + math.sqrt(betas[n]) * rng.standard_normal(xn.shape)
        if n + 1 in (50, 100, 200):
            res_var = float(np.mean((xn - x0) ** 2))
            theory = float((math.sqrt(abar[n]) - 1) ** 2 * np.mean(x0 ** 2) + (1 - abar[n]))
            print(f"  step {n + 1:3d}: Var(x_n) = {xn.var():.4f}, E[(x_n - x_0)^2] = {res_var:.4f} "
                  f"(closed form {theory:.4f})")
            assert abs(xn.var() - 1) < 0.02 and abs(res_var - theory) < 0.02

    # 5. erf approximation and the folded-normal mean
    grid = np.linspace(-4, 4, 801)
    err = float(np.max(np.abs(c.erf(grid) - np.array([math.erf(v) for v in grid]))))
    assert err < 2e-7
    z = np.random.default_rng(5).standard_normal(2_000_000)
    for mu, sig in ((0.0, 1.0), (-0.7, 0.4), (1.5, 0.9)):
        mc = float(np.mean(np.abs(mu + sig * z)))
        assert abs(mc - c.folded_mean(mu, sig)) < 3e-3
    print(f"erf approximation: max error {err:.1e}; folded-normal mean matches Monte Carlo")
    print("all checks passed")


if __name__ == "__main__":
    main()
