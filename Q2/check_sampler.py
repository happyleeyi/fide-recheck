"""Check of the reverse process, without training:  python check_sampler.py

The AR(1) data are Gaussian, so the best possible denoiser is a known linear map,
E[eps | x_n] = S_n (A_n C A_n + S_n S_n)^-1 x_n, where C is the covariance of the data and
A_n, S_n are the signal and noise gains of the method at step n. With this denoiser the
reverse process is linear, and the covariance of its output follows exactly from

    Cov_{n-1} = Phi_n Cov_n Phi_n^T + Psi_n Psi_n^T .

1. Every method should return the covariance of its training data. What is left is the
   error of the reverse process itself (1000 steps, or 100 with --setting w30n100).
2. The step loop that sample.py uses (same coefficients) is run in numpy for two methods
   and compared with the exact covariance.
3. The block maxima of the exact output are compared with the truth, together with the
   error that a perfect model would show with 100,000 windows (sampling noise).
"""
import argparse
import json
import os

import numpy as np

import q2_common as c

N_TRUTH = 1_000_000
N_GENERATED = 100_000
LOOP_METHODS = ("M0", "M6")
LOOP_WINDOWS = 20_000


def step_matrices(m, cov_data, n, coefs):
    """Phi and Psi of the reverse step n -> n - 1 with the best linear denoiser."""
    inv_alpha, eps_coef, post_std = coefs
    a_mat, s_mat = c.gain_matrix(m.a[n]), c.gain_matrix(m.s[n])
    denoiser = s_mat @ np.linalg.inv(a_mat @ cov_data @ a_mat + s_mat @ s_mat)     # eps_hat = denoiser x_n
    phi = c.gain_matrix(inv_alpha[n]) - c.gain_matrix(eps_coef[n]) @ denoiser
    return phi, c.gain_matrix(post_std[n]), denoiser


def exact_output_covariance(m, cov_data, variance="posterior"):
    coefs = c.reverse_coefficients(m, variance)
    s_last = c.gain_matrix(m.s[c.N])
    cov = s_last @ s_last
    for n in range(c.N, 0, -1):
        phi, psi, _ = step_matrices(m, cov_data, n, coefs)
        cov = phi @ cov @ phi.T + psi @ psi
    return cov


def loop_output(m, cov_data, rng):
    """The loop of sample.py in numpy, with the best linear denoiser in place of the model."""
    coefs = c.reverse_coefficients(m)
    inv_alpha, eps_coef, post_std = coefs
    x = c.gain(rng.standard_normal((LOOP_WINDOWS, c.T)), m.s[c.N])
    for n in range(c.N, 0, -1):
        _, _, denoiser = step_matrices(m, cov_data, n, coefs)
        e_hat = x @ denoiser.T
        z = rng.standard_normal(x.shape)
        x = c.gain(x, inv_alpha[n]) - c.gain(e_hat, eps_coef[n]) + c.gain(z, post_std[n])
    return x


def cov_bin_power(cov):
    r = np.fft.rfft(np.eye(c.T), axis=1, norm="ortho")          # (T, K): row j = rfft(e_j)
    return np.real(np.einsum("ik,ij,jk->k", r.conj(), cov, r))


def gaussian_block_maxima(cov, n, rng, chunk=100_000):
    low = np.linalg.cholesky(cov + 1e-12 * np.eye(c.T))
    return np.concatenate([c.block_maxima(rng.standard_normal((min(chunk, n - i), c.T)) @ low.T)
                           for i in range(0, n, chunk)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_setting_argument(p)
    c.use_setting(p.parse_args().setting)
    x0, rho, info = c.load_training()
    cov = c.ar1_covariance(info["std"])
    rng = np.random.default_rng(7)
    truth = c.block_maxima(c.ar1_truth(N_TRUTH, info["mean"], info["std"]))
    rl_true = c.return_levels(truth)
    print(f"truth: {N_TRUTH} windows, block maximum mean {truth.mean():.4f}, return levels "
          + ", ".join(f"R={r}: {v:.3f}" for r, v in rl_true.items()))

    # error of a perfect model with N_GENERATED windows (sampling noise only)
    floor = {"w1": [], **{r: [] for r in rl_true}}
    for _ in range(20):
        bm = gaussian_block_maxima(cov, N_GENERATED, rng)
        floor["w1"].append(c.wasserstein1(bm, truth))
        for r, v in c.return_levels(bm).items():
            floor[r].append(v - rl_true[r])
    floor = {str(k): {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in floor.items()}
    print(f"sampling noise with {N_GENERATED} windows: W1 {floor['w1']['mean']:.4f} +- {floor['w1']['std']:.4f}; "
          "std of the return-level error " + ", ".join(f"R={r}: {floor[str(r)]['std']:.4f}" for r in rl_true))

    exact = {}
    for variance in ("posterior", "forward"):
        rows = exact[variance] = {}
        print(f"\nexact output of the reverse process with the best denoiser, variance = {variance}")
        print("output      error of the power of a band     block maxima against the truth")
        print("            low      middle   high           W1      error of the return level R=10   R=100   R=1000")
        for name in c.TRAIN_METHODS:
            m = c.make_method(name, rho)
            pre = c.gain_matrix(m.pre_gain)
            cov_data = pre @ cov @ pre                             # covariance of the training data of the method
            cov_out = exact_output_covariance(m, cov_data, variance)
            ratio = cov_bin_power(cov_out) / cov_bin_power(cov_data) - 1.0
            band = {b: float(ratio[sl].mean()) for b, sl in c.BANDS.items()}
            outputs = [name] + (["M2" + name[2:]] if name.startswith("M1_g") else [])
            for out_name in outputs:
                post = c.gain_matrix(c.post_gain(out_name))
                bm = gaussian_block_maxima(post @ cov_out @ post, N_TRUTH, rng)
                rl = c.return_levels(bm)
                rows[out_name] = {"trained_as": name, "band_power_error": band,
                                  "max_abs_bin_power_error": float(np.max(np.abs(ratio))),
                                  "w1": c.wasserstein1(bm, truth),
                                  "return_level_error": {str(r): rl[r] - rl_true[r] for r in rl_true}}
                e = rows[out_name]["return_level_error"]
                print(f"{out_name:10s} {100 * band['low']:+6.2f}%  {100 * band['middle']:+6.2f}%  {100 * band['high']:+6.2f}%"
                      f"        {rows[out_name]['w1']:.4f}                             "
                      f"{e['10']:+.4f} {e['100']:+.4f} {e['1000']:+.4f}")

    print(f"\nstep loop of sample.py in numpy ({LOOP_WINDOWS} windows) against the exact covariance")
    loop = {}
    for name in LOOP_METHODS:
        m = c.make_method(name, rho)
        x = loop_output(m, cov, rng)
        expected = cov_bin_power(exact_output_covariance(m, cov))
        loop[name] = float(np.max(np.abs(c.bin_power(x) / expected - 1.0)))
        print(f"{name}: largest error of the bin power {100 * loop[name]:.2f}%")
        assert loop[name] < 0.06, (name, loop[name])

    os.makedirs(os.path.join(c.HERE, "results"), exist_ok=True)
    with open(c.result_file("check_sampler"), "w", encoding="utf-8") as fh:
        json.dump({"truth_windows": N_TRUTH, "generated_windows": N_GENERATED, "return_levels_truth": rl_true,
                   "sampling_noise": floor, "exact_output": exact, "loop_windows": LOOP_WINDOWS,
                   "loop_max_relative_error_of_bin_power": loop}, fh, indent=2)
    print("saved results/" + os.path.basename(c.result_file("check_sampler")))


if __name__ == "__main__":
    main()
