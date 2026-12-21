"""Experiment 1-4: the residual at the peak of a sharp spike and of a smooth bump with the
same height.

Two windows of length 50 with the same peak value at the same position:
  spike  zero everywhere except one point (energy spread over all frequencies)
  bump   a Gaussian bump 5 samples wide (energy only at low frequencies)
Both are noised with their own noise trajectories (seeds 4 and 5); no inflation.

  python exp1_4_spike_vs_bump.py
"""
import numpy as np

import q1_common as c

HEIGHT, POS, BUMP_WIDTH = 3.0, 15, 5.0
NOISE_SEEDS = {"spike": 4, "bump": 5}


def signals(window):
    t = np.arange(window)
    spike = np.zeros(window)
    spike[POS] = HEIGHT
    bump = HEIGHT * np.exp(-0.5 * ((t - POS) / BUMP_WIDTH) ** 2)
    return {"spike": spike, "bump": bump}


def high_band_share(x):
    p = np.abs(np.fft.rfft(x)) ** 2
    return float(p[-c.n_inflated_bins(len(x)):].sum() / p.sum())


def main():
    args = c.parse_args(__doc__, default_runs=10000)
    betas, abar = args.betas, args.abar
    sig = signals(args.window)
    idx = np.full(args.runs, POS)

    res = {}
    for name_, x in sig.items():
        x0 = np.tile(x, (args.runs, 1))
        out = c.track_residuals(x0, betas, np.random.default_rng(NOISE_SEEDS[name_]), idx)
        res[name_] = c.mean_se(out["bm"])
    formula = np.array([c.expected_abs_residual(np.array([HEIGHT]), a) for a in abar])

    # paired check: when both signals get the same noise, the residual at the peak is the
    # same number at every step, because it depends only on the peak value and the noise there
    paired = [c.track_residuals(np.tile(x, (1000, 1)), betas, np.random.default_rng(99),
                                idx[:1000])["bm"] for x in sig.values()]
    paired_max = float(np.abs(paired[0] - paired[1]).max())

    diff = res["spike"][0] - res["bump"][0]
    z = diff / np.sqrt(res["spike"][1] ** 2 + res["bump"][1] ** 2)
    table = []
    print(f"runs per signal = {args.runs}; share of power in the "
          f"{c.n_inflated_bins(args.window)} highest rFFT bins: "
          f"spike {high_band_share(sig['spike']):.3f}, bump {high_band_share(sig['bump']):.2e}")
    print(" step  spike    bump     formula   spike-bump   (in standard errors)")
    for n in c.report_steps(args.steps):
        i = n - 1
        table.append({"step": n, "spike": float(res["spike"][0][i]), "bump": float(res["bump"][0][i]),
                      "formula": float(formula[i]), "difference": float(diff[i]), "z": float(z[i])})
        print(f"{n:5d}  {res['spike'][0][i]:.4f}  {res['bump'][0][i]:.4f}  {formula[i]:.4f}   "
              f"{diff[i]:+.4f}      {z[i]:+.2f}")
    print(f"largest |difference| over all steps: {np.abs(diff).max():.4f} "
          f"({np.abs(z).max():.2f} standard errors); mean |z| = {np.abs(z).mean():.2f}")
    print(f"same noise for both signals (1000 runs): largest |spike - bump| at the peak = {paired_max:.1e}")

    name = f"exp1_4_{c.TAG}"
    np.savez(f"{c.RESULTS}/{name}.npz", alpha_bar=abar, formula=formula,
             spike_mean=res["spike"][0], spike_se=res["spike"][1],
             bump_mean=res["bump"][0], bump_se=res["bump"][1], **sig)
    c.save_json(name, {"steps": args.steps, "runs_per_signal": args.runs, "height": HEIGHT,
                       "bump_width": BUMP_WIDTH, "noise_seeds": NOISE_SEEDS,
                       "high_band_power_share": {k: high_band_share(v) for k, v in sig.items()},
                       "max_abs_difference": float(np.abs(diff).max()),
                       "max_abs_z": float(np.abs(z).max()), "mean_abs_z": float(np.abs(z).mean()),
                       "max_abs_difference_with_same_noise": paired_max,
                       "table": table, **c.setting_json(args)})

    plt = c.get_plt()
    if plt is None:
        return
    n = np.arange(1, args.steps + 1)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.4))
    a1.plot(sig["spike"], color="C3", marker="o", ms=3, label="sharp spike")
    a1.plot(sig["bump"], color="C0", marker="o", ms=3, label="smooth bump")
    a1.set_xlabel("time t")
    a1.set_ylabel(r"$x_0^t$")
    a1.legend(fontsize=8)
    a2.plot(n, res["spike"][0], color="C3", label="peak of the spike")
    a2.plot(n, res["bump"][0], color="C0", ls="--", label="peak of the bump")
    a2.plot(n, formula, color="k", lw=0.8, ls=":", label="formula")
    a2.set_xlabel("step n")
    a2.set_ylabel(r"mean of $|x_n^t - x_0^t|$ at the peak")
    a2.legend(fontsize=8)
    a3.plot(n, z, color="0.3", lw=0.8)
    a3.axhline(0, color="k", lw=0.8)
    for v in (-2, 2):
        a3.axhline(v, color="k", lw=0.6, ls=":")
    a3.set_xlabel("step n")
    a3.set_ylabel("(spike - bump) / standard error")
    a3.set_ylim(-4, 4)
    fig.suptitle(f"1-4  Same height, different sharpness: {args.runs} runs each, "
                 f"{c.steps_text()}", y=1.0)
    fig.tight_layout()
    c.save_fig(fig, name)


if __name__ == "__main__":
    main()
