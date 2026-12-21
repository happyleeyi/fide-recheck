"""Experiment 1-2: the residual at the block maximum compared with the mean residual of the
other points, the median residual of the other points, and the residual at the window minimum.

No inflation. Every run is a different window with its own noise trajectory (noise seed 2).

  python exp1_2_mean_vs_median.py
"""
import numpy as np

import q1_common as c

NOISE_SEED = 2


def simulate(args):
    betas, abar = args.betas, args.abar
    x0 = c.load_windows(args.runs)
    idx_bm, idx_min = np.argmax(x0, axis=1), np.argmin(x0, axis=1)
    out = c.track_residuals(x0, betas, np.random.default_rng(NOISE_SEED), idx_bm, idx_min)
    return x0, idx_bm, idx_min, abar, out


def main():
    args = c.parse_args(__doc__, default_runs=10000)
    x0, idx_bm, idx_min, abar, out = simulate(args)
    rows = np.arange(len(x0))
    stats = {k: c.mean_se(v) for k, v in out.items()}
    m = {k: v[0] for k, v in stats.items()}

    table = []
    print(f"runs = {len(x0)};  mean x0 at block max = {x0[rows, idx_bm].mean():+.3f}, "
          f"at window min = {x0[rows, idx_min].mean():+.3f}")
    print(" step  1-abar   BM      mean(others)  median(others)  min     BM/mean  BM/median  BM/min")
    for n in c.report_steps(args.steps):
        i = n - 1
        row = {"step": n, "noise_level": float(1 - abar[i]),
               "bm": float(m["bm"][i]), "others_mean": float(m["others_mean"][i]),
               "others_median": float(m["others_median"][i]), "min": float(m["min"][i]),
               "bm_over_mean": float(m["bm"][i] / m["others_mean"][i]),
               "bm_over_median": float(m["bm"][i] / m["others_median"][i]),
               "bm_over_min": float(m["bm"][i] / m["min"][i]),
               "se_bm": float(stats["bm"][1][i])}
        table.append(row)
        print(f"{n:5d}  {row['noise_level']:.3f}  {row['bm']:.4f}  {row['others_mean']:.4f}"
              f"        {row['others_median']:.4f}          {row['min']:.4f}  "
              f"{row['bm_over_mean']:.3f}    {row['bm_over_median']:.3f}      {row['bm_over_min']:.3f}")

    # reference: if the residual were pure noise (same distribution at every point), the mean
    # of one |N(0, s^2)| value over the median of |N(0, s^2)| is sqrt(2/pi) / 0.6745
    half_normal_ratio = float(np.sqrt(2 / np.pi) / 0.674489750196)
    print(f"pure-noise reference for BM/median: mean|Z| / median|Z| = {half_normal_ratio:.3f}")

    name = f"exp1_2_{c.TAG}"
    np.savez(f"{c.RESULTS}/{name}.npz", alpha_bar=abar,
             **{f"mean_{k}": v[0] for k, v in stats.items()},
             **{f"se_{k}": v[1] for k, v in stats.items()})
    c.save_json(name, {"steps": args.steps, "data": c.DATA, "runs": int(len(x0)),
                       "noise_seed": NOISE_SEED,
                       "mean_x0_at_block_max": float(x0[rows, idx_bm].mean()),
                       "mean_x0_at_window_min": float(x0[rows, idx_min].mean()),
                       "pure_noise_mean_over_median": half_normal_ratio,
                       "table": table, **c.setting_json(args)})

    plt = c.get_plt()
    if plt is None:
        return
    n = np.arange(1, args.steps + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax in (a1, a2):
        c.shade(ax, args)
        ax.set_xlabel("step n")
    a1.plot(n, m["bm"], color="C3", label="block maximum")
    a1.plot(n, m["min"], color="C2", ls="--", label="window minimum")
    a1.plot(n, m["others_mean"], color="C1", label="mean of the other points")
    a1.plot(n, m["others_median"], color="C0", label="median of the other points")
    a1.set_ylabel(r"mean over runs of $|x_n^t - x_0^t|$")
    a1.legend(fontsize=8)
    a2.plot(n, m["bm"] / m["others_median"], color="C0", label="block max / median of others")
    a2.plot(n, m["bm"] / m["others_mean"], color="C1", label="block max / mean of others")
    a2.plot(n, m["bm"] / m["min"], color="C2", ls="--", label="block max / window minimum")
    a2.axhline(1.0, color="k", lw=0.8)
    a2.set_ylabel("ratio of mean residuals")
    a2.legend(fontsize=8)
    fig.suptitle(f"1-2  Block maximum vs. the other points, {len(x0)} runs, {c.title_tail(args)}",
                 y=1.0)
    fig.tight_layout()
    c.save_fig(fig, name)


if __name__ == "__main__":
    main()
