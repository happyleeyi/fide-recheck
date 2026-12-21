"""Experiment 1-3: averages over many runs, and how often the residual at the block maximum is
larger than the median residual of the other points, with and without inflation.

Every run is a different window with its own noise trajectory. All gammas use the same
windows and the same noise (noise seed 3), so they differ only by the inflation.
The block maximum is the argmax of the original (not inflated) window.

"How often" is reported in three ways:
  per step       fraction of runs with BM residual > median of others at that step
  early, mean    the same fraction averaged over the early steps
  early, all     fraction of runs where the BM residual stays above the median at
                 every early step

"Early" means the steps with alpha_bar >= 0.9 (n <= 98). The same two numbers are also
reported for the range of the ellipse in the printed Figure 3 (n <= 120).

  python exp1_3_many_runs.py
"""
import numpy as np

import q1_common as c

NOISE_SEED = 3
GAMMAS = (1.0,) + c.GAMMAS


def main():
    args = c.parse_args(__doc__, default_runs=1000)
    betas, abar, early = args.betas, args.abar, args.early
    x0 = c.load_windows(args.runs)
    idx = np.argmax(x0, axis=1)
    rows = np.arange(len(x0))

    curves, table = {}, []
    for g in GAMMAS:
        xg = c.inflate(x0, g) if g != 1.0 else x0
        out = c.track_residuals(xg, betas, np.random.default_rng(NOISE_SEED), idx)
        above = out["bm"] > out["others_median"]                      # (N, R)
        m_bm, m_med = out["bm"].mean(axis=1), out["others_median"].mean(axis=1)
        curves[g] = {"bm": m_bm, "median": m_med, "frac": above.mean(axis=1)}
        row = {"gamma": g,
               "mean_x0_at_block_max": float(xg[rows, idx].mean()),
               "argmax_moved_fraction": float(np.mean(np.argmax(xg, axis=1) != idx)),
               "early_mean_fraction_above": float(above[:early].mean()),
               "early_all_steps_above": float(above[:early].all(axis=0).mean()),
               "ratio_bm_over_median": {str(n): float(m_bm[n - 1] / m_med[n - 1])
                                        for n in c.report_steps(args.steps)}}
        # range of the ellipse in the printed Figure 3
        row["ellipse_mean_fraction_above"] = float(above[:args.ellipse].mean())
        row["ellipse_all_steps_above"] = float(above[:args.ellipse].all(axis=0).mean())
        table.append(row)

    print(f"runs = {len(x0)}, steps with alpha_bar >= 0.9 = first {early} "
          f"(noise level {1 - abar[early - 1]:.3f} at the last of them)")
    print("gamma  x0@BM   argmax moved  early: mean frac above  early: above at all steps  "
          + "  ".join(f"ratio@{n}" for n in c.report_steps(args.steps)))
    for row in table:
        print(f"{row['gamma']:5.1f}  {row['mean_x0_at_block_max']:.3f}   {row['argmax_moved_fraction']:.3f}"
              f"         {row['early_mean_fraction_above']:.3f}                   "
              f"{row['early_all_steps_above']:.3f}                      "
              + "  ".join(f"{v:8.3f}" for v in row["ratio_bm_over_median"].values()))

    print(f"\nrange of the ellipse in the printed Figure 3: n <= {args.ellipse} "
          f"(noise level {1 - abar[args.ellipse - 1]:.3f} at n = {args.ellipse})")
    print("gamma  mean frac above  above at all steps")
    for row in table:
        print(f"{row['gamma']:5.1f}  {row['ellipse_mean_fraction_above']:.3f}"
              f"            {row['ellipse_all_steps_above']:.3f}")

    name = f"exp1_3_{c.TAG}"
    np.savez(f"{c.RESULTS}/{name}.npz", gammas=GAMMAS,
             **{f"{k}_gamma{g}": v for g, d in curves.items() for k, v in d.items()})
    c.save_json(name, {"steps": args.steps, "data": c.DATA, "runs": int(len(x0)),
                       "noise_seed": NOISE_SEED, "early_steps": early, "table": table,
                       **c.setting_json(args)})

    plt = c.get_plt()
    if plt is None:
        return
    n = np.arange(1, args.steps + 1)
    colors = {1.0: "k", 1.1: "C0", 2.0: "C1", 3.0: "C3"}
    lab = {g: ("no inflation" if g == 1.0 else rf"$\gamma$ = {g:g}") for g in GAMMAS}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax in (a1, a2, a3):
        c.shade(ax, args)
        ax.set_xlabel("step n")
    for g in GAMMAS:
        a1.plot(n, curves[g]["bm"], color=colors[g], label=f"block max, {lab[g]}")
        a1.plot(n, curves[g]["median"], color=colors[g], ls=":")
        a2.plot(n, curves[g]["bm"] / curves[g]["median"], color=colors[g], label=lab[g])
        a3.plot(n, curves[g]["frac"], color=colors[g], label=lab[g])
    a1.set_ylabel(r"mean over runs of $|x_n^t - x_0^t|$")
    a1.set_title("solid: block maximum, dotted: median of others", fontsize=8)
    a1.legend(fontsize=7)
    a2.axhline(1.0, color="k", lw=0.8)
    a2.set_ylabel("block max / median of others")
    a2.legend(fontsize=8)
    a3.axhline(0.5, color="k", lw=0.8)
    a3.set_ylabel("fraction of runs with block max > median")
    a3.set_ylim(0.3, 1.0)
    a3.legend(fontsize=8)
    fig.suptitle(f"1-3  Averages over {len(x0)} runs, {c.title_tail(args)}", y=1.0)
    fig.tight_layout()
    c.save_fig(fig, name)


if __name__ == "__main__":
    main()
