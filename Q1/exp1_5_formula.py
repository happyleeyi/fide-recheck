"""Experiment 1-5: the expected size of the residual from its formula,
E|(sqrt(alpha_bar_n) - 1) x0 + sqrt(1 - alpha_bar_n) eps|, drawn on top of the simulated curves.

The simulation is the one of experiment 1-2 (same windows, same noise seed). The formula
uses only the value x0 at each point and the schedule; it has no frequency in it.
For the block maximum, the formula is averaged over the block-maximum values of the windows;
likewise for the window minimum and for the other points.

  python exp1_5_formula.py
"""
import numpy as np

import q1_common as c
from exp1_2_mean_vs_median import simulate


def main():
    args = c.parse_args(__doc__, default_runs=10000)
    x0, idx_bm, idx_min, abar, out = simulate(args)
    rows = np.arange(len(x0))
    others = np.ones(x0.shape, dtype=bool)
    others[rows, idx_bm] = False
    values = {"bm": x0[rows, idx_bm], "min": x0[rows, idx_min], "others_mean": x0[others]}

    sim = {k: c.mean_se(out[k]) for k in values}
    formula = {k: np.array([c.expected_abs_residual(v, a) for a in abar]) for k, v in values.items()}

    label = {"bm": "block maximum", "min": "window minimum", "others_mean": "mean of the other points"}
    summary = {}
    print(f"runs = {len(x0)}")
    for k in values:
        d = sim[k][0] - formula[k]
        z = d / sim[k][1]
        summary[k] = {"max_abs_difference": float(np.abs(d).max()),
                      "max_relative_difference": float(np.abs(d / formula[k]).max()),
                      "max_abs_z": float(np.abs(z).max()), "mean_abs_z": float(np.abs(z).mean())}
        print(f"{label[k]:26s} max |sim - formula| = {summary[k]['max_abs_difference']:.4f} "
              f"({100 * summary[k]['max_relative_difference']:.2f}% of the formula, "
              f"{summary[k]['max_abs_z']:.2f} standard errors)")
    table = []
    print(" step  BM sim   BM formula   others sim  others formula  min sim  min formula")
    for n in c.report_steps(args.steps):
        i = n - 1
        table.append({"step": n, **{f"{k}_sim": float(sim[k][0][i]) for k in values},
                      **{f"{k}_formula": float(formula[k][i]) for k in values}})
        print(f"{n:5d}  {sim['bm'][0][i]:.4f}   {formula['bm'][i]:.4f}       "
              f"{sim['others_mean'][0][i]:.4f}      {formula['others_mean'][i]:.4f}          "
              f"{sim['min'][0][i]:.4f}   {formula['min'][i]:.4f}")

    name = f"exp1_5_{c.TAG}"
    np.savez(f"{c.RESULTS}/{name}.npz", alpha_bar=abar,
             **{f"sim_{k}": sim[k][0] for k in values}, **{f"se_{k}": sim[k][1] for k in values},
             **{f"formula_{k}": formula[k] for k in values})
    c.save_json(name, {"steps": args.steps, "data": c.DATA, "runs": int(len(x0)),
                       "summary": summary, "table": table, **c.setting_json(args)})

    plt = c.get_plt()
    if plt is None:
        return
    n = np.arange(1, args.steps + 1)
    mark = slice(None, None, max(1, args.steps // 25))
    colors = {"bm": "C3", "min": "C2", "others_mean": "C1"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for k in values:
        a1.plot(n[mark], sim[k][0][mark], color=colors[k], ls="", marker="o", ms=3.5,
                label=f"simulation, {label[k]}")
        a1.plot(n, formula[k], color=colors[k], lw=1.0, label=f"formula, {label[k]}")
        a2.plot(n, (sim[k][0] - formula[k]) / sim[k][1], color=colors[k], lw=0.8, label=label[k])
    a1.set_xlabel("step n")
    a1.set_ylabel(r"mean over runs of $|x_n^t - x_0^t|$")
    a1.legend(fontsize=7)
    a2.axhline(0, color="k", lw=0.8)
    for v in (-2, 2):
        a2.axhline(v, color="k", lw=0.6, ls=":")
    a2.set_xlabel("step n")
    a2.set_ylabel("(simulation - formula) / standard error")
    a2.set_ylim(-4, 4)
    a2.legend(fontsize=8)
    fig.suptitle(f"1-5  Formula vs. simulation, {len(x0)} runs, {c.steps_text()}", y=1.0)
    fig.tight_layout()
    c.save_fig(fig, name)


if __name__ == "__main__":
    main()
