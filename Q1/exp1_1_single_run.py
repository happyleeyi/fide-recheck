"""Experiment 1-1: Figure 3 of FIDE from single runs, with and without inflation.

One run = one window and one noise trajectory of the forward Markov chain. The paper gives
no data or seed for Figure 3, so six fixed seeds (0-5) are all shown: seed s uses window s
and noise seed 1000 + s. Within a seed, every gamma uses the same noise, so the panels of
one column differ only by the inflation. With window length 50 there are 26 rFFT bins, so
int(26 * 0.2) = 5 bins are inflated.

As in the printed figure, the window and its perturbed version at iteration 200 are drawn
above the residual curves. The levels of the printed curves are compared with the closed
form for the schedule that is used here.

  python exp1_1_single_run.py
"""
import math

import numpy as np

import q1_common as c

WINDOW = c.T                    # 50
SHOWN = c.STEPS                 # 200 iterations on the axis of the printed figure
ELLIPSE_END = c.ELLIPSE_END     # the green ellipse of the printed figure ends at about n = 120
SEEDS = (0, 1, 2, 3, 4, 5)
GAMMAS = (1.0,) + c.GAMMAS      # 1.0 = no inflation
MEDIAN_Z = 0.6744897501960817   # median of |Z| for Z ~ N(0, 1)

# Levels read by eye from panel (a) of the printed Figure 3 (approximate).
PRINTED = {"median_others_at_100": 0.5, "median_others_at_200": 1.0,
           "block_max_at_200": 1.2, "block_max_value": 3.0}

def closed_form_levels(abar):
    """Expected levels for standardized Gaussian data. A point with x0 ~ N(0, 1) has the
    residual N(0, 2 (1 - sqrt(alpha_bar))); the block maximum is set to the printed value 3."""

    def median_others(n):
        return MEDIAN_Z * math.sqrt(2.0 * (1.0 - math.sqrt(abar[n - 1])))

    a = abar[SHOWN - 1]
    bm = c.folded_mean((math.sqrt(a) - 1.0) * PRINTED["block_max_value"], math.sqrt(1.0 - a))
    return {"one_minus_alpha_bar_at_100": float(1.0 - abar[99]),
            "one_minus_alpha_bar_at_200": float(1.0 - a),
            "median_others_at_100": median_others(100),
            "median_others_at_200": median_others(200),
            "block_max_at_200": float(bm)}


def single_level_check():
    """Is there one noise level that gives both levels printed at n = 200? Closed form for
    standardized Gaussian data and a block maximum of 3, on a grid of alpha_bar."""
    abar = np.linspace(0.0, 1.0, 1001)[1:-1]
    med = MEDIAN_Z * np.sqrt(2.0 * (1.0 - np.sqrt(abar)))
    bm = np.array([float(c.folded_mean((math.sqrt(a) - 1.0) * PRINTED["block_max_value"],
                                       math.sqrt(1.0 - a))) for a in abar])
    i = int(np.argmin(np.abs(bm - PRINTED["block_max_at_200"])))
    return {"largest_possible_median_others": MEDIAN_Z * math.sqrt(2.0),
            "alpha_bar_where_block_max_residual_is_the_printed_one": float(abar[i]),
            "median_others_at_that_alpha_bar": float(med[i])}


def forward_last(x0, betas, rng):
    """The chain of c.track_residuals with the same order of random draws; returns the last x."""
    x = x0.copy()
    for b in betas:
        x = np.sqrt(1.0 - b) * x + np.sqrt(b) * rng.standard_normal(x.shape)
    return x


def main():
    args = c.parse_args(__doc__, default_runs=len(SEEDS))
    betas, label = args.betas, c.SCHEDULE_LABEL
    windows = c.load_windows(max(SEEDS) + 1)
    k = c.n_inflated_bins(WINDOW)
    n_bins = WINDOW // 2 + 1

    ns, ng = len(SEEDS), len(GAMMAS)
    bm = np.empty((ns, ng, SHOWN))
    med = np.empty_like(bm)
    original = np.empty((ns, ng, WINDOW))
    perturbed = np.empty_like(original)
    idx_bm = np.empty(ns, dtype=int)
    runs = []
    for i, seed in enumerate(SEEDS):
        x0 = windows[seed:seed + 1]
        idx = np.argmax(x0, axis=1)                  # block maximum of the original window
        idx_bm[i] = idx[0]
        for j, g in enumerate(GAMMAS):
            xg = c.inflate(x0, g) if g != 1.0 else x0
            out = c.track_residuals(xg, betas, np.random.default_rng(1000 + seed), idx)
            bm[i, j], med[i, j] = out["bm"][:, 0], out["others_median"][:, 0]
            xl = forward_last(xg, betas, np.random.default_rng(1000 + seed))
            assert abs(abs(xl[0, idx[0]] - xg[0, idx[0]]) - bm[i, j, -1]) < 1e-5
            original[i, j], perturbed[i, j] = xg[0], xl[0]
            above = bm[i, j] > med[i, j]
            runs.append({
                "seed": seed, "gamma": g,
                "x0_at_block_max": float(xg[0, idx[0]]),
                "argmax_moved_by_inflation": bool(np.argmax(xg[0]) != idx[0]),
                "ellipse_range_bm_above_median": float(np.mean(above[:ELLIPSE_END])),
                "all_shown_bm_above_median": float(np.mean(above)),
                "median_others_at_100": float(med[i, j, 99]),
                "median_others_at_200": float(med[i, j, SHOWN - 1]),
                "block_max_at_200": float(bm[i, j, SHOWN - 1]),
            })

    closed = closed_form_levels(args.abar)
    single = single_level_check()

    name = f"exp1_1_{c.TAG}"
    np.savez(f"{c.RESULTS}/{name}.npz", bm=bm, median_others=med, original=original,
             perturbed=perturbed, idx_block_max=idx_bm, seeds=SEEDS, gammas=GAMMAS)
    c.save_json(name, {
        "inflated_bins": k, "rfft_bins": n_bins, "data": c.DATA,
        "printed_levels_read_by_eye": PRINTED, "closed_form_levels": closed,
        "single_level_check": single, "runs": runs, **c.setting_json(args)})

    print(f"\nwindow length {WINDOW}, {k} of {n_bins} rFFT bins inflated; schedule: {label}")
    print("block maximum of each window (no inflation): "
          + "  ".join(f"seed {s}: {original[i, 0, idx_bm[i]]:.2f}" for i, s in enumerate(SEEDS)))
    for title, sl in ((f"n <= {ELLIPSE_END} (range of the ellipse in the printed figure)",
                       slice(0, ELLIPSE_END)), (f"all {SHOWN} iterations", slice(0, SHOWN))):
        print(f"\nfraction of the iterations with |residual at block max| > median of others, {title}")
        print("seed   " + "  ".join(f"gamma={g:<4}" for g in GAMMAS))
        for i, seed in enumerate(SEEDS):
            print(f"{seed:4d}   " + "  ".join(
                f"{np.mean(bm[i, j, sl] > med[i, j, sl]):9.2f}" for j in range(ng)))

    print("\nlevels at the points read from the printed Figure 3(a)")
    print(f"{'':62s} {'median(100)':>11s} {'median(200)':>11s} {'BM(200)':>8s}")
    print(f"{'printed figure, read by eye (block maximum about 3)':62s} "
          f"{PRINTED['median_others_at_100']:11.2f} {PRINTED['median_others_at_200']:11.2f} "
          f"{PRINTED['block_max_at_200']:8.2f}")
    print(f"{'closed form for this schedule (block maximum 3)':62s} "
          f"{closed['median_others_at_100']:11.2f} {closed['median_others_at_200']:11.2f} "
          f"{closed['block_max_at_200']:8.2f}")
    print(f"{'this run, no inflation, mean over the 6 seeds':62s} {med[:, 0, 99].mean():11.2f} "
          f"{med[:, 0, SHOWN - 1].mean():11.2f} {bm[:, 0, SHOWN - 1].mean():8.2f}")
    print("one noise level for both levels printed at n = 200? closed form: the median of the "
          f"others is at most {single['largest_possible_median_others']:.2f}; where the block "
          f"maximum has the residual {PRINTED['block_max_at_200']:.2f} (alpha_bar = "
          f"{single['alpha_bar_where_block_max_residual_is_the_printed_one']:.2f}), the median of "
          f"the others is {single['median_others_at_that_alpha_bar']:.2f}")
    print("(closed form: standardized Gaussian data and a block maximum of 3; "
          f"the block maxima of this run are {original[np.arange(ns), 0, idx_bm].mean():.2f} on average)")

    plt = c.get_plt()
    if plt is None:
        return
    t = np.arange(WINDOW)
    n = np.arange(1, SHOWN + 1)
    j_top = ng - 1                                  # the largest gamma
    win_rows = (0, j_top)                           # windows are drawn for these gammas
    fig, axes = plt.subplots(len(win_rows) + ng, ns, figsize=(13.5, 11.5))
    wlo = min(original[:, win_rows].min(), perturbed[:, win_rows].min())
    whi = max(original[:, win_rows].max(), perturbed[:, win_rows].max())
    rhi = 1.05 * max(bm.max(), med.max())

    def row_name(g):
        return "no inflation" if g == 1.0 else rf"$\gamma$ = {g:g}"

    for r, j in enumerate(win_rows):
        for i, seed in enumerate(SEEDS):
            ax = axes[r, i]
            ax.plot(t, original[i, j], color="k", lw=1.0, label="original")
            ax.plot(t, perturbed[i, j], color="C1", lw=1.0, ls="--", label=f"perturbed (n = {SHOWN})")
            ax.plot(idx_bm[i], original[i, j, idx_bm[i]], "o", mfc="none", mec="C3", ms=8,
                    label="block max. (original window)")
            ax.set_ylim(wlo - 0.3, whi + 1.9)        # headroom for the text
            value = original[i, j, idx_bm[i]]
            if j == 0:
                note = f"block max. = {value:.2f}"
            elif np.argmax(original[i, j]) == idx_bm[i]:
                note = f"value at the circle = {value:.2f}"
            else:
                note = f"value at the circle = {value:.2f}\n(the maximum moved)"
            ax.text(0.03, 0.96, note, transform=ax.transAxes, va="top", fontsize=7)
            if r == 0:
                ax.set_title(f"seed {seed}")
            if i == 0:
                ax.set_ylabel(row_name(GAMMAS[j]) + "\nvalue")
            else:
                ax.set_yticklabels([])
            ax.set_xlabel("time step", fontsize=7, labelpad=1)
    for j, g in enumerate(GAMMAS):
        for i, seed in enumerate(SEEDS):
            ax = axes[len(win_rows) + j, i]
            ax.axvspan(1, ELLIPSE_END, color="0.9")
            ax.plot(n, bm[i, j], color="C3", lw=1.0, label="block maximum")
            ax.plot(n, med[i, j], color="C0", lw=1.0, label="median of the other points")
            ax.set_ylim(0, rhi)
            ax.set_xlim(0, SHOWN)
            if i == 0:
                ax.set_ylabel(row_name(g) + "\n" + r"$|x_n^t - x_0^t|$")
            else:
                ax.set_yticklabels([])
            if j == ng - 1:
                ax.set_xlabel("iteration n")
            else:
                ax.set_xticklabels([])
    # the legends stay out of the layout so that they do not change the panel widths
    axes[0, 0].legend(fontsize=6, loc="lower left").set_in_layout(False)
    axes[len(win_rows), 0].legend(fontsize=6, loc="upper left").set_in_layout(False)
    fig.suptitle(f"1-1  Single runs of the forward process, window {WINDOW}, {label}\n"
                 f"top two rows: the window and its perturbed version at n = {SHOWN}; "
                 f"grey = range of the ellipse in the printed Figure 3 (n <= {ELLIPSE_END})",
                 y=0.995)
    fig.tight_layout()
    c.save_fig(fig, name)


if __name__ == "__main__":
    main()
