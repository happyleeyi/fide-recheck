"""Experiment 1-6: the signal-to-noise ratio (SNR) of each frequency band at each step.

At step n the data are sqrt(alpha_bar_n) x0 + sqrt(1 - alpha_bar_n) eps with white eps, so
for rFFT bin k

    SNR_k(n) = alpha_bar_n * P_k / ((1 - alpha_bar_n) * T),   P_k = E|rfft(x0)_k|^2,

because E|rfft(eps)_k|^2 = T for unit-variance white noise. With rho_k = P_k / T, the SNR
falls below 1 when alpha_bar_n < 1 / (1 + rho_k), i.e. at the noise level
1 - alpha_bar = rho_k / (1 + rho_k). This noise level does not depend on the schedule;
only the step at which it is reached does.

Bands (26 rFFT bins for T = 50): low = bins 0-4, middle = bins 5-20, high = bins 21-25.
The high band is exactly the set of bins that FIDE inflates (the highest 20%); the low band
is the same number of lowest bins. Inflation by gamma multiplies the power of the high band
by gamma^2. No random numbers are used apart from the data.

The step at which the SNR falls below 1 is computed on the whole 1000-step schedule, so it
can be larger than the 200 iterations that are drawn.

  python exp1_6_band_snr.py
"""
import math

import numpy as np

import q1_common as c

GAMMAS = (1.0,) + c.GAMMAS


def crossing_step(rho, abar):
    """Fractional step at which SNR = 1 (linear interpolation of log alpha_bar)."""
    target = -math.log(1.0 / (1.0 + rho))
    neg_log = np.concatenate([[0.0], -np.log(abar)])
    if target > neg_log[-1]:
        return float("inf")
    return float(np.interp(target, neg_log, np.arange(len(neg_log))))


def main():
    args = c.parse_args(__doc__, default_runs=0)
    betas, abar, abar_full = args.betas, args.abar, args.abar_full
    x0 = c.load_windows()
    p = np.mean(np.abs(np.fft.rfft(x0, axis=-1)) ** 2, axis=0)        # P_k
    nb = len(p)
    k_hi = c.n_inflated_bins(args.window)
    bands = {"low": slice(0, k_hi), "middle": slice(k_hi, nb - k_hi), "high": slice(nb - k_hi, nb)}
    omega = 2 * np.pi * np.arange(nb) / args.window
    theory = (1 - c.PHI ** 2) / (1 - 2 * c.PHI * np.cos(omega) + c.PHI ** 2)

    def rho_bins(g):
        q = p.copy()
        q[bands["high"]] *= g ** 2
        return q / args.window

    table = []
    print(f"windows = {len(x0)}, bins = {nb}, inflated bins = {k_hi} (bins {nb - k_hi}-{nb - 1})")
    print("band    gamma  rho=P/T  noise level at SNR=1  step at SNR=1  first step with SNR<1")
    for g in GAMMAS:
        r = rho_bins(g)
        for b, sl in bands.items():
            if g != 1.0 and b != "high":
                continue
            rho = float(r[sl].mean())
            n_star = crossing_step(rho, abar_full)
            row = {"band": b, "gamma": g, "rho": rho, "noise_level_at_crossing": rho / (1 + rho),
                   "alpha_bar_at_crossing": 1 / (1 + rho), "crossing_step": n_star,
                   "first_step_below_1": (int(math.floor(n_star)) + 1) if math.isfinite(n_star) else None}
            row["inside_the_shown_iterations"] = bool(n_star <= args.steps)
            table.append(row)
            print(f"{b:7s} {g:4.1f}   {rho:6.3f}   {row['noise_level_at_crossing']:.3f}"
                  f"                 {n_star:7.1f}        {row['first_step_below_1']}")
    low = next(t for t in table if t["band"] == "low")
    print(f"\ngamma that would give the high band the same rho as the low band: "
          f"{math.sqrt(low['rho'] / table[2]['rho']):.2f}")

    per_bin = [{"bin": int(k), "rho": float(p[k] / args.window), "rho_ar1_spectrum": float(theory[k]),
                "crossing_step_no_inflation": crossing_step(float(p[k] / args.window), abar_full)}
               for k in range(nb)]
    name = f"exp1_6_{c.TAG}"
    np.savez(f"{c.RESULTS}/{name}.npz", alpha_bar=abar, power=p, theory=theory)
    c.save_json(name, {"steps": args.steps, "data": c.DATA, "windows": int(len(x0)),
                       "bands": {b: [sl.start, sl.stop - 1] for b, sl in bands.items()},
                       "table": table, "per_bin": per_bin,
                       "gamma_equalizing_high_and_low": math.sqrt(low["rho"] / table[2]["rho"]),
                       **c.setting_json(args)})

    plt = c.get_plt()
    if plt is None:
        return
    n = np.arange(1, args.steps + 1)
    ratio = abar / (1 - abar)
    colors = {1.0: "k", 1.1: "C0", 2.0: "C1", 3.0: "C3"}
    fig, (a0, a1, a3) = plt.subplots(1, 3, figsize=(13.5, 3.7))
    # left panel: power of the data in each bin, with the power of unit white noise as 1
    k_all = np.arange(nb)
    for sl, shade, text in ((bands["low"], "C2", "low band"), (bands["middle"], None, "middle band"),
                            (bands["high"], "0.3", "high band")):
        if shade is not None:
            a0.axvspan(sl.start - 0.5, sl.stop - 0.5, color=shade, alpha=0.13, lw=0)
        a0.text((sl.start + sl.stop - 1) / 2, 0.955, text, transform=a0.get_xaxis_transform(),
                ha="center", va="top", fontsize=7)
    a0.axhline(1.0, color="k", lw=0.8, ls=":", label="white noise (same in every bin)")
    a0.plot(k_all, p / args.window, color="k", marker="o", ms=3, label="data, no inflation")
    for g in c.GAMMAS:
        a0.plot(k_all[bands["high"]], rho_bins(g)[bands["high"]], color=colors[g], marker="s",
                ms=3, ls="", label=rf"data, $\gamma$ = {g:g}")
    a0.set_xlim(-0.5, nb - 0.5)
    a0.set_ylim(0, 1.2 * float(rho_bins(max(c.GAMMAS)).max()))     # headroom for the band names
    a0.set_xlabel("rFFT bin k (low to high frequency)")
    a0.set_ylabel(r"power of the data, $\rho_k$ (white noise = 1)")
    a0.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.55, 0.88))
    a1.plot(n, ratio * low["rho"], color="C2", lw=2, label=f"low band (bins 0-{k_hi - 1})")
    for g in GAMMAS:
        rho = float(rho_bins(g)[bands["high"]].mean())
        a1.plot(n, ratio * rho, color=colors[g],
                label=f"high band (bins {nb - k_hi}-{nb - 1}), "
                + ("no inflation" if g == 1.0 else rf"$\gamma$ = {g:g}"))
    a1.axhline(1.0, color="k", lw=0.8, ls=":")
    a1.set_yscale("log")
    a1.set_ylim(1e-2, 1e3)
    a1.set_xlim(0, args.steps)
    a1.set_xlabel("step n")
    a1.set_ylabel("SNR of the band")
    a1.legend(fontsize=7)
    for g in GAMMAS:
        r = rho_bins(g)
        a3.plot(np.arange(nb), [crossing_step(float(v), abar_full) for v in r], color=colors[g],
                marker="o", ms=3, label="no inflation" if g == 1.0 else rf"$\gamma$ = {g:g}")
    a3.axhline(args.steps, color="k", lw=0.8, ls=":")
    a3.text(0.2, args.steps, f"last iteration on the axis of Figure 3 (n = {args.steps})",
            fontsize=7, va="bottom")
    a3.set_xlabel("rFFT bin k (low to high frequency)")
    a3.set_ylabel("step at which the SNR falls below 1")
    a3.legend(fontsize=7)
    fig.suptitle(f"1-6  SNR of each frequency band, {c.steps_text()}", y=1.0)
    fig.tight_layout()
    c.save_fig(fig, name)


if __name__ == "__main__":
    main()
