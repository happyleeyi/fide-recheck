"""Figure 1 of the report, drawn at the text width of the NeurIPS style (5.5 in).

Nothing is simulated here. The script reads the results that experiments 1-2 and 1-6 saved,
so run those first when the results folder is empty:

  python exp1_2_mean_vs_median.py
  python exp1_6_band_snr.py
  python report_figures.py

Output: figures/report_fig_residual_and_snr.pdf and .png

  left    residual averaged over 10,000 runs without inflation (experiment 1-2)
  middle  power of the data in each rFFT bin, white noise = 1 (experiment 1-6)
  right   SNR of the low band and of the high band for each inflation weight, drawn up to
          step 400 so that every step at which a band falls below an SNR of 1 is on the
          axis. The SNR needs only alpha_bar of the schedule and the power of the data.
"""
import json
import os

import numpy as np

import q1_common as c

WIDTH = 5.5                 # text width of the NeurIPS style, inches
MERGED_HEIGHT = 1.65        # height of the merged figure, inches
SNR_STEPS = 400             # steps drawn in the right panel

INK, GRID, AXIS = "#191919", "#e7e7e7", "#8a8a8a"
ORANGE, AQUA, YELLOW = "#f47230", "#00b894", "#f2a600"
GREEN, MAGENTA = "#008a17", "#ee7fac"
# inflation weights are ordered, so they take one hue from light to dark
GAMMA_COLOR = {1.0: INK, 1.1: "#84b9f3", 2.0: "#257de0", 3.0: "#0f4a96"}


def gamma_label(g):
    return "no inflation" if g == 1.0 else rf"$\gamma$ = {g:g}"


def style(plt):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.alpha": 1.0,
        "axes.axisbelow": True, "lines.linewidth": 1.3, "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": None,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name):
    os.makedirs(c.FIGURES, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(c.FIGURES, f"{name}.{ext}"))
    print("saved", os.path.join("figures", name + ".pdf"))


def figure_merged(plt):
    """The residual curves, the power of the data in each bin and the SNR of the bands in one
    row. The left panel has its own colours, because the colours of the other two panels
    stand for the inflation weight."""
    d = np.load(os.path.join(c.RESULTS, f"exp1_2_{c.TAG}.npz"))
    bm, mn = d["mean_bm"], d["mean_min"]
    mean, median = d["mean_others_mean"], d["mean_others_median"]
    e = np.load(os.path.join(c.RESULTS, f"exp1_6_{c.TAG}.npz"))
    with open(os.path.join(c.RESULTS, f"exp1_6_{c.TAG}.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    p = e["power"]
    nb = len(p)
    lo, hi = info["bands"]["low"], info["bands"]["high"]
    high = slice(hi[0], hi[1] + 1)
    _, _, abar_full = c.get_schedule()
    gammas = (1.0,) + c.GAMMAS
    k = np.arange(nb)

    def rho_bins(g):
        q = p / c.T
        q[high] = q[high] * g ** 2
        return q

    rho_low = float(rho_bins(1.0)[lo[0]:lo[1] + 1].mean())
    height = MERGED_HEIGHT
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(WIDTH, height))

    # left: residual averaged over the runs, no inflation
    n = np.arange(1, len(bm) + 1)
    h_bm, = a0.plot(n, bm, color=GREEN, label="block maximum")
    h_mean, = a0.plot(n, mean, color=YELLOW, label="mean of the others")
    h_med, = a0.plot(n, median, color=AQUA, label="median of the others")
    # the window minimum lies on the block maximum, so it is drawn last and dashed
    h_min, = a0.plot(n, mn, color=MAGENTA, ls=(0, (3, 2.5)), label="window minimum")
    a0.set_xlim(0, len(bm))
    a0.set_xticks(range(0, len(bm) + 1, 50))
    a0.set_yticks([0.0, 0.2, 0.4, 0.6])
    a0.set_xlabel("step $n$")
    # a low figure has no room for the long label and for the band labels above the squares
    low_figure = height < 1.8
    a0.set_ylabel("residual" if low_figure else "mean absolute residual")

    # middle: power of the data in each bin, white noise = 1
    a1.axvspan(lo[0] - 0.5, lo[1] + 0.5, color=ORANGE, alpha=0.13, lw=0)
    a1.axvspan(hi[0] - 0.5, hi[1] + 0.5, color="#7a7a7a", alpha=0.13, lw=0)
    a1.axhline(1.0, color=INK, lw=0.8, ls=":")
    a1.plot(k, rho_bins(1.0), color=INK, marker="o", ms=2.2)
    for g in c.GAMMAS:
        a1.plot(k[high], rho_bins(g)[high], color=GAMMA_COLOR[g], marker="s", ms=2.6, ls="")
    a1.set_xlim(-0.5, nb - 0.5)
    a1.set_xticks(range(0, nb, 5))
    top = 5.0 if low_figure else 4.3
    a1.set_ylim(0, top)
    a1.set_yticks(range(0, 5))
    a1.set_xlabel("rFFT bin $k$")
    a1.set_ylabel(r"power of the data, $\rho_k$")
    a1.text(20.0, 1.08, "white noise", ha="right", va="bottom")
    a1.text((lo[0] + lo[1]) / 2, top - 0.1, "low\nband", ha="center", va="top", linespacing=0.9)
    a1.text((hi[0] + hi[1]) / 2, top - 0.1, "high\nband", ha="center", va="top", linespacing=0.9)

    # right: SNR of the low band and of the high band for each gamma
    m = np.arange(1, SNR_STEPS + 1)
    ratio = abar_full[:SNR_STEPS] / (1 - abar_full[:SNR_STEPS])
    a2.axhline(1.0, color=INK, lw=0.8, ls=":")
    a2.plot(m, ratio * rho_low, color=ORANGE, lw=1.6)
    for g in gammas:
        a2.plot(m, ratio * float(rho_bins(g)[high].mean()), color=GAMMA_COLOR[g])
    a2.set_yscale("log")
    a2.set_ylim(0.2, 300)
    a2.set_xlim(0, SNR_STEPS)
    a2.set_xticks(range(0, SNR_STEPS + 1, 100))
    a2.set_xlabel("step $n$")
    a2.set_ylabel("SNR of the band")
    a2.annotate("low band", xy=(70, float(ratio[69] * rho_low)), xytext=(150, 90),
                ha="left", va="center", arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.6,
                                                    "shrinkA": 1, "shrinkB": 1})
    a2.text(12, 0.26, "high band", ha="left", va="bottom")

    # one legend above the left panel, one above the other two
    fig.legend([h_bm, h_mean, h_min, h_med],
               [h.get_label() for h in (h_bm, h_mean, h_min, h_med)], loc="upper left",
               ncol=2, bbox_to_anchor=(0.0, 1.01), handlelength=1.5, columnspacing=0.9,
               handletextpad=0.4, labelspacing=0.2, borderaxespad=0.1)
    handles = [plt.Line2D([], [], color=GAMMA_COLOR[g], marker="o" if g == 1.0 else "s",
                          ms=3, ls="-" if g == 1.0 else "", label=gamma_label(g)) for g in gammas]
    # the margins are fixed in inches, so that only the panels change with the height
    fig.legend(handles=handles, loc="upper center", ncol=4,
               bbox_to_anchor=(0.71, 1 - 0.068 / height),
               handlelength=1.6, columnspacing=1.4, handletextpad=0.4, borderaxespad=0.1)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.37 / height, top=1 - 0.41 / height,
                        wspace=0.42)
    save(fig, "report_fig_residual_and_snr")


def main():
    plt = c.get_plt()
    if plt is None:
        return
    style(plt)
    figure_merged(plt)


if __name__ == "__main__":
    main()
