"""Writes the two result tables of the report as LaTeX.

  python tables.py --setting w30n100

Reads results/metrics[_<setting>].json (written by evaluate.py) and
results/paper_metrics[_<setting>].json (written by paper_metrics.py) and writes

  results/table_metrics[_<setting>].tex   metrics of the proposal after the last number of
                                          updates: mean with the standard deviation over the
                                          seeds as a subscript. Errors are absolute errors:
                                          |generated - true| of each seed, then the mean
  results/table_paper[_<setting>].tex     metrics computed as in the released FIDE code after
                                          the last number of updates, next to the values
                                          printed in the paper

Each file holds one tabular environment (package booktabs) for \\input inside a table
environment. Both fit a text width of 5.5in at the normal size of 10 pt: the first with
\\setlength{\\tabcolsep}{4pt} (393.5 pt wide), the second as it is (385.3 pt). The units of the
first table go into its caption: 1e-2, and percent for the high-frequency power.
The script also prints the numbers that the captions and the text quote.
"""
import argparse
import json

import numpy as np

import q2_common as c

# names of the outputs in the tables; a rule is drawn above the outputs of GROUP_STARTS
LABELS = {
    "M0": "M0",
    "M1_g1.1": "M1, $\\gamma{=}1.1^{\\dagger}$", "M1_g2": "M1, $\\gamma{=}2^{\\dagger}$", "M1_g3": "M1, $\\gamma{=}3^{\\dagger}$",
    "M2_g1.1": "M2, $\\gamma{=}1.1$", "M2_g2": "M2, $\\gamma{=}2$", "M2_g3": "M2, $\\gamma{=}3$",
    "M3": "M3", "M3w": "M3, 2nd version", "M4": "M4", "M5": "M5", "M6": "M6",
}
GROUP_STARTS = ("M1_g1.1", "M2_g1.1", "M3", "M5")
PAPER_LABELS = {"M0": "M0 (plain DDPM)", "M1_g1.1": "M1, $\\gamma{=}1.1$ (inflation only)"}

# columns of the first table: (key in the JSON file, kind); kinds: e = absolute error in units
# of 1e-2, w = distance in units of 1e-2, p = absolute relative error in percent. For e and p
# the absolute error of each seed is averaged (mean_abs, sd_abs of evaluate.py).
METRIC_COLUMNS = (("rl10_error", "e"), ("rl100_error", "e"), ("rl1000_error", "e"), ("bm_w1", "w"),
                  ("step_error", "e"), ("power_high_error", "p"), ("all_w1", "w"))


def cell(row, key):
    """Mean with the standard deviation as a subscript, times 100 (units of 1e-2, or percent)."""
    return f"${100.0 * row['mean_abs'][key]:.1f}_{{\\pm{100.0 * row['sd_abs'][key]:.1f}}}$"


def table_metrics(data):
    last = max(s["updates"] for s in data["summary"] if len(s["seeds"]) > 1)
    rows = {s["output"]: s for s in data["summary"] if s["updates"] == last}
    # short column heads, so that seven columns fit the text width without a smaller type size
    lines = [
        "\\begin{tabular}{@{}l rrr r rr r@{}}", "\\toprule",
        " & \\multicolumn{3}{c}{Return level} & \\multicolumn{1}{c}{Maxima} & \\multicolumn{2}{c}{Peaks} & \\multicolumn{1}{c}{All values} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-8}",
        "Method & $R{=}10$ & $R{=}100$ & $R{=}1000$ & $W_1$ & Step & HF power & $W_1$ \\\\",
        "\\midrule"]
    for output, label in LABELS.items():
        if output not in rows:
            continue
        if output in GROUP_STARTS:
            lines.append("\\midrule")
        s = rows[output]
        lines.append(label + " & " + " & ".join(cell(s, k) for k, _ in METRIC_COLUMNS) + " \\\\")
    tp = data["references"]["true_process"]
    lines += ["\\midrule",
              "True process & " + " & ".join(cell(tp, k) for k, _ in METRIC_COLUMNS) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n", last


def paper_cell(mean, sd, key):
    dec = 5 if key == "js" else 4
    return f"${mean:.{dec}f} \\pm {sd:.{dec}f}$"


def table_paper(pm):
    """The rows of these experiments are those after the last number of updates."""
    keys = ("js", "kl", "crps")
    last = max(s["updates"] for s in pm["summary"] if len(s["seeds"]) > 1)
    lines = ["\\begin{tabular}{@{}l ccc@{}}", "\\toprule", "Method & JS & KL & CRPS \\\\", "\\midrule",
             "\\multicolumn{4}{@{}l}{\\emph{Printed in the FIDE paper for its AR(1) data}} \\\\"]
    for name, row in pm["printed_in_the_paper"].items():       # as printed: four decimals
        lines.append(f"{name} & " + " & ".join(f"${row[k][0]:.4f} \\pm {row[k][1]:.4f}$" for k in keys) + " \\\\")
    lines += ["\\midrule", "\\multicolumn{4}{@{}l}{\\emph{These experiments, with the computation of the released code}} \\\\"]
    for output, label in PAPER_LABELS.items():
        s = next(s for s in pm["summary"] if s["updates"] == last and s["output"] == output)
        lines.append(f"{label} & " + " & ".join(paper_cell(s["mean"][k], s["sd"][k], k) for k in keys) + " \\\\")
    tp = pm["true_process"][str(pm["real_windows"])]
    lines += ["\\midrule",
              "True process & " + " & ".join(paper_cell(tp["mean"][k], tp["sd"][k], k) for k in keys) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def rank_correlation(a, b):
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (np.asarray(a), np.asarray(b)))
    return float(np.corrcoef(ra, rb)[0, 1])


def quoted_numbers(data, pm, last):
    runs = [r for r in data["runs"] if r["updates"] == last]
    w1 = [r["bm_w1"] for r in runs]
    print(f"\nnumbers quoted with the first table ({last} updates, {len(runs)} sets)")
    print("  rank correlation of the Wasserstein-1 distance of the block maxima with: "
          + ", ".join(f"{name} {rank_correlation(w1, [r[k] for r in runs]):.3f}"
                      for k, name in (("bm_ks", "KS"), ("bm_js", "JS"), ("bm_crps", "CRPS"), ("all_w1", "W1 of all values"))))
    xi = [s["mean"]["gev_xi"] for s in data["summary"] if s["updates"] == last]
    tp = data["references"]["true_process"]
    print(f"  GEV xi of the outputs (means): {min(xi):+.3f} to {max(xi):+.3f}; "
          f"true process {tp['mean']['gev_xi']:+.3f} +- {tp['sd']['gev_xi']:.3f}")
    print("\nnumbers quoted with the second table")
    for t in pm["true_process"].values():
        print(f"  true process, {t['windows']} windows ({t['draws']} sets): CRPS {t['mean']['crps']:.4f} +- {t['sd']['crps']:.4f}, "
              f"JS {t['mean']['js']:.5f} +- {t['sd']['js']:.5f}")
    for d in pm["same_seed_difference"]:
        if d["updates"] != last:
            continue
        print(f"  {d['output']} minus {d['minus']}, same seed, {d['updates']} updates (mean +- standard error): "
              + ", ".join(f"{name} {d['mean'][k]:+.4f} +- {d['se'][k]:.4f}" for k, name in (("js", "JS"), ("kl", "KL"), ("crps", "CRPS"))))
    p = pm["printed_in_the_paper"]
    print("  printed in the paper, FIDE minus FIDE without frequency inflation: "
          + ", ".join(f"{name} {p['FIDE'][k][0] - p['FIDE without frequency inflation'][k][0]:+.4f}"
                      for k, name in (("js", "JS"), ("kl", "KL"), ("crps", "CRPS"))))
    ours = {s["output"]: s["mean"] for s in pm["summary"] if s["updates"] == last}
    for output, name in (("M0", "DDPM"), ("M1_g1.1", "FIDE")):
        ratios = [ours[output][k] / p[name][k][0] for k in ("js", "kl", "crps")]
        print(f"  {output} divided by the printed {name} row (JS, KL, CRPS): "
              + ", ".join(f"{v:.2f}" for v in ratios) + f"; from {min(ratios):.2f} to {max(ratios):.2f}")

    # what the interpretation of the first table says in words
    print(f"\nbehind the interpretation of the first table ({last} updates)")
    summary = {s["output"]: s for s in data["summary"] if s["updates"] == last}
    edge = c.K - c.KAPPA                                     # the first of the highest bins
    print("  error of the high-frequency power with its sign, mean over the seeds (%): "
          + ", ".join(f"{o} {100 * s['mean']['power_high_error']:+.1f}" for o, s in summary.items()))
    print("  largest |error| of the power of a bin, mean over the seeds (%): "
          + ", ".join(f"{o} {100 * s['mean']['power_max_abs_error']:.1f}" for o, s in summary.items()))
    print(f"  bin with the largest error for each seed, and the mean error of bins {edge - 1} and {edge} (%); "
          f"the highest bins are {edge} to {c.K - 1}")
    for o in summary:
        mine = sorted((r for r in runs if r["output"] == o), key=lambda r: r["seed"])
        below = np.mean([r["bin_power_error"][edge - 1] for r in mine])
        above = np.mean([r["bin_power_error"][edge] for r in mine])
        print(f"    {o:8s} " + " ".join(f"{r['largest_error_bin']:2d}" for r in mine)
              + f"   bin {edge - 1}: {100 * below:+6.1f}   bin {edge}: {100 * above:+6.1f}")
    with open(c.result_file("check_sampler"), encoding="utf-8") as fh:
        exact = json.load(fh)["exact_output"]["forward"]
    print("  best denoiser (check_sampler.py): error of the high-frequency power | largest |error| of a bin (%)")
    for o in summary:
        if o in exact:
            print(f"    {o:8s} {100 * exact[o]['band_power_error']['high']:+5.1f} | {100 * exact[o]['max_abs_bin_power_error']:4.1f}")


def main():
    ap = argparse.ArgumentParser()
    c.add_setting_argument(ap)
    args = ap.parse_args()
    c.use_setting(args.setting)
    with open(c.result_file("metrics"), encoding="utf-8") as fh:
        data = json.load(fh)
    with open(c.result_file("paper_metrics"), encoding="utf-8") as fh:
        pm = json.load(fh)
    assert data["setting"] == c.SETTING == pm["setting"]
    first, last = table_metrics(data)
    for stem, text in (("table_metrics", first), ("table_paper", table_paper(pm))):
        path = c.result_file(stem)[:-5] + ".tex"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"written: {path}")
    quoted_numbers(data, pm, last)


if __name__ == "__main__":
    main()
