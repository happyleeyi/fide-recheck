"""The metrics of the proposal for all finished runs of one setting.

  python evaluate.py --setting w30n100
  python evaluate.py --check                (tests the GEV fit and the other metrics)

Reads runs/<data folder>/<method>/seed<k>/stats_<updates>.npz and writes
results/metrics[_<setting>].json and results/metrics[_<setting>].csv (one row for every
output, number of updates and seed).

Reference ("truth"): one million windows of the stationary AR(1) process, on the scale of the
training data. The power of a bin is taken from the exact covariance instead.

  return level error    return level of the generated block maxima minus that of the truth,
                        for R = 10, 100 and 1000 windows
  block maxima W1       Wasserstein-1 distance to the block maxima of the truth
  block maxima KS       Kolmogorov-Smirnov distance: the largest gap between the two
                        empirical distribution functions
  block maxima JS       Jensen-Shannon divergence (natural logarithm) of two histograms with
                        JS_BINS equal bins from the smallest to the largest block maximum of
                        the training windows; values outside go to the first or last bin
  block maxima CRPS     continuous ranked probability score, with the generated block maxima
                        as the forecast ensemble, averaged over the block maxima of the truth:
                        E|X - Y| - E|X - X'| / 2. It is not 0 for a perfect model
  GEV xi                shape parameter of the GEV distribution fitted to the block maxima by
                        maximum likelihood (xi > 0: heavy upper tail, xi < 0: bounded tail).
                        Its error is taken against the mean xi of the sets of the true process
                        described below, not against the xi of the one million windows: the
                        block maxima are not exactly GEV distributed, the fitted upper bound
                        follows the largest value of the set, and so the fitted xi depends on
                        the number of windows (-0.131 for one million and -0.157 for 20,000
                        windows of length 30)
  one-step change       mean over the windows of the largest |x[t+1] - x[t]| of a window,
                        minus that of the truth
  power error           power of the generated windows in a bin divided by the exact power,
                        minus 1; averaged over the bins of a band (as in check_sampler.py)
  all values W1         Wasserstein-1 distance between all values of the generated windows
                        and all values of the truth (from 10001 quantiles)

The errors are stored with their sign (generated minus true). The summary over the seeds
holds the mean and standard deviation of the signed value and of its absolute value; the
tables of the report use the absolute errors.

Two reference rows show what the numbers mean: the training windows themselves, and sets of
windows of the true process as large as a generated set (mean and standard deviation over
--reference-draws sets). The second one is what a model without any error would get.
"""
import argparse
import csv
import json
import math
import os
import re

import numpy as np

import q2_common as c

JS_BINS = 50
GRID = (np.arange(10001) + 0.5) / 10001       # the quantile grid of q2_common.summary_stats
REFERENCE_SEED = 900000                       # seeds of the reference sets: this + 0, 1, ...
OUTPUT_ORDER = ("M0", "M1_g1.1", "M2_g1.1", "M1_g2", "M2_g2", "M1_g3", "M2_g3",
                "M3", "M3w", "M4", "M5", "M6")
METRICS = (
    ("rl10_error", "return level error, R = 10"),
    ("rl100_error", "return level error, R = 100"),
    ("rl1000_error", "return level error, R = 1000"),
    ("bm_w1", "block maxima: Wasserstein-1 distance"),
    ("bm_ks", "block maxima: Kolmogorov-Smirnov distance"),
    ("bm_js", "block maxima: Jensen-Shannon divergence"),
    ("bm_crps", "block maxima: CRPS"),
    ("gev_xi", "block maxima: GEV shape parameter xi"),
    ("gev_xi_error", "block maxima: GEV xi minus xi of the true process"),
    ("step_error", "largest one-step change: error of the mean"),
    ("power_high_error", "power of the high band: relative error"),
    ("all_w1", "all values: Wasserstein-1 distance"),
    ("power_low_error", "power of the low band: relative error"),
    ("power_middle_error", "power of the middle band: relative error"),
    ("power_max_abs_error", "power: largest |relative error| of a bin"),
)


# ----------------------------------------------------------------------------
# GEV fit
# ----------------------------------------------------------------------------
def gev_nll(p, x):
    """Negative log-likelihood of GEV(mu, sigma, xi); p = (mu, log sigma, xi)."""
    mu, sigma, xi = p[0], math.exp(p[1]), p[2]
    t = (x - mu) / sigma
    if abs(xi) < 1e-7:                                    # Gumbel limit
        return len(x) * p[1] + float(np.sum(t) + np.sum(np.exp(-t)))
    z = 1.0 + xi * t
    if z.min() <= 0.0:
        return math.inf
    lz = np.log(z)
    return len(x) * p[1] + float((1.0 + 1.0 / xi) * np.sum(lz) + np.sum(np.exp(-lz / xi)))


def gev_start(x):
    """Starting point from L-moments (Hosking's approximation)."""
    x = np.sort(x)
    n = len(x)
    i = np.arange(n)
    b0 = x.mean()
    b1 = np.sum(i / (n - 1) * x) / n
    b2 = np.sum(i * (i - 1) / ((n - 1) * (n - 2)) * x) / n
    l2, l3 = 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    k = 2.0 / (3.0 + l3 / l2) - math.log(2) / math.log(3)
    k = 7.8590 * k + 2.9554 * k * k                       # k = -xi
    if abs(k) < 1e-6:
        k = 1e-6
    sigma = l2 * k / ((1.0 - 2.0 ** (-k)) * math.gamma(1.0 + k))
    mu = b0 - sigma * (1.0 - math.gamma(1.0 + k)) / k
    return np.array([mu, math.log(sigma), -k])


def nelder_mead(f, p0, step=0.05, tol=1e-12, max_iter=2000):
    n = len(p0)
    simplex = [np.array(p0, dtype=float)]
    for j in range(n):
        q = np.array(p0, dtype=float)
        q[j] += step
        simplex.append(q)
    values = [f(q) for q in simplex]
    for _ in range(max_iter):
        order = np.argsort(values)
        simplex = [simplex[j] for j in order]
        values = [values[j] for j in order]
        if abs(values[-1] - values[0]) <= tol * (abs(values[0]) + 1.0):
            break
        centre = np.mean(simplex[:-1], axis=0)
        reflected = centre + (centre - simplex[-1])
        fr = f(reflected)
        if fr < values[0]:
            expanded = centre + 2.0 * (centre - simplex[-1])
            fe = f(expanded)
            simplex[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = reflected, fr
        else:
            contracted = centre + 0.5 * (simplex[-1] - centre)
            fc = f(contracted)
            if fc < values[-1]:
                simplex[-1], values[-1] = contracted, fc
            else:
                simplex = [simplex[0]] + [simplex[0] + 0.5 * (q - simplex[0]) for q in simplex[1:]]
                values = [values[0]] + [f(q) for q in simplex[1:]]
    j = int(np.argmin(values))
    return simplex[j], values[j]


def gev_fit(x):
    """Maximum-likelihood fit. Returns (mu, sigma, xi)."""
    x = np.asarray(x, dtype=np.float64)
    p = gev_start(x)
    while not math.isfinite(gev_nll(p, x)):               # move towards the Gumbel limit
        p[2] *= 0.5
    f = lambda q: gev_nll(q, x)                           # noqa: E731
    p, _ = nelder_mead(f, p)
    p, _ = nelder_mead(f, p, step=0.01)                   # restart: guards against a stall
    return float(p[0]), float(math.exp(p[1])), float(p[2])


# ----------------------------------------------------------------------------
# distances between two samples
# ----------------------------------------------------------------------------
def ks_distance(a_sorted, b_sorted):
    v = np.concatenate([a_sorted, b_sorted])
    fa = np.searchsorted(a_sorted, v, side="right") / len(a_sorted)
    fb = np.searchsorted(b_sorted, v, side="right") / len(b_sorted)
    return float(np.max(np.abs(fa - fb)))


def histogram(v, edges):
    h = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)[0].astype(float)
    return h / h.sum()


def js_divergence(p, q):
    m = 0.5 * (p + q)

    def kl(u):
        ok = u > 0
        return float(np.sum(u[ok] * np.log(u[ok] / m[ok])))
    return 0.5 * kl(p) + 0.5 * kl(q)


def mean_abs_difference(x_sorted):
    """E|X - X'| over all pairs of the sample (pairs of a value with itself included)."""
    n = len(x_sorted)
    return float(2.0 * np.sum((2.0 * np.arange(1, n + 1) - n - 1.0) * x_sorted) / n ** 2)


def crps(x_sorted, y_sorted, y_cumsum):
    """Mean over the observations y of the CRPS of the ensemble x."""
    m = len(y_sorted)
    k = np.searchsorted(y_sorted, x_sorted, side="right")            # number of y <= x
    below = np.where(k > 0, y_cumsum[np.maximum(k, 1) - 1], 0.0)     # sum of those y
    e_xy = float(np.mean(x_sorted * (2.0 * k - m) - 2.0 * below + y_cumsum[-1]) / m)
    return e_xy - 0.5 * mean_abs_difference(x_sorted)


def cov_bin_power(cov):
    """Exact power of each bin for windows with covariance cov (as in check_sampler.py)."""
    r = np.fft.rfft(np.eye(c.T), axis=1, norm="ortho")
    return np.real(np.einsum("ik,ij,jk->k", r.conj(), cov, r))


# ----------------------------------------------------------------------------
# the reference and the metrics of one set of windows
# ----------------------------------------------------------------------------
class Reference:
    def __init__(self, n_truth=1_000_000):
        x, mean, std = c.ar1_training()
        self.mean, self.std = mean, std
        self.training = c.summary_stats(x)
        truth = c.ar1_truth(n_truth, mean, std)
        stats = c.summary_stats(truth)
        self.n_truth = n_truth
        self.bm = np.sort(stats["bm"].astype(np.float64))
        self.bm_cumsum = np.cumsum(self.bm)
        self.bm_quantiles = np.quantile(self.bm, GRID)
        self.return_levels = c.return_levels(self.bm)
        self.step_mean = float(stats["max_step"].astype(np.float64).mean())
        self.value_quantiles = stats["value_quantiles"].astype(np.float64)
        self.power = cov_bin_power(c.ar1_covariance(std))
        bm_training = self.training["bm"].astype(np.float64)
        self.js_edges = np.linspace(bm_training.min(), bm_training.max(), JS_BINS + 1)
        self.js_hist = histogram(self.bm, self.js_edges)
        self.gev = gev_fit(self.bm)
        self.crps_truth = 0.5 * mean_abs_difference(self.bm)

    def metrics(self, stats):
        """stats: block maxima, largest one-step changes, bin power and value quantiles of one
        set of windows (the entries of q2_common.summary_stats)."""
        bm = np.sort(np.asarray(stats["bm"], dtype=np.float64))
        rl = c.return_levels(bm)
        ratio = np.asarray(stats["bin_power"], dtype=np.float64) / self.power - 1.0
        quantiles = np.asarray(stats["value_quantiles"], dtype=np.float64)
        return {
            "rl10_error": rl[10] - self.return_levels[10],
            "rl100_error": rl[100] - self.return_levels[100],
            "rl1000_error": rl[1000] - self.return_levels[1000],
            "bm_w1": float(np.mean(np.abs(np.quantile(bm, GRID) - self.bm_quantiles))),
            "bm_ks": ks_distance(bm, self.bm),
            "bm_js": js_divergence(histogram(bm, self.js_edges), self.js_hist),
            "bm_crps": crps(bm, self.bm, self.bm_cumsum),
            "gev_xi": gev_fit(bm)[2],               # gev_xi_error is added by evaluate()
            "step_error": float(np.asarray(stats["max_step"], dtype=np.float64).mean()) - self.step_mean,
            "power_high_error": float(ratio[c.BANDS["high"]].mean()),
            "all_w1": float(np.mean(np.abs(quantiles - self.value_quantiles))),
            "power_low_error": float(ratio[c.BANDS["low"]].mean()),
            "power_middle_error": float(ratio[c.BANDS["middle"]].mean()),
            "power_max_abs_error": float(np.max(np.abs(ratio))),
            # not columns of the tables: the error of the power of every bin, and where it is largest
            "bin_power_error": [float(v) for v in ratio],
            "largest_error_bin": int(np.argmax(np.abs(ratio))),
        }

    def describe(self):
        return {"truth_windows": self.n_truth,
                "return_levels": {str(k): v for k, v in self.return_levels.items()},
                "block_max_mean": float(self.bm.mean()), "block_max_std": float(self.bm.std()),
                "gev": dict(zip(("mu", "sigma", "xi"), self.gev)),
                "crps_of_the_truth": self.crps_truth,
                "largest_one_step_change_mean": self.step_mean,
                "bin_power": self.power.tolist(),
                "js_bins": JS_BINS, "js_range": [float(self.js_edges[0]), float(self.js_edges[-1])],
                "training_mean": self.mean, "training_std": self.std}


def find_runs(folder):
    """[(method, seed, updates, path of the stats file)] of every finished run."""
    found = []
    for method in c.TRAIN_METHODS:
        mdir = os.path.join(folder, method)
        if not os.path.isdir(mdir):
            continue
        for sdir in sorted(os.listdir(mdir)):
            seed = re.fullmatch(r"seed(\d+)", sdir)
            if not seed or not os.path.exists(os.path.join(mdir, sdir, "done.json")):
                continue
            for name in os.listdir(os.path.join(mdir, sdir)):
                updates = re.fullmatch(r"stats_(\d+)\.npz", name)
                if updates:
                    found.append((method, int(seed.group(1)), int(updates.group(1)),
                                  os.path.join(mdir, sdir, name)))
    return found


def mean_sd(rows):
    """Over the rows (seeds, or sets of the true process), for every metric: mean and standard
    deviation of the value, mean and standard deviation of its absolute value (mean_abs,
    sd_abs), and its root mean square (rms). For an error, mean_abs is the mean absolute
    error over the seeds."""
    out = {"mean": {}, "sd": {}, "mean_abs": {}, "sd_abs": {}, "rms": {}}
    for key, _ in METRICS:
        v = np.array([r[key] for r in rows])
        out["mean"][key] = float(v.mean())
        out["sd"][key] = float(v.std(ddof=1)) if len(v) > 1 else None
        out["mean_abs"][key] = float(np.abs(v).mean())
        out["sd_abs"][key] = float(np.abs(v).std(ddof=1)) if len(v) > 1 else None
        out["rms"][key] = float(np.sqrt(np.mean(v ** 2)))
    return out


def evaluate(folder, reference_draws):
    ref = Reference()
    runs, n_windows = [], set()
    for method, seed, updates, path in find_runs(folder):
        with np.load(path, allow_pickle=False) as z:
            for output in sorted(k[:-4] for k in z.files if k.endswith("__bm")):
                stats = {k: z[f"{output}__{k}"] for k in ("bm", "max_step", "bin_power", "value_quantiles")}
                n_windows.add(len(stats["bm"]))
                runs.append({"output": output, "trained_as": method, "updates": updates, "seed": seed,
                             **ref.metrics(stats)})
    if len(n_windows) != 1:
        raise SystemExit(f"the sets do not all have the same number of windows: {sorted(n_windows)}")
    n_windows = n_windows.pop()
    runs.sort(key=lambda r: (r["updates"], OUTPUT_ORDER.index(r["output"]), r["seed"]))

    # sets of the true process as large as a generated set: what a model without error gets
    draws = [ref.metrics(c.summary_stats(c.ar1_truth(n_windows, ref.mean, ref.std, seed=REFERENCE_SEED + i)))
             for i in range(reference_draws)]
    training = ref.metrics(ref.training)
    xi_reference = float(np.mean([d["gev_xi"] for d in draws]))
    for row in runs + draws + [training]:
        row["gev_xi_error"] = row["gev_xi"] - xi_reference

    summary = []
    for updates in sorted({r["updates"] for r in runs}):
        for output in OUTPUT_ORDER:
            rows = [r for r in runs if r["updates"] == updates and r["output"] == output]
            if rows:
                summary.append({"output": output, "updates": updates,
                                "seeds": [r["seed"] for r in rows], **mean_sd(rows)})

    return {"setting": c.SETTING, "window": c.T, "steps": c.N, "data": "ar1",
            "generated_windows": n_windows,
            "metrics": [{"key": k, "name": name} for k, name in METRICS],
            "truth": {**ref.describe(), "gev_xi_of_sets_of_the_true_process": xi_reference},
            "references": {
                "training_windows": training,
                "true_process": {"windows": n_windows, "draws": reference_draws,
                                 "first_seed": REFERENCE_SEED, **mean_sd(draws)}},
            "summary": summary, "runs": runs}


def check():
    """Tests of the functions above on cases with a known answer."""
    rng = np.random.default_rng(0)
    print("GEV fit on 200,000 draws with a known shape parameter")
    for xi in (-0.2, 0.0, 0.2):
        u = rng.uniform(size=200_000)
        x = 1.5 - 0.7 * np.log(-np.log(u)) if xi == 0 else 1.5 + 0.7 * ((-np.log(u)) ** (-xi) - 1.0) / xi
        mu, sigma, fit = gev_fit(x)
        print(f"  xi {xi:+.2f}: fitted mu {mu:.4f} (1.5), sigma {sigma:.4f} (0.7), xi {fit:+.4f}")
        assert abs(fit - xi) < 0.01 and abs(mu - 1.5) < 0.01 and abs(sigma - 0.7) < 0.01
    a, b = np.sort(rng.normal(size=300)), np.sort(rng.normal(0.3, 1.2, size=500))
    grid = np.concatenate([a, b, a - 1e-9, b - 1e-9])
    brute = np.max(np.abs((a[None, :] <= grid[:, None]).mean(axis=1) - (b[None, :] <= grid[:, None]).mean(axis=1)))
    assert abs(ks_distance(a, b) - brute) < 1e-12
    brute = np.mean(np.abs(a[:, None] - b[None, :])) - 0.5 * np.mean(np.abs(a[:, None] - a[None, :]))
    assert abs(crps(a, b, np.cumsum(b)) - brute) < 1e-10
    assert abs(mean_abs_difference(b) - np.mean(np.abs(b[:, None] - b[None, :]))) < 1e-10
    p = histogram(a, np.linspace(-1, 1, 11))
    assert abs(p.sum() - 1.0) < 1e-12 and js_divergence(p, p) == 0.0
    q = np.zeros(10)
    q[0] = 1.0
    r = np.zeros(10)
    r[9] = 1.0
    assert abs(js_divergence(q, r) - math.log(2)) < 1e-12
    print("KS distance, CRPS, mean absolute difference and JS divergence agree with direct sums")
    ref = Reference()
    same = ref.metrics({"bm": ref.bm, "max_step": np.array([ref.step_mean]), "bin_power": ref.power,
                        "value_quantiles": ref.value_quantiles})
    for key in same:
        if key not in ("bm_crps", "gev_xi", "bin_power_error", "largest_error_bin"):
            assert abs(same[key]) < 1e-9, key
    assert max(abs(v) for v in same["bin_power_error"]) < 1e-9
    assert abs(same["bm_crps"] - ref.crps_truth) < 1e-9 and same["gev_xi"] == ref.gev[2]
    print(f"the truth against itself gives 0 everywhere; CRPS of the truth {ref.crps_truth:.5f}, "
          f"GEV xi of the truth {ref.gev[2]:+.4f}")
    print("check passed")


def main():
    ap = argparse.ArgumentParser()
    c.add_setting_argument(ap)
    ap.add_argument("--data", default="ar1")
    ap.add_argument("--out", default=os.path.join(c.HERE, "runs"), help="folder of the runs")
    ap.add_argument("--reference-draws", type=int, default=200)
    ap.add_argument("--check", action="store_true", help="test the metric functions and stop")
    args = ap.parse_args()
    c.use_setting(args.setting)
    if args.check:
        check()
        return
    if args.data != "ar1":
        raise SystemExit("only the AR(1) data are available so far")
    result = evaluate(os.path.join(args.out, c.data_folder(args.data)), args.reference_draws)
    path = c.result_file("metrics")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    keys = [k for k, _ in METRICS]
    with open(path[:-5] + ".csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["output", "trained_as", "updates", "seed"] + keys)
        for r in result["runs"]:
            w.writerow([r["output"], r["trained_as"], r["updates"], r["seed"]] + [repr(r[k]) for k in keys])
    ref = result["references"]["true_process"]
    print(f"{len(result['runs'])} sets of {result['generated_windows']} windows; setting {c.SETTING}")
    print(f"written: {path} and .csv")
    last = max(r["updates"] for r in result["runs"])
    print(f"\nafter {last} updates: mean (sd over the seeds)")
    show = ("rl100_error", "bm_w1", "bm_ks", "bm_js", "gev_xi_error", "step_error", "power_high_error")
    print(f"{'output':22s}" + "".join(f"{k:>20s}" for k in show))
    for s in result["summary"]:
        if s["updates"] == last:
            print(f"{s['output']:22s}" + "".join(f"{s['mean'][k]:+10.4f} ({s['sd'][k]:.4f})" for k in show))
    print(f"{'true process (' + str(ref['draws']) + ' sets)':22s}"
          + "".join(f"{ref['mean'][k]:+10.4f} ({ref['sd'][k]:.4f})" for k in show))


if __name__ == "__main__":
    main()
