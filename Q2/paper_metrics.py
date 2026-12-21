"""Block maxima metrics computed as in the released FIDE code, for all finished runs of one
setting, next to the values printed in the FIDE paper.

  python paper_metrics.py --setting w30n100

Writes results/paper_metrics[_<setting>].json.

The released code (general_utilities.py in github.com/galib19/FIDE, read on 2026-12-19)
compares the block maxima of the real windows with those of the same number of generated
windows:
  JS, KL   histograms with bins of width 1 starting at 0, clipped to [1e-10, 1];
           KL = scipy.stats.entropy(real, generated), JS = jensenshannon(real, generated) ** 2
  CRPS     properscoring.crps_ensemble(sort(real), sort(generated)) with one forecast for
           each observation, which is the mean of |sort(real) - sort(generated)|: the
           Wasserstein-1 distance of two samples of equal size. (This is how the call was
           read; properscoring was not run here.)
These definitions differ from the ones in evaluate.py. Here the real windows are the training
windows. The values depend on the number of windows that are compared, so the same
computation is also applied to windows of the true process: n training windows against n new
windows of the true process, for n = 1000 and for all training windows.

The file also holds the difference between two outputs trained with the same seed (COMPARE)
and the values printed in the paper (PRINTED).
"""
import argparse
import json
import os

import numpy as np

import q2_common as c
from evaluate import OUTPUT_ORDER, REFERENCE_SEED, find_runs

KEYS = ("js", "kl", "kl_reverse", "crps")
COMPARE = ("M1_g1.1", "M0")          # same-seed difference: the first minus the second
SMALL_SET = 1000                     # the second number of windows for the true process
# Galib, Tan and Luo, FIDE (NeurIPS 2024): column AR1 of Table 1 (DDPM, FIDE) and of Table 3
# (FIDE without frequency inflation). (value, number printed after the plus-minus sign)
PRINTED = {
    "DDPM": {"js": (0.0010, 0.0007), "kl": (0.0062, 0.0008), "crps": (0.0422, 0.0084)},
    "FIDE without frequency inflation": {"js": (0.0006, 0.0001), "kl": (0.0042, 0.0008), "crps": (0.0391, 0.0078)},
    "FIDE": {"js": (0.0004, 0.0001), "kl": (0.0030, 0.0009), "crps": (0.0310, 0.0098)},
}


def histogram(v, n):
    h = np.histogram(v, bins=n, range=(0, n))[0].astype(float)      # values outside are left out
    p = np.clip(h / h.sum(), 1e-10, 1.0)
    return p / p.sum()


def kl(p, q):
    return float(np.sum(p * np.log(p / q)))


def released_metrics(real, generated):
    """real, generated: block maxima. As in the released code, the first len(real) generated
    values are used."""
    n = len(real)
    if len(generated) < n:
        raise SystemExit(f"{len(generated)} generated windows for {n} real windows")
    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated[:n], dtype=np.float64)
    p, q = histogram(real, n), histogram(generated, n)
    m = 0.5 * (p + q)
    return {"js": 0.5 * kl(p, m) + 0.5 * kl(q, m), "kl": kl(p, q), "kl_reverse": kl(q, p),
            "crps": float(np.mean(np.abs(np.sort(real) - np.sort(generated))))}


def mean_sd(rows):
    out = {"mean": {}, "sd": {}}
    for key in KEYS:
        v = np.array([r[key] for r in rows])
        out["mean"][key] = float(v.mean())
        out["sd"][key] = float(v.std(ddof=1)) if len(v) > 1 else None
    return out


def evaluate(folder, reference_draws):
    x, mean, std = c.ar1_training()
    real = c.block_maxima(x)
    runs = []
    for method, seed, updates, path in find_runs(folder):
        with np.load(path, allow_pickle=False) as z:
            for output in sorted(k[:-4] for k in z.files if k.endswith("__bm")):
                runs.append({"output": output, "trained_as": method, "updates": updates, "seed": seed,
                             **released_metrics(real, z[output + "__bm"])})
    runs.sort(key=lambda r: (r["updates"], OUTPUT_ORDER.index(r["output"]), r["seed"]))

    summary = []
    for updates in sorted({r["updates"] for r in runs}):
        for output in OUTPUT_ORDER:
            rows = [r for r in runs if r["updates"] == updates and r["output"] == output]
            if rows:
                summary.append({"output": output, "updates": updates,
                                "seeds": [r["seed"] for r in rows], **mean_sd(rows)})

    differences = []
    for updates in sorted({r["updates"] for r in runs}):
        a, b = ({r["seed"]: r for r in runs if r["updates"] == updates and r["output"] == o} for o in COMPARE)
        seeds = sorted(set(a) & set(b))
        if len(seeds) > 1 and set(a) == set(b):
            d = {key: np.array([a[s][key] - b[s][key] for s in seeds]) for key in KEYS}
            differences.append({"output": COMPARE[0], "minus": COMPARE[1], "updates": updates, "seeds": seeds,
                                "mean": {k: float(v.mean()) for k, v in d.items()},
                                "se": {k: float(v.std(ddof=1) / np.sqrt(len(v))) for k, v in d.items()}})

    # the same computation for windows of the true process (the sets of evaluate.py)
    rng = np.random.default_rng(REFERENCE_SEED)
    true_process = {}
    for n in sorted({min(SMALL_SET, len(real)), len(real)}):
        rows = []
        for i in range(reference_draws):
            part = real if n == len(real) else rng.choice(real, n, replace=False)
            rows.append(released_metrics(part, c.block_maxima(c.ar1_truth(n, mean, std, seed=REFERENCE_SEED + i))))
        true_process[str(n)] = {"windows": n, "draws": reference_draws, "first_seed": REFERENCE_SEED, **mean_sd(rows)}

    return {"setting": c.SETTING, "window": c.T, "steps": c.N, "data": "ar1",
            "real_windows": int(len(real)),
            "printed_in_the_paper": {name: {k: list(v) for k, v in row.items()} for name, row in PRINTED.items()},
            "true_process": true_process, "same_seed_difference": differences,
            "summary": summary, "runs": runs}


def main():
    ap = argparse.ArgumentParser()
    c.add_setting_argument(ap)
    ap.add_argument("--data", default="ar1")
    ap.add_argument("--out", default=os.path.join(c.HERE, "runs"), help="folder of the runs")
    ap.add_argument("--reference-draws", type=int, default=200)
    args = ap.parse_args()
    c.use_setting(args.setting)
    if args.data != "ar1":
        raise SystemExit("only the AR(1) data are available so far")
    result = evaluate(os.path.join(args.out, c.data_folder(args.data)), args.reference_draws)
    path = c.result_file("paper_metrics")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"{len(result['runs'])} sets against the {result['real_windows']} training windows; setting {c.SETTING}")
    print(f"written: {path}")
    print("\nmean (sd over the seeds)               JS                    KL(real|generated)    CRPS")
    for s in result["summary"]:
        if s["output"] in COMPARE and len(s["seeds"]) > 1:
            print(f"{s['output']:8s} {s['updates']:6d} updates   "
                  + "   ".join(f"{s['mean'][k]:.5f} ({s['sd'][k]:.5f})" for k in ("js", "kl", "crps")))
    for d in result["same_seed_difference"]:
        print(f"{d['output']} minus {d['minus']}, {d['updates']:6d} updates: "
              + "   ".join(f"{d['mean'][k]:+.5f} (se {d['se'][k]:.5f})" for k in ("js", "kl", "crps")))
    for t in result["true_process"].values():
        print(f"true process, {t['windows']:6d} windows:   "
              + "   ".join(f"{t['mean'][k]:.5f} ({t['sd'][k]:.5f})" for k in ("js", "kl", "crps")))


if __name__ == "__main__":
    main()
