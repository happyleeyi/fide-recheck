"""Shared code for the Q1 experiments (forward process only, no training).

One setting is used for every experiment.

Read from the printed Figure 3 of FIDE:
  * window length 50
  * iterations 1 to 200 on the axis
  * the green ellipse ends at about iteration 120

Assumed, because the paper does not state the schedule behind Figure 3 (see README.md):
  * the first 200 steps of the standard DDPM schedule: 1000 steps, beta linear from 1e-4
    to 0.02 (Ho et al., 2020)

From the released FIDE code (github.com/galib19/FIDE, folder Code/):
  * whole-series standardization             (data_process.py, StandardScaler)
  * inflation: the highest 20% of the rFFT bins are multiplied by c = 1.1
    (main_temperature_example.py). With window length 50 there are 26 bins, so
    int(26 * 0.2) = 5 bins are inflated.
  * noise: L @ randn with the covariance exp(-((t_i - t_j) / 0.05)^2) + 1e-5 I on integer
    times. This matrix equals the identity up to 1e-5 (see check_setup.py), so the noise
    is white.

The released code itself uses window length 30 and 100 steps (beta from 1e-4 to 0.2).
"""
import argparse
import json
import math
import os

import numpy as np

T = 50                      # window length (printed Figure 3)
STEPS = 200                 # iterations that are run and drawn (axis of the printed Figure 3)
TOTAL_STEPS = 1000          # length of the whole schedule
BETA_START, BETA_END = 1e-4, 0.02   # standard DDPM schedule
ELLIPSE_END = 120           # the green ellipse of the printed Figure 3 ends at about n = 120
PHI, SIGMA = 0.5, 0.05      # AR(1) coefficient and innovation std (proposal, Section 4)
FRAC = 0.2                  # fraction of rFFT bins that are inflated
GAMMAS = (1.1, 2.0, 3.0)    # inflation weights (1.1 is the FIDE default)
N_SERIES_WINDOWS = 20000    # the synthetic series holds this many non-overlapping windows
DATA_SEED = 0
DATA = "synthetic"
SCHEDULE = "first200of1000"
SCHEDULE_LABEL = "first 200 of 1000 steps (beta 1e-4 to 0.02)"
TAG = f"window{T}_{SCHEDULE}"       # part of the name of every output file

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")


# ----------------------------------------------------------------------------
# schedule
# ----------------------------------------------------------------------------
def get_schedule():
    """Return (betas, alpha_bar, alpha_bar_full): beta and alpha_bar of the STEPS steps that
    are run, and alpha_bar of the whole schedule. betas[n-1] is the variance added at step n."""
    betas_full = np.linspace(BETA_START, BETA_END, TOTAL_STEPS)
    abar_full = np.cumprod(1.0 - betas_full)
    return betas_full[:STEPS], abar_full[:STEPS], abar_full


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def make_ar1(n, seed=DATA_SEED, burn=1000):
    """x_t = PHI * x_{t-1} + e_t with e_t ~ N(0, SIGMA^2)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, SIGMA, n + burn)
    x = np.empty(n + burn)
    x[0] = e[0]
    for i in range(1, n + burn):
        x[i] = PHI * x[i - 1] + e[i]
    return x[burn:]


def load_windows(n_windows=None):
    """Synthetic AR(1) series: standardize the whole series, then cut it into
    N_SERIES_WINDOWS non-overlapping windows of length T (independent runs).
    The first n_windows of them are returned."""
    series = make_ar1(T * N_SERIES_WINDOWS)
    z = (series - series.mean()) / series.std()
    w = z.reshape(N_SERIES_WINDOWS, T)
    if n_windows is not None:
        w = w[:n_windows]
    return np.ascontiguousarray(w)


# ----------------------------------------------------------------------------
# high-frequency inflation (FIDE, Section 4.1)
# ----------------------------------------------------------------------------
def n_inflated_bins(t=T, frac=FRAC):
    return int((t // 2 + 1) * frac)


def inflate(x, gamma, frac=FRAC):
    """Multiply the highest-frequency rFFT bins of each window by gamma."""
    f = np.fft.rfft(x, axis=-1)
    k = int(f.shape[-1] * frac)
    f[..., f.shape[-1] - k:] *= gamma
    return np.fft.irfft(f, n=x.shape[-1], axis=-1)


# ----------------------------------------------------------------------------
# forward process
# ----------------------------------------------------------------------------
def track_residuals(x0, betas, rng, idx_bm, idx_min=None):
    """Run the DDPM forward Markov chain x_n = sqrt(1-beta_n) x_{n-1} + sqrt(beta_n) eps_n
    on every window in x0 (shape (R, T)) and record |x_n - x_0| per step.

    Returns a dict of float32 arrays of shape (N, R):
      bm             at the block maximum (index idx_bm)
      others_mean    mean over the other T-1 points
      others_median  median over the other T-1 points
      min            at the window minimum (index idx_min), if given
    """
    r, t = x0.shape
    n_steps = len(betas)
    rows = np.arange(r)
    others = np.ones((r, t), dtype=bool)
    others[rows, idx_bm] = False
    keys = ["bm", "others_mean", "others_median"] + (["min"] if idx_min is not None else [])
    out = {k: np.empty((n_steps, r), dtype=np.float32) for k in keys}
    x = x0.copy()
    for n in range(n_steps):
        x = np.sqrt(1.0 - betas[n]) * x + np.sqrt(betas[n]) * rng.standard_normal(x.shape)
        a = np.abs(x - x0)
        out["bm"][n] = a[rows, idx_bm]
        o = a[others].reshape(r, t - 1)
        out["others_mean"][n] = o.mean(axis=1)
        out["others_median"][n] = np.median(o, axis=1)
        if idx_min is not None:
            out["min"][n] = a[rows, idx_min]
    return out


# ----------------------------------------------------------------------------
# expected size of the residual: E|(sqrt(abar) - 1) x0 + sqrt(1 - abar) eps|
# ----------------------------------------------------------------------------
def erf(x):
    """Vectorized error function (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7)."""
    x = np.asarray(x, dtype=float)
    s = np.sign(x)
    ax = np.abs(x)
    tt = 1.0 / (1.0 + 0.3275911 * ax)
    poly = tt * (0.254829592 + tt * (-0.284496736 + tt * (1.421413741
                 + tt * (-1.453152027 + tt * 1.061405429))))
    return s * (1.0 - poly * np.exp(-ax * ax))


def folded_mean(mu, sigma):
    """E|X| for X ~ N(mu, sigma^2)."""
    mu = np.asarray(mu, dtype=float)
    if sigma == 0:
        return np.abs(mu)
    return (sigma * math.sqrt(2.0 / math.pi) * np.exp(-mu ** 2 / (2.0 * sigma ** 2))
            + mu * erf(mu / (math.sqrt(2.0) * sigma)))


def expected_abs_residual(x0_values, alpha_bar_n):
    """Mean over the given x0 values of E|(sqrt(abar)-1) x0 + sqrt(1-abar) eps|."""
    return float(np.mean(folded_mean((math.sqrt(alpha_bar_n) - 1.0) * x0_values,
                                     math.sqrt(1.0 - alpha_bar_n))))


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def parse_args(description, default_runs):
    """Parse the command line and attach the setting to the result:

      window     window length
      steps      number of steps that are run and drawn
      betas      beta of these steps
      abar       alpha_bar of these steps
      abar_full  alpha_bar of the whole 1000-step schedule
      early      number of steps with alpha_bar >= 0.9 (the early steps)
      ellipse    last step of the range of the ellipse in the printed Figure 3
    """
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=int, default=default_runs)
    args = p.parse_args()
    args.window = T
    args.steps = STEPS
    args.betas, args.abar, args.abar_full = get_schedule()
    args.early = int(np.sum(args.abar >= 0.9))
    args.ellipse = ELLIPSE_END
    return args


def steps_text():
    """Setting as it appears in figure titles."""
    return f"window {T}, {SCHEDULE_LABEL}"


def title_tail(args):
    """Setting and the meaning of the marked ranges, for figure titles."""
    return (f"{steps_text()}\n(grey = range of the ellipse in the printed Figure 3, "
            f"n <= {args.ellipse}; dotted line = last step with alpha_bar >= 0.9, n = {args.early})")


def shade(ax, args):
    """Grey over the range of the printed ellipse and a dotted line at the last step with
    alpha_bar >= 0.9."""
    ax.axvspan(1, args.ellipse, color="0.9")
    ax.axvline(args.early, color="0.3", lw=0.9, ls=":")


def setting_json(args):
    """Entries that describe the setting, written to every result file."""
    return {"window": args.window, "schedule": SCHEDULE, "schedule_label": SCHEDULE_LABEL,
            "beta_start": BETA_START, "beta_end": BETA_END, "total_steps": TOTAL_STEPS,
            "shown_iterations": args.steps,
            "early_steps_definition": "steps with alpha_bar >= 0.9",
            "last_step_with_alpha_bar_at_least_0.9": args.early,
            "noise_level_at_that_step": float(1 - args.abar[args.early - 1]),
            "ellipse_end": args.ellipse,
            "noise_level_at_ellipse_end": float(1 - args.abar[args.ellipse - 1]),
            "noise_level_at_last_shown_iteration": float(1 - args.abar[-1])}


def save_json(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
    print("saved", os.path.relpath(path, HERE))


def get_plt():
    """Return matplotlib.pyplot, or None when matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: numbers were saved, the figure was skipped")
        return None
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def save_fig(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"))
    print("saved", os.path.join("figures", name + ".png"))


def report_steps(steps=STEPS):
    """Steps at which numbers are reported: 5%, 10%, 25%, 50% and 100% of the steps that are run."""
    return [max(1, int(round(f * steps))) for f in (0.05, 0.10, 0.25, 0.50, 1.00)]


def mean_se(a):
    """Mean and standard error over runs (axis 1) of an (N, R) array."""
    a = a.astype(np.float64)
    return a.mean(axis=1), a.std(axis=1, ddof=1) / math.sqrt(a.shape[1])
