"""Shared code for the Q2 experiments: DDPM models that differ only in how noise is added.

Setting: window length 50, 1000 steps, beta linear from 1e-4 to 0.02 (as in Q1), unless
use_setting() selects another entry of SETTINGS: w30n100 is the setting of the released FIDE
code (window length 30, 100 steps, beta linear from 1e-4 to 0.2).

Every method is one member of the same family. With c = rfft(x, norm="ortho") and bin k,

    c_n[k] = a[n, k] * c_0[k] + s[n, k] * e[k],        e = rfft(eps), eps white noise,

so a method is two tables of shape (N + 1, K): a (how much of the signal is left in bin k at
step n) and s (how much noise bin k holds at step n). a[0] = 1 and s[0] = 0. The signal-to-
noise ratio of bin k at step n is a[n, k]^2 * rho[k] / s[n, k]^2, where rho[k] is the power
of the data in bin k (the power of white noise is 1 in every bin).

Methods that are trained (TRAIN_METHODS):
  M0        plain DDPM: a = sqrt(alpha_bar), s = sqrt(1 - alpha_bar) in every bin
  M1_g*     FIDE's inflation: the data are multiplied by gamma in the highest KAPPA bins and
            then treated as in M0. M2 is not trained: it is the output of M1 with those bins
            divided back by gamma.
  M3        the data are unchanged; the noise in the highest KAPPA bins is M3_GAMMA times
            smaller. The model predicts the noise that was added (plain mean squared error).
  M3w       as M3, but the model predicts the white noise, which weights the bins as in M2
  M4        the noise has the spectrum of the data: s = sqrt(1 - alpha_bar) * sqrt(rho)
  M5        white noise with a slower schedule for all bins (SNR multiplied by M3_GAMMA^2),
            so that the high band is buried at the same step as in M3
  M6        white noise with one schedule per bin, alpha_bar_k = alpha_bar /
            (alpha_bar + rho_k (1 - alpha_bar)), so that every bin has the SNR
            alpha_bar / (1 - alpha_bar) and all bins are buried at the same step. Every
            bin starts at alpha_bar_k = 1 and ends below 2e-4, but the end levels are not
            exactly equal.

Two pairs are the same process written in different coordinates, so a difference inside a
pair can only come from learning:
  M3w and M1/M2 with gamma = 3   the noised data of M1 are those of M3w with the highest
                                 KAPPA bins multiplied by gamma
  M4 and M6                      the noised data of M6 are those of M4 with bin k divided by
                                 sqrt(alpha_bar + rho_k (1 - alpha_bar))
"""
import math
import os

import numpy as np

# name of a setting: (window length T, number of steps N, last beta); the first beta is 1e-4
SETTINGS = {"w50n1000": (50, 1000, 0.02),   # as in Q1; the default
            "w30n100": (30, 100, 0.2)}      # the released FIDE code
DEFAULT_SETTING = "w50n1000"
BETA_START = 1e-4
FRAC = 0.2                  # fraction of bins that FIDE inflates
GAMMAS = (1.1, 2.0, 3.0)    # inflation weights for M1 and M2
M3_GAMMA = 3.0              # M3, M3w and the target of M5
PHI, SIGMA = 0.5, 0.05      # AR(1) coefficient and innovation std
N_TRAIN_WINDOWS = 20000     # with the default setting, the same series as in Q1
DATA_SEED = 0
TRUTH_SEED = 12345

TRAIN_METHODS = ("M0", "M1_g1.1", "M1_g2", "M1_g3", "M3", "M3w", "M4", "M5", "M6")

HERE = os.path.dirname(os.path.abspath(__file__))


def use_setting(name):
    """Set the window length T, the number of steps N and the last beta, and what follows
    from them: K rFFT bins (26 or 16), KAPPA inflated bins (5 or 3) and the three bands. All
    code reads these module variables when it runs, so a script calls this once, first."""
    global SETTING, T, N, BETA_END, K, KAPPA, BANDS
    SETTING = name
    T, N, BETA_END = SETTINGS[name]
    K = T // 2 + 1
    KAPPA = int(K * FRAC)
    BANDS = {"low": slice(0, KAPPA), "middle": slice(KAPPA, K - KAPPA), "high": slice(K - KAPPA, K)}


use_setting(DEFAULT_SETTING)


def add_setting_argument(parser):
    parser.add_argument("--setting", default=DEFAULT_SETTING, choices=list(SETTINGS),
                        help="window length and number of steps: w50n1000 (as in Q1, the default) "
                             "or w30n100 (the released FIDE code)")


def data_folder(data):
    """Folder of the runs of a data set. Every setting has its own folder, so that the runs
    of one setting are never taken for finished runs of another."""
    return data if SETTING == DEFAULT_SETTING else f"{data}_{SETTING}"


def result_file(stem):
    """results/<stem>.json with the default setting, results/<stem>_<setting>.json otherwise."""
    return os.path.join(HERE, "results", (stem if SETTING == DEFAULT_SETTING else f"{stem}_{SETTING}") + ".json")


# ----------------------------------------------------------------------------
# schedule
# ----------------------------------------------------------------------------
def alpha_bar():
    """alpha_bar for n = 0..N (alpha_bar[0] = 1)."""
    betas = np.linspace(BETA_START, BETA_END, N)
    return np.concatenate([[1.0], np.cumprod(1.0 - betas)])


# ----------------------------------------------------------------------------
# frequency helpers
# ----------------------------------------------------------------------------
def gain(x, g):
    """Multiply rFFT bin k of every window by the real number g[k] (g: (K,) or (..., K))."""
    return np.fft.irfft(np.fft.rfft(x, axis=-1, norm="ortho") * g, n=x.shape[-1], axis=-1, norm="ortho")


def gain_matrix(g):
    """The T x T matrix of gain(., g). It is symmetric."""
    return gain(np.eye(T), g)


def top_gain(gamma):
    g = np.ones(K)
    g[K - KAPPA:] = gamma
    return g


def bin_power(x):
    """Power of the windows in each bin: mean |rfft(x, ortho)|^2. White noise gives 1 everywhere."""
    return np.mean(np.abs(np.fft.rfft(x, axis=-1, norm="ortho")) ** 2, axis=0)


# ----------------------------------------------------------------------------
# data: synthetic AR(1)
# ----------------------------------------------------------------------------
def make_ar1(n, seed, burn=1000):
    """x_t = PHI * x_{t-1} + e_t with e_t ~ N(0, SIGMA^2)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, SIGMA, n + burn)
    x = np.empty(n + burn)
    x[0] = e[0]
    for i in range(1, n + burn):
        x[i] = PHI * x[i - 1] + e[i]
    return x[burn:]


def ar1_training():
    """Training windows: one series, standardized, cut into N_TRAIN_WINDOWS non-overlapping
    windows (the windows of Q1). Returns (windows, mean, std of the raw series)."""
    series = make_ar1(T * N_TRAIN_WINDOWS, DATA_SEED)
    mean, std = float(series.mean()), float(series.std())
    return ((series - mean) / std).reshape(N_TRAIN_WINDOWS, T), mean, std


def ar1_truth(n_windows, mean, std, seed=TRUTH_SEED):
    """Independent windows from the stationary AR(1) process, on the scale of the training
    data. They are the reference ("truth") for the distribution of block maxima."""
    rng = np.random.default_rng(seed)
    x = np.empty((n_windows, T))
    x[:, 0] = rng.normal(0.0, SIGMA / math.sqrt(1.0 - PHI ** 2), n_windows)
    for t in range(1, T):
        x[:, t] = PHI * x[:, t - 1] + rng.normal(0.0, SIGMA, n_windows)
    return (x - mean) / std


def ar1_covariance(std):
    """Exact covariance of a window of the stationary AR(1) process, on the scale of the
    training data (std is the standard deviation used to standardize it)."""
    lag = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    return (SIGMA ** 2 / (1.0 - PHI ** 2)) * PHI ** lag / std ** 2


def load_training(data="ar1"):
    """Returns (windows, rho, info). rho is the power of the training data in each bin."""
    if data != "ar1":
        raise ValueError("only the AR(1) data are available so far")
    x, mean, std = ar1_training()
    return x, bin_power(x), {"data": data, "mean": mean, "std": std, "windows": int(len(x))}


# ----------------------------------------------------------------------------
# methods
# ----------------------------------------------------------------------------
class Method:
    """a, s: (N + 1, K) signal and noise scale. pre_gain: gain applied to the data before
    training. target_gain: the model is trained to predict gain(eps, target_gain)."""

    def __init__(self, name, a, s, pre_gain, target_gain):
        self.name, self.a, self.s = name, a, s
        self.pre_gain, self.target_gain = pre_gain, target_gain


def make_method(name, rho):
    ab = alpha_bar()[:, None]                           # (N + 1, 1)
    a = np.sqrt(ab) * np.ones(K)
    s = np.sqrt(1.0 - ab) * np.ones(K)
    pre, target = np.ones(K), np.ones(K)
    if name == "M0":
        pass
    elif name.startswith("M1_g"):
        pre = top_gain(float(name[4:]))
    elif name in ("M3", "M3w"):
        g = top_gain(M3_GAMMA)
        s = s / g
        if name == "M3":
            target = 1.0 / g                            # predict the noise that was added
    elif name == "M4":
        s = s * np.sqrt(rho)
    elif name == "M5":
        shift = M3_GAMMA ** 2                            # SNR is multiplied by this factor
        ab5 = shift * ab / (1.0 + (shift - 1.0) * ab)
        a, s = np.sqrt(ab5) * np.ones(K), np.sqrt(1.0 - ab5) * np.ones(K)
    elif name == "M6":
        abk = ab / (ab + rho[None, :] * (1.0 - ab))
        a, s = np.sqrt(abk), np.sqrt(1.0 - abk)
    else:
        raise ValueError(f"unknown method {name}")
    return Method(name, a, s, pre, target)


def post_gain(name):
    """Gain applied to generated windows. Only M2 (M1 divided back) has one."""
    return 1.0 / top_gain(float(name[4:])) if name.startswith("M2_g") else np.ones(K)


def reverse_coefficients(m, variance="posterior"):
    """Coefficients of the reverse step n -> n - 1 for n = 1..N, per bin (index 0 is unused):

        c_{n-1} = inv_alpha[n] * c_n - eps_coef[n] * e_hat + post_std[n] * z

    where e_hat is the predicted white noise and z is new white noise. The mean is that of
    the DDPM posterior q(c_{n-1} | c_n, c_0) with c_0 replaced by its estimate
    (c_n - s e_hat) / a. The noise is one of the two usual choices:
      "posterior"  the variance of that posterior (beta-tilde); post_std[1] = 0, so no noise
                   is added at the last step
      "forward"    the variance that the forward step adds (beta), at every step including
                   the last one. This is what sample() of the released FIDE code does."""
    a, s = m.a, m.s
    alpha_rel = np.ones_like(a)
    alpha_rel[1:] = a[1:] / a[:-1]
    sig2 = np.zeros_like(a)
    sig2[1:] = s[1:] ** 2 - alpha_rel[1:] ** 2 * s[:-1] ** 2
    assert np.all(sig2[1:] > 0), "the noise added by a step must be positive"
    inv_alpha = 1.0 / alpha_rel
    eps_coef = np.zeros_like(a)
    eps_coef[1:] = sig2[1:] / (s[1:] * alpha_rel[1:])
    post_std = np.zeros_like(a)
    if variance == "posterior":
        post_std[1:] = np.sqrt(sig2[1:]) * s[:-1] / s[1:]
    elif variance == "forward":
        post_std[1:] = np.sqrt(sig2[1:])
    else:
        raise ValueError("variance must be 'posterior' or 'forward'")
    return inv_alpha, eps_coef, post_std


# ----------------------------------------------------------------------------
# SNR of a band
# ----------------------------------------------------------------------------
def band_snr(m, rho, band):
    """SNR of a band at n = 1..N: mean signal power / mean noise power over its bins."""
    r = (rho * m.pre_gain ** 2)[band]
    return (m.a[1:, band] ** 2 * r).mean(axis=1) / (m.s[1:, band] ** 2).mean(axis=1)


def crossing_step(snr):
    """Fractional step at which the SNR (for n = 1..N) falls below 1."""
    y = np.log(snr)
    if y[-1] > 0:
        return float("inf")
    i = int(np.argmax(y < 0))
    if i == 0:
        return 1.0
    return float(i + y[i - 1] / (y[i - 1] - y[i]))      # steps are numbered from 1


# ----------------------------------------------------------------------------
# block maxima
# ----------------------------------------------------------------------------
def block_maxima(x):
    return x.max(axis=-1)


def return_levels(bm, periods=(10, 100, 1000)):
    """The value that the block maximum exceeds on average once every R windows."""
    return {int(r): float(np.quantile(bm, 1.0 - 1.0 / r)) for r in periods}


def summary_stats(x):
    """What is kept of a set of generated windows (the windows themselves are not stored):
    block maxima, the largest one-step change of each window, the power of each bin, and
    10001 quantiles of all values."""
    q = (np.arange(10001) + 0.5) / 10001
    return {"bm": block_maxima(x).astype(np.float32),
            "max_step": np.abs(np.diff(x, axis=-1)).max(axis=-1).astype(np.float32),
            "bin_power": bin_power(x),
            "value_quantiles": np.quantile(x, q).astype(np.float32),
            "mean": np.float64(x.mean()), "std": np.float64(x.std())}


def wasserstein1(a, b, grid=10001):
    """Wasserstein-1 distance between two samples (quantile functions on a common grid)."""
    q = (np.arange(grid) + 0.5) / grid
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))
