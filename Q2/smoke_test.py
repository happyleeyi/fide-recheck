"""Smoke test on a machine with PyTorch, before any real training:  python smoke_test.py

1. The real generate() of sample.py is run with the best linear denoiser in place of the
   model (for M0, M3, M4 and M6, with both choices of the reverse variance). The power of
   its output in each bin must match the exact covariance of check_sampler.py.
2. run_one.py (training and sampling) is run for a few updates and a few windows on every
   method, to see that it runs. The numbers of this part mean nothing.

--quick uses fewer windows, so that the test also finishes on a CPU.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

import q2_common as c
from check_sampler import cov_bin_power, exact_output_covariance, step_matrices
from sample import generate
from train import get_device

EXACT_METHODS = ("M0", "M3", "M4", "M6")


class ExactDenoiser(torch.nn.Module):
    """Returns what the model is trained to predict, computed with the best linear denoiser."""

    def __init__(self, m, cov_data, variance):
        super().__init__()
        coefs = c.reverse_coefficients(m, variance)
        target = c.gain_matrix(m.target_gain)
        mats = np.zeros((c.N + 1, c.T, c.T), dtype=np.float32)
        for n in range(1, c.N + 1):
            mats[n] = target @ step_matrices(m, cov_data, n, coefs)[2]
        self.register_buffer("mats", torch.tensor(mats))

    def forward(self, x, i):
        return x @ self.mats[int(i[0])].T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    c.add_setting_argument(p)
    args = p.parse_args()
    c.use_setting(args.setting)
    n_exact, n_run, tol = (20_000, 64, 0.06) if args.quick else (100_000, 2000, 0.03)
    train_batch = "200" if args.quick else "2000"

    device = get_device()
    print("torch", torch.__version__, "| numpy", np.__version__, "| device", device,
          "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "no GPU", flush=True)
    x0, rho, info = c.load_training()
    cov = c.ar1_covariance(info["std"])
    print("rho of the bands:", {b: round(float(rho[sl].mean()), 4) for b, sl in c.BANDS.items()})

    print(f"\n1. generate() with the best linear denoiser, {n_exact} windows", flush=True)
    for variance in ("forward", "posterior"):
        for name in EXACT_METHODS:
            m = c.make_method(name, rho)
            gen = torch.Generator(device=device).manual_seed(0)
            start = time.time()
            x = generate(ExactDenoiser(m, cov, variance).to(device), m, n_exact, 25000, device, gen, variance)
            expected = cov_bin_power(exact_output_covariance(m, cov, variance))
            err = float(np.max(np.abs(c.bin_power(x.astype(np.float64)) / expected - 1.0)))
            print(f"   {variance:9s} {name:4s} largest error of the bin power {100 * err:5.2f}%   "
                  f"block maximum mean {c.block_maxima(x).mean():.4f}   {time.time() - start:5.1f} s", flush=True)
            assert err < tol, (variance, name, err)

    print(f"\n2. run_one.py on every method (20 updates, {n_run} windows)", flush=True)
    out = os.path.join(c.HERE, f"runs_smoke_{os.getpid()}")      # one folder per test, so two tests cannot collide
    shutil.rmtree(out, ignore_errors=True)
    for name in c.TRAIN_METHODS:
        start = time.time()
        r = subprocess.run([sys.executable, os.path.join(c.HERE, "run_one.py"), "--method", name, "--seed", "0",
                            "--updates", "20", "--checkpoints", "10", "--n", str(n_run),
                            "--sample-batch", str(n_run), "--batch", train_batch, "--out", out,
                            "--setting", args.setting],
                           capture_output=True)
        if r.returncode != 0:
            print(r.stdout.decode("utf-8", "replace")[-2000:], r.stderr.decode("utf-8", "replace")[-4000:],
                  flush=True)
            raise SystemExit(f"run_one.py failed for {name}")
        with np.load(os.path.join(out, c.data_folder("ar1"), name, "seed0", "stats_20.npz")) as stats:
            keys = sorted({k.split("__")[0] for k in stats.files})
            assert all(np.all(np.isfinite(stats[k])) for k in stats.files), name
        print(f"   {name:9s} ok   outputs {keys}   {time.time() - start:5.1f} s", flush=True)
    shutil.rmtree(out, ignore_errors=True)
    print("\nsmoke test passed", flush=True)


if __name__ == "__main__":
    main()
