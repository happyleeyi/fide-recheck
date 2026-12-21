"""Generate windows from a trained model and keep their summary statistics.

  python sample.py --method M0 --seed 0 --updates 20000

Reads runs/<data>/<method>/seed<seed>/model_<updates>.pt and writes, next to it,
stats_<updates>.npz (block maxima, largest one-step change, bin power, quantiles of all
values, and the first 2000 windows) and sample_log_<updates>.json. For a model of M1 the
statistics are stored twice: for the output as it is (M1) and with the highest bins divided
back by gamma (M2). --save-windows also stores all windows (float32).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import q2_common as c
from model import Denoiser
from train import default_out, get_device, irfft, rfft, run_dir

HEAD = 2000         # number of whole windows that are kept for figures


@torch.no_grad()
def generate(model, m, n_windows, batch, device, gen, variance="forward"):
    """Reverse process with the coefficients of q2_common.reverse_coefficients."""
    inv_alpha, eps_coef, post_std = (torch.tensor(v, dtype=torch.float32, device=device)
                                     for v in c.reverse_coefficients(m, variance))
    s_last = torch.tensor(m.s[c.N], dtype=torch.float32, device=device)
    to_white = torch.tensor(1.0 / m.target_gain, dtype=torch.float32, device=device)
    out = []
    for start in range(0, n_windows, batch):
        b = min(batch, n_windows - start)
        x = irfft(rfft(torch.randn((b, c.T), generator=gen, device=device)) * s_last)
        for n in range(c.N, 0, -1):
            e_hat = rfft(model(x, torch.full((b,), n, device=device))) * to_white
            z = rfft(torch.randn((b, c.T), generator=gen, device=device))
            x = irfft(rfft(x) * inv_alpha[n] - e_hat * eps_coef[n] + z * post_std[n])
        out.append(x.cpu().numpy())
    return np.concatenate(out)


def output_names(method):
    """Names under which the output of a trained method is evaluated."""
    return [method, "M2" + method[2:]] if method.startswith("M1_g") else [method]


def sample_checkpoint(method, seed, updates, n=100000, batch=50000, variance="forward", data_name="ar1",
                      out_root=None, save_windows=False):
    device = get_device()
    gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    _, rho, _ = c.load_training(data_name)
    m = c.make_method(method, rho)
    out = run_dir(out_root or default_out(), data_name, method, seed)
    model = Denoiser(seq_len=c.T, max_i=c.N).to(device)
    saved = torch.load(os.path.join(out, f"model_{updates}.pt"), map_location=device)
    trained_with = saved.get("setting", c.DEFAULT_SETTING)       # models saved before settings existed
    if trained_with != c.SETTING:
        raise SystemExit(f"{out}: model_{updates}.pt was trained with setting {trained_with}, not {c.SETTING}")
    model.load_state_dict(saved["model"])
    model.eval()

    start = time.time()
    x = generate(model, m, n, batch, device, gen, variance).astype(np.float64)
    seconds = time.time() - start
    arrays, summary = {}, {"method": method, "seed": seed, "updates": updates, "setting": c.SETTING,
                           "windows": int(len(x)), "variance": variance, "seconds": seconds, "outputs": {}}
    for name in output_names(method):
        y = c.gain(x, c.post_gain(name))
        st = c.summary_stats(y)
        for k, v in st.items():
            arrays[f"{name}__{k}"] = v
        arrays[f"{name}__head"] = y[:HEAD].astype(np.float32)
        summary["outputs"][name] = {"mean": float(st["mean"]), "std": float(st["std"]),
                                    "block_max_mean": float(st["bm"].mean()),
                                    "return_levels": c.return_levels(st["bm"])}
    tmp = os.path.join(out, f"stats_{updates}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, os.path.join(out, f"stats_{updates}.npz"))
    if save_windows:
        np.save(os.path.join(out, f"samples_{updates}.npy"), x.astype(np.float32))
    with open(os.path.join(out, f"sample_log_{updates}.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=list(c.TRAIN_METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--n", type=int, default=100000, help="number of windows to generate")
    p.add_argument("--batch", type=int, default=50000)
    p.add_argument("--variance", default="forward", choices=["forward", "posterior"],
                   help="noise of the reverse step; 'forward' is what the released FIDE code does")
    p.add_argument("--data", default="ar1")
    p.add_argument("--out", default=default_out())
    p.add_argument("--save-windows", action="store_true")
    c.add_setting_argument(p)
    args = p.parse_args()
    c.use_setting(args.setting)
    print(json.dumps(sample_checkpoint(args.method, args.seed, args.updates, args.n, args.batch, args.variance,
                                       args.data, args.out, args.save_windows), indent=2))


if __name__ == "__main__":
    main()
