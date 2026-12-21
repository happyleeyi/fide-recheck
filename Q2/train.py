"""Train one model: one method, one seed.

  python train.py --method M0 --seed 0 --updates 20000 --checkpoints 800,4000

Writes runs/<data>/<method>/seed<seed>/model_<updates>.pt (also for every checkpoint) and
train_log.json. With --setting w30n100 the folder is runs/<data>_w30n100/...
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import q2_common as c
from model import Denoiser


def rfft(x):
    return torch.fft.rfft(x, dim=-1, norm="ortho")


def irfft(f):
    return torch.fft.irfft(f, n=c.T, dim=-1, norm="ortho")


def run_dir(out, data, method, seed):
    return os.path.join(out, c.data_folder(data), method, f"seed{seed}")


def default_out():
    return os.path.join(c.HERE, "runs")


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(method, seed, updates, checkpoints=(), batch=2000, lr=1e-3, data_name="ar1", out_root=None):
    """Returns the folder of the run. checkpoints: update counts at which the model is saved
    (the last update is always saved)."""
    device = get_device()
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    x0, rho, info = c.load_training(data_name)
    m = c.make_method(method, rho)
    data = torch.tensor(c.gain(x0, m.pre_gain), dtype=torch.float32, device=device)
    a = torch.tensor(m.a, dtype=torch.float32, device=device)
    s = torch.tensor(m.s, dtype=torch.float32, device=device)
    target_gain = torch.tensor(m.target_gain, dtype=torch.float32, device=device)
    white_target = bool(np.all(m.target_gain == 1.0))

    model = Denoiser(seq_len=c.T, max_i=c.N).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    out = run_dir(out_root or default_out(), data_name, method, seed)
    os.makedirs(out, exist_ok=True)
    save_at = sorted({int(v) for v in checkpoints if int(v) <= updates} | {updates})

    n_train = data.shape[0]
    per_epoch = n_train // batch
    log, running, start = [], 0.0, time.time()
    for step in range(1, updates + 1):
        j = (step - 1) % per_epoch
        if j == 0:
            perm = torch.randperm(n_train, generator=gen, device=device)
        xb = data[perm[j * batch:(j + 1) * batch]]
        n = torch.randint(1, c.N + 1, (xb.shape[0],), generator=gen, device=device)
        eps = torch.randn(xb.shape, generator=gen, device=device)
        e = rfft(eps)
        xn = irfft(rfft(xb) * a[n] + e * s[n])
        target = eps if white_target else irfft(e * target_gain)
        loss = torch.mean((model(xn, n) - target) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running += loss.item()
        if step % 100 == 0:
            log.append({"update": step, "loss": running / 100, "seconds": time.time() - start})
            running = 0.0
            if step % 1000 == 0:
                print(f"{method} seed {seed}: update {step:6d}  loss {log[-1]['loss']:.5f}  "
                      f"{time.time() - start:7.1f} s", flush=True)
        if step in save_at:
            torch.save({"model": model.state_dict(), "method": method, "seed": seed, "updates": step,
                        "data": data_name, "setting": c.SETTING}, os.path.join(out, f"model_{step}.tmp"))
            os.replace(os.path.join(out, f"model_{step}.tmp"), os.path.join(out, f"model_{step}.pt"))

    with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as fh:
        json.dump({"method": method, "seed": seed, "data": data_name, "setting": c.SETTING, "window": c.T,
                   "steps": c.N, "beta_end": c.BETA_END, "updates": updates, "batch": batch,
                   "lr": lr, "training_windows": int(n_train),
                   "parameters": int(sum(q.numel() for q in model.parameters())),
                   "device": str(device), "torch": torch.__version__,
                   "seconds": time.time() - start, "saved": save_at, "log": log}, fh, indent=2)
    return out


def parse_counts(text):
    return [int(v) for v in text.split(",") if v]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=list(c.TRAIN_METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, required=True, help="number of gradient steps")
    p.add_argument("--checkpoints", default="", help="comma-separated update counts to save as well")
    p.add_argument("--batch", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--data", default="ar1")
    p.add_argument("--out", default=default_out())
    c.add_setting_argument(p)
    args = p.parse_args()
    c.use_setting(args.setting)
    print("saved", train(args.method, args.seed, args.updates, parse_counts(args.checkpoints), args.batch,
                         args.lr, args.data, args.out))


if __name__ == "__main__":
    main()
