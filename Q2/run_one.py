"""One run: train one method with one seed, then generate windows at every saved checkpoint.

  python run_one.py --method M0 --seed 0 --updates 20000 --checkpoints 800,4000

A step whose output already exists is skipped, so an interrupted run can be started again.
"""
import argparse
import json
import os
import time

import q2_common as c
from sample import sample_checkpoint
from train import default_out, parse_counts, run_dir, train


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=list(c.TRAIN_METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--checkpoints", default="")
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--batch", type=int, default=2000, help="training batch size")
    p.add_argument("--sample-batch", type=int, default=50000)
    p.add_argument("--data", default="ar1")
    p.add_argument("--out", default=default_out())
    c.add_setting_argument(p)
    args = p.parse_args()
    c.use_setting(args.setting)

    counts = sorted({v for v in parse_counts(args.checkpoints) if v <= args.updates} | {args.updates})
    out = run_dir(args.out, args.data, args.method, args.seed)
    start = time.time()
    if not all(os.path.exists(os.path.join(out, f"model_{u}.pt")) for u in counts):
        train(args.method, args.seed, args.updates, counts, args.batch, 1e-3, args.data, args.out)
    print(f"{args.method} seed {args.seed}: trained, {time.time() - start:.0f} s", flush=True)
    for u in counts:
        if os.path.exists(os.path.join(out, f"stats_{u}.npz")):
            continue
        s = sample_checkpoint(args.method, args.seed, u, args.n, args.sample_batch, "forward", args.data, args.out)
        first = next(iter(s["outputs"].values()))
        print(f"{args.method} seed {args.seed}: {u} updates, {s['windows']} windows in {s['seconds']:.0f} s, "
              f"block maximum mean {first['block_max_mean']:.4f}", flush=True)
    with open(os.path.join(out, "done.tmp"), "w", encoding="utf-8") as fh:
        json.dump({"method": args.method, "seed": args.seed, "setting": c.SETTING, "checkpoints": counts,
                   "seconds": time.time() - start}, fh)
    os.replace(os.path.join(out, "done.tmp"), os.path.join(out, "done.json"))
    print(f"{args.method} seed {args.seed}: done, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
