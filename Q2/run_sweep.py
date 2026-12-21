"""All runs of one data set, several at a time on the same GPU.

  python run_sweep.py --workers 9

Every run is one process of run_one.py. The runs are ordered by seed, so with 9 workers the
9 methods of one seed run together. Runs that are finished are skipped. The first run
(M0, seed 0) saves more checkpoints: it shows how the result depends on the amount of
training. The output of every run goes to runs/<data>/logs/.

--setting w30n100 uses window length 30 and 100 steps (the released FIDE code) and writes to
runs/<data>_w30n100/, apart from the runs of the default setting.
"""
import argparse
import os
import subprocess
import sys
import time

import q2_common as c
from train import default_out, run_dir

CHECKPOINTS = "800,4000"                                # besides the last update
PILOT_CHECKPOINTS = "200,400,800,1600,3200,4000,6400,12800"  # for M0, seed 0 (includes the above)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=9, help="number of runs at the same time")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--updates", type=int, default=20000)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--sample-batch", type=int, default=50000)
    p.add_argument("--threads", type=int, default=2, help="CPU threads of each run")
    p.add_argument("--data", default="ar1")
    p.add_argument("--out", default=default_out())
    c.add_setting_argument(p)
    args = p.parse_args()
    c.use_setting(args.setting)

    tasks = [(m, s) for s in (int(v) for v in args.seeds.split(",")) for m in c.TRAIN_METHODS]
    tasks = [t for t in tasks if not os.path.exists(os.path.join(run_dir(args.out, args.data, *t), "done.json"))]
    logs = os.path.join(args.out, c.data_folder(args.data), "logs")
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    print(f"{len(tasks)} runs to do, {args.workers} at a time", flush=True)

    running, failed, start = {}, [], time.time()
    while tasks or running:
        while tasks and len(running) < args.workers:
            method, seed = tasks.pop(0)
            cps = PILOT_CHECKPOINTS if (method, seed) == ("M0", 0) else CHECKPOINTS
            log = open(os.path.join(logs, f"{method}_seed{seed}.log"), "a", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, os.path.join(c.HERE, "run_one.py"), "--method", method, "--seed", str(seed),
                 "--updates", str(args.updates), "--checkpoints", cps, "--n", str(args.n),
                 "--sample-batch", str(args.sample_batch), "--data", args.data, "--out", args.out,
                 "--setting", args.setting],
                stdout=log, stderr=subprocess.STDOUT, env=env)
            running[proc] = (method, seed, log)
        time.sleep(5)
        for proc in [q for q in running if q.poll() is not None]:
            method, seed, log = running.pop(proc)
            log.close()
            state = "done" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            if proc.returncode != 0:
                failed.append((method, seed))
            print(f"{time.time() - start:7.0f} s  {method} seed {seed}: {state}", flush=True)
    print(f"all runs finished in {time.time() - start:.0f} s; failed: {failed if failed else 'none'}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
