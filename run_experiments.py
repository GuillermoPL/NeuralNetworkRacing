# -*- coding: utf-8 -*-
"""
Runs the Part B experiments with headless_train.py, several runs in parallel.

  Experiment 1 - population size: 20, 40, 80   (mutation 0.6, shape 6-4-3-2)
  Experiment 2 - mutation rate:   0.2, 0.6, 0.9 (population 40, shape 6-4-3-2)
  Experiment 3 - architecture (only with --arch): 6-2, 6-4-3-2, 6-8-8-2

Every configuration is repeated with several seeds on the SAME track (--track-seed).
Results go to results/*.csv; then run plot_experiments.py.

Added for the COSC 4550/5550 bonus assignment (not part of the original repo).

Usage:
    python run_experiments.py                 # 3 seeds, 50 generations
    python run_experiments.py --seeds 5 --arch
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3, help="repeats per configuration")
    ap.add_argument("--generations", type=int, default=50)
    ap.add_argument("--track-seed", type=int, default=0)
    ap.add_argument("--arch", action="store_true", help="also run the architecture experiment")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "results"), exist_ok=True)

    configs = set()
    for pop in (20, 40, 80):
        configs.add((pop, 0.6, "6 4 3 2"))
    for mut in (0.2, 0.6, 0.9):
        configs.add((40, mut, "6 4 3 2"))
    if args.arch:
        for shape in ("6 2", "6 4 3 2", "6 8 8 2"):
            configs.add((40, 0.6, shape))

    jobs = []
    for pop, mut, shape in sorted(configs):
        for seed in range(1, args.seeds + 1):
            jobs.append([sys.executable, os.path.join(here, "headless_train.py"),
                         "--population", str(pop), "--mutation", str(mut),
                         "--shape", *shape.split(),
                         "--generations", str(args.generations),
                         "--track-seed", str(args.track_seed), "--seed", str(seed)])

    print(f"{len(jobs)} runs, {args.workers} in parallel...")

    def run(cmd):
        p = subprocess.run(cmd, capture_output=True, text=True)
        last = (p.stdout.strip().splitlines() or ["(no output)"])[-1]
        tag = " ".join(cmd[2:])
        if p.returncode != 0:
            return f"FAILED: {tag}\n{p.stderr}"
        return f"ok: {tag}\n    {last}"

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, msg in enumerate(ex.map(run, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)

    print("All done. Now run:  python plot_experiments.py")


if __name__ == "__main__":
    main()
