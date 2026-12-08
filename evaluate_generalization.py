# -*- coding: utf-8 -*-
"""
Generalization test (Part C, question 3).

1. Trains the baseline (pop 40, mutation 0.6, shape 6-4-3-2) on the training track
   (track seed 0) for each weight seed, saving the best network to saves/.
2. Drives each saved network, with no further learning, on the training track and on
   unseen tracks (track seeds 1..N) for 30 simulated seconds.
3. Writes results/generalization.csv and prints a summary.

Added for the COSC 4550/5550 bonus assignment (not part of the original repo).

Usage:
    python evaluate_generalization.py               # 3 training seeds, 10 unseen tracks
    python evaluate_generalization.py --tracks 20
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys

import numpy as np

import headless_train as ht  # installs the no-graphics stubs
from core import Simulation
from evolution import Entity
from tiles import TileManager


def make_track(track_seed):
    np.random.seed(track_seed)
    random.seed(track_seed)
    tm = TileManager()
    tm.load_tiles(root_dir="tiles")
    return tm.generate_track(shape=(5, 3), spawn_index=0)


def drive(entity, track, seconds, dt):
    """One car with fixed weights, no evolution. Returns (checkpoints, laps, crashed, seconds driven)."""
    sim = Simulation(track=track)
    ht.spawn_cars(sim, [entity.get_nn()], entity.get_car_parameters())
    ticks, limit = 0, int(seconds // dt)
    while ticks < limit:
        if not sim.behave(dt):
            break
        sim.update(dt)
        ticks += 1
    car = sim.cars[0]
    cps = len(track.cps_arr)
    return car.score, round(car.score / cps, 2), not car.active, round(ticks * dt, 1)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tracks", type=int, default=10, help="number of unseen tracks (seeds 1..N)")
    ap.add_argument("--generations", type=int, default=50)
    args = ap.parse_args()

    settings = json.load(open("config.json"))
    dt, seconds = settings["render_timestep"], settings["timeout_seconds"]
    os.makedirs("results", exist_ok=True)
    os.makedirs("saves", exist_ok=True)

    tracks = {t: make_track(t) for t in range(0, args.tracks + 1)}
    rows = []
    for seed in range(1, args.seeds + 1):
        name = f"gen_test_seed{seed}"
        print(f"Training seed {seed} on track 0 ...", flush=True)
        subprocess.run([sys.executable, "headless_train.py", "--seed", str(seed), "--track-seed", "0",
                        "--generations", str(args.generations),
                        "--out", f"results/gen_test_train_seed{seed}.log.csv",
                        "--save-best", name], check=True, stdout=subprocess.DEVNULL)
        entity = Entity()
        entity.load_file(f"saves/{name}.json")
        for t, track in tracks.items():
            score, laps, crashed, secs = drive(entity, track, seconds, dt)
            rows.append({"train_seed": seed, "track_seed": t, "seen_in_training": t == 0,
                         "cps_per_lap": len(track.cps_arr), "score": score, "laps": laps,
                         "crashed": crashed, "seconds_driven": secs})
            print(f"  track {t:2d} {'(train)' if t == 0 else '       '} score {score:4d} "
                  f"laps {laps:4.2f} {'CRASH at %.1fs' % secs if crashed else 'survived 30s'}")

    with open("results/generalization.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    seen = [r for r in rows if r["seen_in_training"]]
    unseen = [r for r in rows if not r["seen_in_training"]]
    def summ(rs):
        return (f"mean laps {np.mean([r['laps'] for r in rs]):.2f}, "
                f"completed >=1 lap {sum(r['laps'] >= 1 for r in rs)}/{len(rs)}, "
                f"crashed {sum(r['crashed'] for r in rs)}/{len(rs)}")
    print("\nTraining track :", summ(seen))
    print("Unseen tracks  :", summ(unseen))
    print("-> results/generalization.csv")


if __name__ == "__main__":
    main()
