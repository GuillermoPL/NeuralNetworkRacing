# -*- coding: utf-8 -*-
"""
Optional extension: MULTI-TRACK TRAINING.

The original program measures fitness on a single track, so networks overfit to that
track (see evaluate_generalization.py). Here every network of a generation drives
on SEVERAL training tracks, and its fitness is the mean number of laps it completes
(checkpoints / checkpoints-per-lap, so tracks of different length weigh the same).
Everything else is unchanged: same network, same selection (top 3) and same mutation.

Added for the COSC 4550/5550 bonus assignment (not part of the original repo).

Usage:
    python train_multitrack.py --seed 1 --train-tracks 0 101 102 103 --save-best multi_seed1
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np

import headless_train as ht  # installs the no-graphics stubs
from core import Simulation
from evolution import Evolution, Entity
from objects import Result
from tiles import TileManager


def make_track(track_seed):
    np.random.seed(track_seed)
    random.seed(track_seed)
    tm = TileManager()
    tm.load_tiles(root_dir="tiles")
    return tm.generate_track(shape=(5, 3), spawn_index=0)


def run_on_track(nns, track, car_params, dt, tick_limit):
    """Drive all networks on one track for one generation. Returns laps per network."""
    sim = Simulation(track=track)
    ht.spawn_cars(sim, nns, car_params)
    ticks = 0
    while ticks < tick_limit:
        if not sim.behave(dt):
            break
        sim.update(dt)
        ticks += 1
    cps = len(track.cps_arr)
    return np.array([car.score / cps for car in sim.cars])


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    settings = json.load(open("config.json"))
    nn_cfg = json.load(open("default_nn_config.json"))

    ap = argparse.ArgumentParser(description="Multi-track neuro-evolution (extension)")
    ap.add_argument("--population", type=int, default=settings["population"])
    ap.add_argument("--mutation", type=float, default=settings["mutation_rate"])
    ap.add_argument("--generations", type=int, default=50)
    ap.add_argument("--train-tracks", type=int, nargs="+", default=[0, 101, 102, 103],
                    help="track seeds used for training (keep them different from the test tracks)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-best", default=None)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    if args.out is None:
        args.out = f"results/multitrack_seed{args.seed}.csv"

    tracks = [make_track(t) for t in args.train_tracks]

    np.random.seed(args.seed)
    random.seed(args.seed)
    entity = Entity()
    entity.set_parameters_from_dict(nn_cfg)
    entity.nn = entity.get_random_nn()
    car_params = entity.get_car_parameters()

    evolution = Evolution()
    evolution.mutation_rate = args.mutation
    nns = evolution.get_new_generation([entity.get_nn()], args.population)

    dt = settings["render_timestep"]
    tick_limit = int(settings["timeout_seconds"] // dt)

    best_fit, best_nn = -1.0, None
    t0 = time.time()
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "gen_best_mean_laps", "gen_mean_laps", "best_mean_laps_so_far",
                    "train_tracks", "seed"])
        for gen in range(1, args.generations + 1):
            laps = np.vstack([run_on_track(nns, tr, car_params, dt, tick_limit) for tr in tracks])
            fitness = laps.mean(axis=0)  # mean laps over the training tracks
            i_best = int(np.argmax(fitness))
            if fitness[i_best] > best_fit:
                best_fit, best_nn = float(fitness[i_best]), nns[i_best]
            w.writerow([gen, round(float(fitness.max()), 3), round(float(fitness.mean()), 3),
                        round(best_fit, 3), " ".join(map(str, args.train_tracks)), args.seed])
            f.flush()
            print(f"gen {gen:3d} | best mean laps {fitness.max():.2f} | population mean {fitness.mean():.2f} "
                  f"| best so far {best_fit:.2f}", flush=True)
            # same selection and mutation as the original (top 3, mutate all)
            results = [Result(nn=nn, score=float(fit), dist_to_next_cp=0.0) for nn, fit in zip(nns, fitness)]
            nns = evolution.get_new_generation_from_results(results, args.population)

    print(f"Done in {time.time() - t0:.0f}s -> {args.out}")
    if args.save_best:
        entity.nn = best_nn
        entity.max_score = best_fit
        entity.save_file(save_name=args.save_best, folder="saves")


if __name__ == "__main__":
    main()
