# -*- coding: utf-8 -*-
"""
Headless (no window) training runner for controlled experiments.

It runs exactly the same simulation and evolution code as the windowed app
(core.Simulation, core.Car, evolution.Evolution, tiles.TileManager), but without
drawing anything, so it runs as fast as the CPU allows instead of in real time.
After every generation it appends one row to a CSV file.

Added for the COSC 4550/5550 bonus assignment (not part of the original repo).

Usage examples:
    python headless_train.py --population 40 --mutation 0.6 --seed 1
    python headless_train.py --population 80 --mutation 0.6 --seed 2 --generations 40
    python headless_train.py --shape 6 8 2 --seed 3
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import types

import numpy as np

# ---------------------------------------------------------------------------
# Replace the drawing parts with dummies BEFORE importing the simulation code.
# The simulation logic does not depend on them; this also avoids needing OpenGL.
# ---------------------------------------------------------------------------
class _Dummy:
    def __init__(self, *args, **kwargs):
        self.opacity = 255


_graphics_stub = types.ModuleType("graphics")
_graphics_stub.CarInfo = _Dummy
_graphics_stub.CarLabel = _Dummy
sys.modules["graphics"] = _graphics_stub

_pg_graphics = types.ModuleType("pyglet.graphics")
_pg_graphics.vertex_list = lambda *a, **k: None
_pg_image = types.ModuleType("pyglet.image")
_pg_image.ImageData = lambda *a, **k: None
sys.modules["pyglet.graphics"] = _pg_graphics
sys.modules["pyglet.image"] = _pg_image

import pyglet  # noqa: E402

pyglet.graphics = _pg_graphics
pyglet.image = _pg_image

from core import Simulation, Car, index_loop  # noqa: E402
from evolution import Evolution, Entity  # noqa: E402
from tiles import TileManager  # noqa: E402


def load_json(path):
    with open(path) as f:
        return json.load(f)


def spawn_cars(sim, nns, parameters):
    """Same as Simulation.generate_cars_from_nns, without sprites/labels."""
    pos = (*sim.track.cps_arr[sim.track.spawn_index], sim.track.spawn_angle)
    sim.cars = [Car(nn=nn, pos=pos, parameters=parameters, sprite=_Dummy(), label=None) for nn in nns]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)  # tiles/ and the json configs are loaded with relative paths

    settings = load_json("config.json")
    nn_cfg = load_json("default_nn_config.json")

    ap = argparse.ArgumentParser(description="Headless NeuralNetworkRacing trainer")
    ap.add_argument("--population", type=int, default=settings["population"])
    ap.add_argument("--mutation", type=float, default=settings["mutation_rate"])
    ap.add_argument("--shape", type=int, nargs="+", default=nn_cfg["shape"],
                    help="network shape, e.g. 6 4 3 2 (first must be 6, last must be 2)")
    ap.add_argument("--generations", type=int, default=50)
    ap.add_argument("--timeout", type=float, default=settings["timeout_seconds"],
                    help="max simulated seconds per generation")
    ap.add_argument("--track-seed", type=int, default=0,
                    help="seed for the track; keep it fixed so all runs use the same track")
    ap.add_argument("--seed", type=int, default=1,
                    help="seed for the network weights and mutations (change it for repeats)")
    ap.add_argument("--out", default=None, help="CSV output path")
    ap.add_argument("--save-best", default=None,
                    help="optional: save the best network to saves/<name>.json (loadable in the app)")
    args = ap.parse_args()

    if args.shape[0] != 6 or args.shape[-1] != 2:
        ap.error("--shape must start with 6 and end with 2")

    if args.out is None:
        os.makedirs("results", exist_ok=True)
        shape_s = "-".join(map(str, args.shape))
        args.out = (f"results/pop{args.population}_mut{args.mutation}_shape{shape_s}"
                    f"_track{args.track_seed}_seed{args.seed}.csv")

    # --- track (fixed by --track-seed) ---
    np.random.seed(args.track_seed)
    random.seed(args.track_seed)
    tm = TileManager()
    tm.load_tiles(root_dir="tiles")
    track = tm.generate_track(shape=(5, 3), spawn_index=0)
    cps_per_lap = len(track.cps_arr)

    # --- everything else (fixed by --seed) ---
    np.random.seed(args.seed)
    random.seed(args.seed)

    nn_cfg["shape"] = args.shape
    entity = Entity()
    entity.set_parameters_from_dict(nn_cfg)
    entity.nn = entity.get_random_nn()

    evolution = Evolution()
    evolution.mutation_rate = args.mutation

    sim = Simulation(track=track)
    # same as App.start_simulation: first generation = mutated copies of one random network
    spawn_cars(sim, evolution.get_new_generation([entity.get_nn()], args.population),
               entity.get_car_parameters())

    dt = settings["render_timestep"]
    tick_limit = int(args.timeout // dt)  # same formula as the app

    fields = ["generation", "gen_best_score", "gen_mean_score", "best_score_so_far",
              "best_laps_so_far", "cars_alive_at_end", "sim_seconds",
              "population", "mutation_rate", "shape", "track_seed", "seed", "cps_per_lap"]
    t0 = time.time()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for gen in range(1, args.generations + 1):
            ticks = 0
            while ticks < tick_limit:
                if not sim.behave(dt):  # every car crashed
                    break
                sim.update(dt)
                ticks += 1

            results = sim.get_nns_results()
            scores = [r.score for r in results]
            alive = sum(1 for c in sim.cars if c.active)
            best = evolution.find_best_result(results)

            w.writerow({
                "generation": gen,
                "gen_best_score": max(scores),
                "gen_mean_score": round(float(np.mean(scores)), 2),
                "best_score_so_far": best.score,
                "best_laps_so_far": round(best.score / cps_per_lap, 2),
                "cars_alive_at_end": alive,
                "sim_seconds": round(ticks * dt, 2),
                "population": args.population,
                "mutation_rate": args.mutation,
                "shape": "-".join(map(str, args.shape)),
                "track_seed": args.track_seed,
                "seed": args.seed,
                "cps_per_lap": cps_per_lap,
            })
            f.flush()
            print(f"gen {gen:3d} | best {max(scores):4d} | best so far {best.score:4d} "
                  f"({best.score / cps_per_lap:.2f} laps) | alive {alive:3d} | {ticks * dt:5.1f}s sim",
                  flush=True)

            # same as App.new_generation
            spawn_cars(sim, evolution.get_new_generation_from_results(results, args.population),
                       entity.get_car_parameters())

    print(f"Done in {time.time() - t0:.0f}s -> {args.out}")

    if args.save_best:
        entity.set_nn_from_result(evolution.best_result)
        entity.gen_count = args.generations
        entity.save_file(save_name=args.save_best, folder="saves")


if __name__ == "__main__":
    main()
