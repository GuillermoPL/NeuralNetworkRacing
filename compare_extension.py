# -*- coding: utf-8 -*-
"""
Optional extension: quantitative comparison BASELINE vs MULTI-TRACK training.

For each weight seed:
  - baseline:    original fitness, trained on track 0 only        (headless_train.py)
  - multi-track: fitness = mean laps over tracks 0, 101, 102, 103 (train_multitrack.py)
Both use population 40, mutation 0.6, shape 6-4-3-2 and 50 generations.
Then every best network is driven, frozen, for 30 s on the training tracks and on
unseen test tracks (track seeds 1..N, never used by either method).

Outputs:
  results/extension_eval.csv          one row per (method, seed, track)
  results/extension_summary.csv/.tex  summary table
  results/extension_tracks.pdf/.png   mean laps per unseen track, both methods

Added for the COSC 4550/5550 bonus assignment (not part of the original repo).

Usage:
    python compare_extension.py                     # 3 seeds, 20 unseen tracks
    python compare_extension.py --seeds 5 --tracks 20
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import headless_train  # noqa: F401  (installs the no-graphics stubs)
from evaluate_generalization import drive, make_track
from evolution import Entity

TRAIN_TRACKS = [0, 101, 102, 103]
METHODS = {"baseline": "Baseline (1 track)", "multitrack": "Multi-track (4 tracks)"}
COLORS = {"baseline": "#257de0", "multitrack": "#f47230"}
INK, GRID, AXIS = "#3d3d3a", "#e7e7e7", "#c2c2c2"


def train_all(seeds, generations, workers):
    py = sys.executable
    jobs = []
    for s in seeds:
        jobs.append([py, "headless_train.py", "--seed", str(s), "--track-seed", "0",
                     "--generations", str(generations), "--out", f"results/ext_baseline_seed{s}.csv",
                     "--save-best", f"ext_baseline_seed{s}"])
        jobs.append([py, "train_multitrack.py", "--seed", str(s), "--generations", str(generations),
                     "--train-tracks", *map(str, TRAIN_TRACKS),
                     "--out", f"results/ext_multitrack_seed{s}.csv", "--save-best", f"ext_multitrack_seed{s}"])

    def run(cmd):
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        return " ".join(cmd[1:4])

    print(f"Training {len(jobs)} networks ({workers} in parallel) ...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, msg in enumerate(ex.map(run, jobs), 1):
            print(f"  [{i}/{len(jobs)}] done: {msg}", flush=True)


def summarize(rows, method, seen):
    rs = [r for r in rows if r["method"] == method and r["seen_in_training"] == seen]
    return {
        "method": METHODS[method],
        "tracks": "training" if seen else "unseen",
        "drives": len(rs),
        "mean_laps": round(float(np.mean([r["laps"] for r in rs])), 2),
        "pct_at_least_1_lap": round(float(100 * np.mean([r["laps"] >= 1 for r in rs])), 1),
        "pct_crashed": round(float(100 * np.mean([r["crashed"] for r in rs])), 1),
    }


def plot(rows, test_tracks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    x = np.arange(len(test_tracks))
    wdt = 0.38
    for k, (m, lab) in enumerate(METHODS.items()):
        means = [np.mean([r["laps"] for r in rows if r["method"] == m and r["track_seed"] == t])
                 for t in test_tracks]
        ax.bar(x + (k - 0.5) * (wdt + 0.02), means, width=wdt, color=COLORS[m], label=lab)
    ax.axhline(1, color=AXIS, lw=1, ls="--")
    ax.text(-1.25, 1.03, "1 lap", color=INK, fontsize=8, ha="left", va="bottom")
    ax.set_xlim(-1.3, len(test_tracks) - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in test_tracks], fontsize=8)
    ax.set_xlabel("Unseen test track (seed)", color=INK)
    ax.set_ylabel("Laps in 30 s\n(mean over seeds)", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    fig.tight_layout()
    fig.savefig("results/extension_tracks.pdf")
    fig.savefig("results/extension_tracks.png", dpi=150)
    plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tracks", type=int, default=20, help="unseen test tracks: seeds 1..N")
    ap.add_argument("--generations", type=int, default=50)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--skip-training", action="store_true", help="reuse saves/ext_*.json")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    seeds = list(range(1, args.seeds + 1))
    test_tracks = list(range(1, args.tracks + 1))
    assert not set(test_tracks) & set(TRAIN_TRACKS), "test tracks must differ from training tracks"

    if not args.skip_training:
        train_all(seeds, args.generations, args.workers)

    settings = json.load(open("config.json"))
    dt, seconds = settings["render_timestep"], settings["timeout_seconds"]
    tracks = {t: make_track(t) for t in TRAIN_TRACKS + test_tracks}

    rows = []
    print("Evaluating ...", flush=True)
    for m in METHODS:
        for s in seeds:
            ent = Entity()
            ent.load_file(f"saves/ext_{m}_seed{s}.json")
            for t, tr in tracks.items():
                score, laps, crashed, secs = drive(ent, tr, seconds, dt)
                rows.append({"method": m, "seed": s, "track_seed": t,
                             "seen_in_training": t in TRAIN_TRACKS if m == "multitrack" else t == 0,
                             "is_test_track": t in test_tracks, "cps_per_lap": len(tr.cps_arr),
                             "score": score, "laps": laps, "crashed": crashed, "seconds_driven": secs})

    with open("results/extension_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # summary: training tracks of each method, and the shared unseen test tracks
    test_rows = [r for r in rows if r["is_test_track"]]
    summary = [summarize(rows, "baseline", True), summarize(test_rows, "baseline", False),
               summarize(rows, "multitrack", True), summarize(test_rows, "multitrack", False)]
    with open("results/extension_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Method & Tracks & Drives & Mean laps & $\geq$1 lap (\%) & Crashed (\%) \\", r"\midrule"]
    for r in summary:
        lines.append(f"{r['method']} & {r['tracks']} & {r['drives']} & {r['mean_laps']} & "
                     f"{r['pct_at_least_1_lap']} & {r['pct_crashed']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open("results/extension_summary.tex", "w").write("\n".join(lines) + "\n")

    plot(test_rows, test_tracks)
    for r in summary:
        print(r)
    print("-> results/extension_eval.csv, extension_summary.csv/.tex, extension_tracks.pdf/.png")


if __name__ == "__main__":
    main()
