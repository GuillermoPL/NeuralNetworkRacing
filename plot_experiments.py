# -*- coding: utf-8 -*-
"""
Reads results/*.csv (from headless_train.py / run_experiments.py) and produces:
  results/exp_population.pdf/.png    best score so far vs generation, pop 20/40/80
  results/exp_mutation.pdf/.png      best score so far vs generation, mutation 0.2/0.6/0.9
  results/exp_architecture.pdf/.png  (only if those runs exist)
  results/summary.csv                one row per configuration
  results/summary_table.tex          the same table, ready to \\input{} in LaTeX

Lines are the mean over seeds, shaded bands the min-max range.
Requires matplotlib:  pip install matplotlib

Added for the COSC 4550/5550 bonus assignment (not part of the original repo).
"""
import csv
import glob
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
COLORS = ["#257de0", "#f47230", "#00b894"]  # fixed categorical order
INK, GRID, AXIS = "#3d3d3a", "#e7e7e7", "#c2c2c2"


def load_runs():
    runs = defaultdict(list)  # (pop, mut, shape) -> list of per-seed dicts of arrays
    for path in sorted(glob.glob(os.path.join(RES, "*.csv"))):
        if os.path.basename(path).startswith("summary"):
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if not rows or "best_score_so_far" not in rows[0]:
            continue
        key = (int(rows[0]["population"]), float(rows[0]["mutation_rate"]), rows[0]["shape"])
        runs[key].append({
            "seed": int(rows[0]["seed"]),
            "gen": np.array([int(r["generation"]) for r in rows]),
            "best": np.array([int(r["best_score_so_far"]) for r in rows]),
            "gen_mean": np.array([float(r["gen_mean_score"]) for r in rows]),
            "cps": int(rows[0]["cps_per_lap"]),
        })
    return runs


def stack(seed_runs, field):
    n = min(len(r[field]) for r in seed_runs)
    return np.vstack([r[field][:n] for r in seed_runs]), np.arange(1, n + 1)


def plot_experiment(runs, keys, labels, title, fname):
    keys = [k for k in keys if k in runs]
    if len(keys) < 2:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ends = []
    for i, (k, lab) in enumerate(zip(keys, labels)):
        data, gens = stack(runs[k], "best")
        mean = data.mean(axis=0)
        c = COLORS[i]
        ax.fill_between(gens, data.min(axis=0), data.max(axis=0), color=c, alpha=0.15, lw=0)
        ax.plot(gens, mean, color=c, lw=2, label=f"{lab} (n={len(runs[k])})")
        ends.append((mean[-1], lab, c, gens[-1]))
    # direct labels at line ends, nudged apart if they would overlap
    ends.sort()
    ymax = max(e[0] for e in ends) or 1
    last_y = -1e9
    for y, lab, c, g in ends:
        y = max(y, last_y + 0.07 * ymax)
        ax.text(g + 0.8, y, lab, color=INK, fontsize=8.5, va="center")
        last_y = y
    cps = runs[keys[0]][0]["cps"]
    ax.axhline(cps, color=AXIS, lw=1, ls="--")
    ax.text(1, cps, " 1 lap", color=INK, fontsize=8, va="bottom")
    ax.set_xlabel("Generation", color=INK)
    ax.set_ylabel("Best score so far\n(checkpoints)", color=INK)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, gens[-1] + 7)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, fname + ".pdf"))
    fig.savefig(os.path.join(RES, fname + ".png"), dpi=150)
    plt.close(fig)
    return True


def first_lap_gen(run):
    hit = np.nonzero(run["best"] >= run["cps"])[0]
    return int(run["gen"][hit[0]]) if len(hit) else None


def summarize(runs):
    rows = []
    for k in sorted(runs):
        rs = runs[k]
        finals = np.array([r["best"][-1] for r in rs])
        gm = np.array([r["gen_mean"][-1] for r in rs])
        laps = [first_lap_gen(r) for r in rs]
        done = [g for g in laps if g is not None]
        rows.append({
            "population": k[0], "mutation_rate": k[1], "shape": k[2], "runs": len(rs),
            "generations": len(rs[0]["gen"]),
            "final_best_mean": round(float(finals.mean()), 1), "final_best_sd": round(float(finals.std(ddof=0)), 1),
            "final_pop_mean_score": round(float(gm.mean()), 1),
            "runs_with_lap": f"{len(done)}/{len(rs)}",
            "gen_first_lap_mean": round(float(np.mean(done)), 1) if done else "",
        })
    with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [r"\begin{tabular}{rrlrrrc}", r"\toprule",
             r"Pop. & Mut. & Shape & Final best & Pop.\ mean & Laps & 1st lap (gen.) \\",
             r"\midrule"]
    for r in rows:
        lines.append(f"{r['population']} & {r['mutation_rate']} & {r['shape']} & "
                     f"{r['final_best_mean']} $\\pm$ {r['final_best_sd']} & {r['final_pop_mean_score']} & "
                     f"{r['runs_with_lap']} & {r['gen_first_lap_mean'] or '--'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(RES, "summary_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return rows


def main():
    runs = load_runs()
    if not runs:
        print("No results found in results/. Run run_experiments.py first.")
        return
    base = "6-4-3-2"
    plot_experiment(runs, [(20, 0.6, base), (40, 0.6, base), (80, 0.6, base)],
                    ["pop 20", "pop 40", "pop 80"], "Experiment 1: population size (mutation 0.6)",
                    "exp_population")
    plot_experiment(runs, [(40, 0.2, base), (40, 0.6, base), (40, 0.9, base)],
                    ["mut 0.2", "mut 0.6", "mut 0.9"], "Experiment 2: mutation rate (population 40)",
                    "exp_mutation")
    plot_experiment(runs, [(40, 0.6, "6-2"), (40, 0.6, base), (40, 0.6, "6-8-8-2")],
                    ["6-2", "6-4-3-2", "6-8-8-2"], "Experiment 3: architecture (pop 40, mutation 0.6)",
                    "exp_architecture")
    for r in summarize(runs):
        print(r)
    print("Figures and tables written to results/")


if __name__ == "__main__":
    main()
