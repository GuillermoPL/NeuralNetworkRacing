# COSC 4550/5550 Bonus Assignment – Neuro-Evolution for Autonomous Racing

This is a fork of [TomasBrezina/NeuralNetworkRacing](https://github.com/TomasBrezina/NeuralNetworkRacing) (CC BY-NC 4.0), made for the Fall 2026 bonus assignment.

- **Report:** [`bonus_report/report.pdf`](bonus_report/report.pdf) (LaTeX source in the same folder)
- **Demo video (first 50 generations):** https://youtu.be/3HC4KvUGkjQ

## What changed

**No file of the original project was modified.** Only new files were added:

| File | Purpose |
|---|---|
| `headless_train.py` | Runs the original `Simulation`, `Car` and `Evolution` code without a window (much faster than real time). The track is fixed with `--track-seed` and the weights/mutations with `--seed`. Writes one CSV row per generation. |
| `run_experiments.py` | Part B: population 20/40/80 and mutation rate 0.2/0.6/0.9 (plus architecture 6-2, 6-4-3-2, 6-8-8-2 with `--arch`), 3 seeds each, on the same track. |
| `plot_experiments.py` | Builds the figures and the summary table from `results/*.csv`. |
| `evaluate_generalization.py` | Part C, question 3: trains on track 0 and tests the frozen best networks on 10 unseen tracks. |
| `train_multitrack.py` | **Optional extension:** fitness = mean laps over 4 training tracks (0, 101, 102, 103) instead of one. Network, selection and mutation unchanged. |
| `compare_extension.py` | Trains the baseline and multi-track versions (3 seeds each) and tests them on 20 unseen tracks: `results/extension_*`. |
| `results/` | All CSVs, figures (`exp_*.pdf/png`), `summary.csv`, `summary_table.tex` and `generalization.csv`. |
| `saves/gen_test_seed*.json`, `saves/ext_*.json` | Best trained networks. They can be loaded in the normal app. |
| `bonus_report/` | Report (PDF + LaTeX + figures). |

## How to reproduce

Use Python 3.10:

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt matplotlib

python __main__.py                          # original app (Part A)
python run_experiments.py --arch            # Part B experiments  -> results/
python plot_experiments.py                  # figures + table     -> results/
python evaluate_generalization.py           # generalization test -> results/generalization.csv
python compare_extension.py                 # extension: baseline vs multi-track on 20 unseen tracks
```

A single run can also be started directly, for example:

```bash
python headless_train.py --population 40 --mutation 0.6 --seed 1 --generations 50
```

All runs use fixed seeds, so they reproduce the same numbers.
