"""CLI entry point for ToxCysity experiments.

    python experiments/run.py v0                      # one variant
    python experiments/run.py v0 v1 v2 v3 v4 v4ng     # full ablation
    python experiments/run.py v0 v4 --split family    # honest split
    python experiments/run.py v0 v4 --seeds 19 7 1234 # mean +/- std
    python experiments/run.py v4 --test               # final model only

Prints a markdown table at the end, ready to paste into the report.
"""
import argparse
import statistics
import sys
from dataclasses import replace
from pathlib import Path

# Lets this run as a plain script from the repo root while `from src.x import
# y` still resolves.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.config import VARIANTS
from src.train import run

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="+", choices=list(VARIANTS))
ap.add_argument("--seeds", type=int, nargs="+", default=None)
ap.add_argument("--split", default=None, choices=["random", "family"])
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--select-on", default=None, choices=["auprc", "f1"])
ap.add_argument("--test", action="store_true",
                help="also score the held-out test set (final models only)")
ap.add_argument("--threads", type=int, default=8,
                help="cap CPU threads so we don't hog all 32 cores")
args = ap.parse_args()

torch.set_num_threads(args.threads)

rows = []
for key in args.variants:
    base = VARIANTS[key]
    runs = []
    for seed in (args.seeds or [base.seed]):
        # replace() rather than mutating VARIANTS[key]: mutation would leak
        # settings between variants within a single multi-variant run.
        cfg = replace(base, seed=seed)
        if args.split:
            cfg = replace(cfg, split=args.split)
        if args.epochs:
            cfg = replace(cfg, epochs=args.epochs)
        if args.select_on:
            cfg = replace(cfg, select_on=args.select_on)
        print(f"\n=== {key} seed={seed} split={cfg.split} === {cfg.notes}",
              flush=True)
        _, res = run(cfg, eval_test=args.test)
        runs.append(res)
    rows.append((base.name, runs))


def agg(runs, path):
    """mean +/- std across seeds; a single seed prints as a bare number."""
    vals = []
    for r in runs:
        v = r
        for k in path:
            v = v[k]
        vals.append(v)
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f}+/-{statistics.stdev(vals):.3f}"


scope = "test_full" if args.test else "val_full"
print(f"\n({scope.replace('_full','')} metrics)")
print("\n| variant | AUPRC | F1@0 | F1@best | matched F1 | exact-protein | params |")
print("|---|---|---|---|---|---|---|")
for name, runs in rows:
    print(f"| {name} "
          f"| {agg(runs, [scope, 'independent', 'auprc'])} "
          f"| {agg(runs, [scope, 'independent', 'f1'])} "
          f"| {agg(runs, [scope, 'independent', 'f1_best'])} "
          f"| {agg(runs, [scope, 'matched', 'f1'])} "
          f"| {agg(runs, [scope, 'matched', 'exact_protein_acc'])} "
          f"| {runs[0]['n_params']:,} |")
