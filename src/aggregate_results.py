"""Aggregates per-fold summary.json files into a mean +/- std comparison
table across the 4 ablation model variants.

Usage: python src/aggregate_results.py [--runs-dir runs]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

METRICS = ["test_accuracy", "test_macro_f1", "test_time_mae", "test_location_mae"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    args = p.parse_args()

    by_model = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*", "summary.json"))):
        with open(path) as f:
            summary = json.load(f)
        by_model[summary["model"]].append(summary)

    if not by_model:
        print(f"No summary.json files found under {args.runs_dir}/")
        return

    header = f"{'model':<12}" + "".join(f"{m:>22}" for m in METRICS) + f"{'n_folds':>10}"
    print(header)
    print("-" * len(header))

    for model, runs in by_model.items():
        row = f"{model:<12}"
        for m in METRICS:
            vals = [r[m] for r in runs]
            row += f"{np.mean(vals):>10.4f} +/- {np.std(vals):<6.4f}"
        row += f"{len(runs):>10}"
        print(row)

    print()
    print("Per-fold detail:")
    for model, runs in sorted(by_model.items()):
        for r in sorted(runs, key=lambda x: x.get("fold_idx", 0)):
            print(
                f"  {model:<10} fold={r.get('fold_idx')}: "
                f"acc={r['test_accuracy']:.4f} macro_f1={r['test_macro_f1']:.4f} "
                f"time_mae={r['test_time_mae']:.4f} loc_mae={r['test_location_mae']:.4f} "
                f"(stopped epoch {r.get('stopped_epoch')})"
            )


if __name__ == "__main__":
    main()
