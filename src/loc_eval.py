"""Choose the localization method on the training clips, then score it on test.

Selection uses ONLY out-of-fold predictions on the 507 real training clips
(end-to-end, i.e. at the predicted crash time). The test score of the chosen
method is the headline; other rows are shown for context and must not be used
to re-choose.
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch

from benchmark_metrics import spatial_similarity
from loc_model import GRID, decode_points, gaussian_maps

DEMO_BAR = 0.35      # fixed before any result: replace the demo marker only above this


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--runs", default="runs/loc")
    p.add_argument("--vlm", default="runs/vlm")
    p.add_argument("--demo-samples", default="demo_bundle/samples.json")
    p.add_argument("--out", default="loc_export")
    args = p.parse_args()

    meta = pd.read_csv(os.path.join(args.features_dir, "meta.csv"))
    xy = meta[["center_x", "center_y"]].to_numpy(np.float32)
    real = (meta["source"] == "real").to_numpy()
    bw = float((meta.loc[real, "x2"] - meta.loc[real, "x1"]).mean())
    bh = float((meta.loc[real, "y2"] - meta.loc[real, "y1"]).mean())
    train_rows = np.where(real & (meta["split"] == "train").to_numpy())[0]
    test_rows = np.where(real & (meta["split"] == "test").to_numpy())[0]

    def S(points, rows):
        return spatial_similarity(points, xy[rows], bw, bh)

    # heat-map variants: out-of-fold maps for train, fold-averaged maps for test
    heat = {}
    for variant in ("syn", "realonly"):
        files = sorted(glob.glob(os.path.join(args.runs, f"{variant}_fold*.npz")))
        if not files:
            continue
        oof = {k: {} for k in ("gt", "pred")}
        test_sum = {k: 0 for k in ("gt", "pred")}
        rows_t = None
        for f in files:
            z = np.load(f)
            rows_t = z["test_rows"]
            for k in ("gt", "pred"):
                for r, m in zip(z["val_rows"], z[f"val_{k}"]):
                    oof[k][int(r)] = m.astype(np.float32)
                test_sum[k] = test_sum[k] + z[f"test_{k}"].astype(np.float32)
        have = np.array(sorted(oof["pred"]))
        heat[variant] = {"folds": len(files), "oof_rows": have, "test_rows": rows_t,
                         "oof": {k: np.stack([oof[k][r] for r in have]) for k in oof},
                         "test": {k: test_sum[k] / len(files) for k in test_sum}}

    vlm = {}
    for f in glob.glob(os.path.join(args.vlm, "shard*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            vlm[(d["row"], d["kind"])] = d["point"]

    def vlm_points(rows, kind):
        return np.array([vlm.get((int(r), kind)) or (0.5, 0.5) for r in rows], dtype=np.float32)

    have_vlm = len(vlm) >= 0.98 * 2 * (len(train_rows) + len(test_rows))

    def decode(maps):
        t = torch.from_numpy(np.asarray(maps, dtype=np.float32))
        return decode_points(t / t.sum((1, 2), keepdim=True), bw, bh).numpy()

    def blend(maps, pts, w):
        g = gaussian_maps(torch.from_numpy(pts), bw, bh)
        g = g / g.sum((1, 2), keepdim=True)
        m = torch.from_numpy(np.asarray(maps, dtype=np.float32))
        return ((1 - w) * m / m.sum((1, 2), keepdim=True) + w * g).numpy()

    methods = {}          # name -> (train score pred-time, function(split, kind) -> (points, rows))
    for name, h in heat.items():
        def fn(split, kind, h=h):
            maps = h["oof"][kind] if split == "train" else h["test"][kind]
            return decode(maps), (h["oof_rows"] if split == "train" else h["test_rows"]), maps
        methods[f"heatmap-{name}"] = fn
    if have_vlm:
        methods["qwen3-vl"] = lambda split, kind: (
            vlm_points(train_rows if split == "train" else test_rows, kind),
            train_rows if split == "train" else test_rows, None)
        for name, h in heat.items():
            for w in (0.2, 0.35, 0.5, 0.65):
                def fn(split, kind, h=h, w=w):
                    rows = h["oof_rows"] if split == "train" else h["test_rows"]
                    maps = blend(h["oof"][kind] if split == "train" else h["test"][kind], vlm_points(rows, kind), w)
                    return decode(maps), rows, maps
                methods[f"blend-{name}+vlm(w={w})"] = fn
    if not methods:
        raise SystemExit("no predictions found")

    mean_point = xy[train_rows].mean(0)
    base = {"image centre": np.full((len(test_rows), 2), 0.5),
            "average training location": np.tile(mean_point, (len(test_rows), 1))}
    print(f"vision-language results available: {have_vlm} ({len(vlm)} windows)")
    for name, h in heat.items():
        print(f"heatmap-{name}: {h['folds']} of 5 folds")
    print("\nBaselines on test:")
    baseline = {n: S(pts, test_rows) for n, pts in base.items()}
    for n, v in baseline.items():
        print(f"  {n:28s} S={v:.3f}")

    table = []
    for name, fn in methods.items():
        row = {"method": name}
        for split in ("train", "test"):
            for kind in ("pred", "gt"):
                pts, rows, _ = fn(split, kind)
                row[f"{split}_{kind}"] = S(pts, rows)
        table.append(row)
    table.sort(key=lambda r: -r["train_pred"])
    chosen = table[0]["method"]
    print("\nmethod (sorted by TRAINING end-to-end score, the only selection rule)")
    print(f"{'method':34s}{'train e2e':>10s}{'train@true':>11s}{'TEST e2e':>10s}{'TEST@true':>11s}")
    for r in table:
        mark = "  <= chosen" if r["method"] == chosen else ""
        print(f"{r['method']:34s}{r['train_pred']:10.3f}{r['train_gt']:11.3f}{r['test_pred']:10.3f}{r['test_gt']:11.3f}{mark}")

    result = {"chosen": chosen, "test_end_to_end": table[0]["test_pred"], "test_at_true_time": table[0]["test_gt"],
              "baseline_centre": baseline["image centre"], "baseline_average_location": baseline["average training location"],
              "demo_bar": DEMO_BAR, "passes_demo_bar": bool(table[0]["test_pred"] >= DEMO_BAR),
              "mean_box": [bw, bh], "table": table}
    print(f"\nCHOSEN: {chosen} | test end-to-end S={result['test_end_to_end']:.3f} "
          f"(with true time {result['test_at_true_time']:.3f}) | demo bar {DEMO_BAR} -> "
          f"{'PASSES' if result['passes_demo_bar'] else 'does NOT pass'}")

    os.makedirs(args.out, exist_ok=True)
    json.dump(result, open(os.path.join(args.out, "loc_results.json"), "w"), indent=1)

    # attach the chosen method's output and the labelled boxes to the demo clips
    if os.path.exists(args.demo_samples):
        samples = json.load(open(args.demo_samples))
        pts, rows, maps = methods[chosen]("test", "pred")
        pos = {int(r): i for i, r in enumerate(rows)}
        lookup = {v: i for i, v in enumerate(meta["video"])}
        for s in samples:
            r = lookup[s["source_video"]]
            s["true_box"] = [float(meta.at[r, c]) for c in ("x1", "y1", "x2", "y2")]
            if r in pos:
                s["impact"] = {"point": [float(v) for v in pts[pos[r]]]}
                if maps is not None:
                    m = torch.from_numpy(np.asarray(maps[pos[r]], dtype=np.float32))
                    m = m.reshape(GRID // 2, 2, GRID // 2, 2).sum((1, 3))
                    s["impact"]["heat"] = np.round((m / m.max()).numpy(), 3).tolist()
        json.dump(samples, open(os.path.join(args.out, "samples.json"), "w"))
        shutil.copy(os.path.join(args.out, "samples.json"), os.path.join(args.out, "samples_backup.json"))
    print("LOC_EVAL_COMPLETE")


if __name__ == "__main__":
    main()
