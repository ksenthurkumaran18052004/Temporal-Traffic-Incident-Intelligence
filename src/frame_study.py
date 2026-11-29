"""Effect of the number of sampled frames (proposal item), on cached features.

The cached features hold 64 evenly spaced frames per clip. Sub-sampling every
(64/n)-th frame gives an evenly spaced n-frame clip, so we can compare the
frame-averaging baseline against the BiGRU temporal head at n = 4..64 without
decoding any video again.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from benchmark_metrics import time_similarity  # noqa: F401  (kept for parity with cached_experiments)
from cached_experiments import LinearHead, SeqHead, fit_stats, pool_all, run_one
from dataset import TYPE_TO_IDX, _kfold_indices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--backbones", nargs="+", default=["resnet18", "dinov2l"])
    p.add_argument("--counts", nargs="+", type=int, default=[4, 8, 16, 32, 64])
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--out", default="runs/frame_study")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fd = args.features_dir
    meta = pd.read_csv(os.path.join(fd, "meta.csv"))
    fracs_np = np.load(os.path.join(fd, "fracs.npy"))
    dur_np = meta["duration"].clip(lower=1e-3).to_numpy(np.float32)
    t_sec_np = meta["accident_time"].to_numpy(np.float32)
    real = meta["source"] == "real"
    bw = float((meta.loc[real, "x2"] - meta.loc[real, "x1"]).mean())
    bh = float((meta.loc[real, "y2"] - meta.loc[real, "y1"]).mean())
    T = {
        "y": torch.tensor([TYPE_TO_IDX[t] for t in meta["type"]], device=dev),
        "loc": torch.tensor(meta[["center_x", "center_y"]].to_numpy(np.float32), device=dev),
        "gt_frac": torch.tensor(np.clip(t_sec_np / dur_np, 0, 1), device=dev),
        "fracs": torch.tensor(fracs_np, device=dev),
        "dur": torch.tensor(dur_np, device=dev),
        "t_sec": torch.tensor(t_sec_np, device=dev),
        "bw": bw, "bh": bh,
    }
    real_train = np.where(real & (meta["split"] == "train"))[0]
    real_test = torch.tensor(np.where(real & (meta["split"] == "test"))[0], device=dev)
    synth = torch.tensor(np.where(meta["source"] == "synthetic")[0], device=dev)

    hp_lin = dict(lr=1e-3, wd=1e-2, bs=64, epochs=80, patience=10)
    hp_seq = dict(lr=5e-4, wd=1e-2, bs=64, epochs=40, patience=8)
    n_folds = 1 if args.quick else args.n_folds
    if args.quick:
        hp_lin["epochs"] = hp_seq["epochs"] = 2

    rows, t0 = [], time.time()
    for backbone in args.backbones:
        path = os.path.join(fd, f"{backbone}_full.npy")
        if not os.path.exists(path):
            print(f"[skip] no features for {backbone}", flush=True)
            continue
        full = torch.from_numpy(np.ascontiguousarray(np.load(path))).to(dev)
        total = full.shape[1]
        for n in args.counts:
            if n > total or total % n:
                print(f"[skip] {n} frames does not divide {total}", flush=True)
                continue
            idx = torch.arange(0, total, total // n, device=dev)
            X = full[:, idx].contiguous()
            T_n = dict(T, fracs=T["fracs"][:, idx])
            dim = X.shape[-1]
            pooled = pool_all(X, "mean", T_n["fracs"], T_n["gt_frac"])

            for fold in range(n_folds):
                fit_pos, val_pos = _kfold_indices(len(real_train), args.n_folds, fold, 42)
                fit_real = torch.tensor(real_train[fit_pos], device=dev)
                val_idx = torch.tensor(real_train[val_pos], device=dev)
                for data_name, fit_idx in (("real", fit_real), ("real+syn", torch.cat([fit_real, synth]))):
                    for head in ("mean_linear", "bigru"):
                        if head == "mean_linear":
                            mu, sd = fit_stats(lambda ix: pooled[ix][:, None, :], fit_idx)
                            get_input = lambda ix, mu=mu, sd=sd: (pooled[ix] - mu) / sd
                            model, hp = LinearHead(dim, 0.3), hp_lin
                        else:
                            mu, sd = fit_stats(lambda ix: X[ix], fit_idx)
                            get_input = lambda ix, mu=mu, sd=sd: (X[ix].float() - mu) / sd
                            model, hp = SeqHead(dim, args.hidden, False, 0.3), hp_seq
                        res = run_one(get_input, False, model.to(dev), fit_idx, val_idx, real_test, T_n, hp, seed=fold)
                        res.update(backbone=backbone, frames=n, head=head, data=data_name, fold=fold)
                        rows.append(res)
                        print(f"[{(time.time() - t0) / 60:5.1f} min] {backbone:9s} n={n:2d} {head:11s} {data_name:8s} "
                              f"fold{fold} acc={res['acc']:.3f} f1={res['macro_f1']:.3f} "
                              f"T1={res['T1.0']:.3f} S={res['S']:.3f}", flush=True)
        del full
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out + "_runs.csv", index=False)
    agg = df.groupby(["backbone", "data", "head", "frames"])[["acc", "macro_f1", "T1.0", "S"]].agg(["mean", "std"]).round(3)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print("\n=== mean/std over folds ===")
        print(agg)
    agg.to_csv(args.out + "_summary.csv")


if __name__ == "__main__":
    main()
