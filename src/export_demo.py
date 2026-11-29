"""Train the demo model on cached DINOv2-base features and pack everything the
local demo needs: the 5 fold heads, their measured test metrics, and a set of
test clips with predictions.

The sample clips are drawn at random (fixed seed), the same number per true
class, so the demo shows failures as well as successes.
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from benchmark_metrics import spatial_similarity, time_similarity
from cached_experiments import SeqHead, fit_stats, run_one
from dataset import COLLISION_TYPES, _kfold_indices
from demo_core import ensemble_predict, load_heads

SIGMAS = (0.5, 1.0, 2.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--backbone", default="dinov2")
    p.add_argument("--video-root", default="ACCIDENT/dataset")
    p.add_argument("--out", default="demo_bundle")
    p.add_argument("--per-class", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--n-folds", type=int, default=5)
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
    ys = np.array([COLLISION_TYPES.index(t) for t in meta["type"]])
    T = {
        "y": torch.tensor(ys, device=dev),
        "loc": torch.tensor(meta[["center_x", "center_y"]].to_numpy(np.float32), device=dev),
        "gt_frac": torch.tensor(np.clip(t_sec_np / dur_np, 0, 1), device=dev),
        "fracs": torch.tensor(fracs_np, device=dev),
        "dur": torch.tensor(dur_np, device=dev),
        "t_sec": torch.tensor(t_sec_np, device=dev),
        "bw": bw, "bh": bh,
    }
    real_train = np.where(real & (meta["split"] == "train"))[0]
    test_np = np.where(real & (meta["split"] == "test"))[0]
    real_test = torch.tensor(test_np, device=dev)
    synth = torch.tensor(np.where(meta["source"] == "synthetic")[0], device=dev)

    X = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(fd, f"{args.backbone}_full.npy")))).to(dev)
    dim = X.shape[-1]
    hp = dict(lr=5e-4, wd=1e-2, bs=64, epochs=2 if args.quick else 40, patience=8)

    os.makedirs(os.path.join(args.out, "videos"), exist_ok=True)
    states, mus, sds, fold_acc = [], [], [], []
    for fold in range(args.n_folds):
        fit_pos, val_pos = _kfold_indices(len(real_train), args.n_folds, fold, 42)
        fit_idx = torch.cat([torch.tensor(real_train[fit_pos], device=dev), synth])
        val_idx = torch.tensor(real_train[val_pos], device=dev)
        mu, sd = fit_stats(lambda ix: X[ix], fit_idx)
        get_input = lambda ix, mu=mu, sd=sd: (X[ix].float() - mu) / sd
        torch.manual_seed(fold)
        model = SeqHead(dim, args.hidden, True, 0.3).to(dev)
        res = run_one(get_input, True, model, fit_idx, val_idx, real_test, T, hp, seed=fold)
        print(f"fold {fold}: test acc={res['acc']:.3f} macro_f1={res['macro_f1']:.3f} T1={res['T1.0']:.3f}", flush=True)
        states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        mus.append(mu.cpu())
        sds.append(sd.cpu())
        fold_acc.append(res["acc"])

    heads_path = os.path.join(args.out, "heads.pt")
    torch.save({"states": states, "mu": mus, "sd": sds, "dim": int(dim), "hidden": args.hidden}, heads_path)

    # score the 5-model ensemble exactly the way the local demo will run it
    heads = load_heads(heads_path, dev)
    chunks = []
    for i in range(0, len(test_np), 256):
        ix = real_test[i:i + 256]
        chunks.append(ensemble_predict(heads, X[ix].float(), T["fracs"][ix]))
    out = {k: torch.cat([c[k] for c in chunks]).cpu().numpy() for k in chunks[0]}
    y = ys[test_np]
    pred = out["probs"].argmax(1)
    t_pred = out["time_frac"] * dur_np[test_np]
    metrics = {
        "n_test": int(len(test_np)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(5)), zero_division=0)),
        "fold_accuracy_mean": float(np.mean(fold_acc)),
        "majority_accuracy": float(np.mean(y == np.bincount(ys[real_train], minlength=5).argmax())),
        "time_score": {str(s): time_similarity(t_pred, t_sec_np[test_np], s) for s in SIGMAS},
        "time_score_midpoint": {str(s): time_similarity(dur_np[test_np] / 2, t_sec_np[test_np], s) for s in SIGMAS},
        "location_score": spatial_similarity(out["loc"], meta.loc[test_np, ["center_x", "center_y"]].to_numpy(), bw, bh),
        "location_score_center": spatial_similarity(np.full((len(test_np), 2), 0.5),
                                                    meta.loc[test_np, ["center_x", "center_y"]].to_numpy(), bw, bh),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(5))).tolist(),
        "classes": COLLISION_TYPES,
    }
    print("ENSEMBLE:", json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=1))

    rng = np.random.RandomState(args.seed)
    samples = []
    for c, name in enumerate(COLLISION_TYPES):
        pool = np.where(y == c)[0]
        for j in rng.choice(pool, size=min(args.per_class, len(pool)), replace=False):
            row = meta.iloc[test_np[j]]
            fname = f"clip_{len(samples):02d}.mp4"
            shutil.copy(os.path.join(args.video_root, row["video"]), os.path.join(args.out, "videos", fname))
            samples.append({
                "file": fname, "source_video": row["video"], "true_type": name,
                "true_time": float(row["accident_time"]), "duration": float(row["duration"]),
                "true_loc": [float(row["center_x"]), float(row["center_y"])],
                "prediction": {
                    "probs": out["probs"][j].tolist(), "frame_p": out["frame_p"][j].tolist(),
                    "time_frac": float(out["time_frac"][j]), "loc": out["loc"][j].tolist(),
                    "fracs": fracs_np[test_np[j]].tolist(),
                },
            })
    with open(os.path.join(args.out, "samples.json"), "w") as f:
        json.dump(samples, f)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print(f"bundle written to {args.out}: {len(samples)} sample clips")


if __name__ == "__main__":
    main()
