"""Classifiers on video-model features (see extract_video_windows.py).

A feature spec is "+"-joined tokens:
  static:<name>   mean over the 64 sampled frames of <name>_full.npy
  video:<file>    a per-clip vector file such as videomae_w2_frame.npy
Specs using a w2/w5 window or a crop use ground-truth time/location (ORACLE).

Reports per spec x training data x head: accuracy, macro F1, the same after
prior correction to the real class mix, and per-class recall.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import recall_score

from cached_experiments import LinearHead
from dataset import COLLISION_TYPES, _kfold_indices
from diagnostics import fit_model, metrics, predict_probs, print_cm, softmax_np
from losses import compute_class_weights

DEFAULT_SPECS = [
    "video:videomae_clip_frame",
    "video:xclip_clip_frame",
    "video:videomae_w2_frame",
    "video:videomae_w5_frame",
    "video:xclip_w2_frame",
    "video:xclip_w5_frame",
    "video:videomae_w2_crop",
    "video:xclip_w2_crop",
    "static:dinov2l",
    "static:dinov2l+video:videomae_clip_frame",
    "static:dinov2l+video:videomae_clip_frame+video:xclip_clip_frame",
    "static:dinov2l+video:videomae_w2_frame",
    "static:dinov2l+video:videomae_w2_crop",
]


class MLPHead(nn.Module):
    def __init__(self, dim, hidden=512, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.cls_head = nn.Linear(hidden, 5)
        self.time = nn.Linear(hidden, 1)
        self.loc = nn.Linear(hidden, 2)

    def forward(self, x):
        z = self.net(x)
        return {"type_logits": self.cls_head(z), "time": torch.sigmoid(self.time(z)).squeeze(-1),
                "loc": torch.sigmoid(self.loc(z))}


def is_oracle(spec):
    return any(tok in spec for tok in ("_w2_", "_w5_", "_crop"))


def load_spec(fd, spec, dev):
    parts = []
    for tok in spec.split("+"):
        kind, name = tok.split(":", 1)
        if kind == "static":
            arr = np.load(os.path.join(fd, f"{name}_full.npy"), mmap_mode="r")
            out = np.empty((arr.shape[0], arr.shape[2]), np.float32)
            for i in range(0, arr.shape[0], 256):
                out[i:i + 256] = np.asarray(arr[i:i + 256], dtype=np.float32).mean(1)
            parts.append(out)
        else:
            parts.append(np.load(os.path.join(fd, f"{name}.npy")).astype(np.float32))
    return torch.from_numpy(np.concatenate(parts, axis=1)).to(dev)


def spec_files(spec):
    return [f"{tok.split(':', 1)[1]}_full.npy" if tok.startswith("static:") else f"{tok.split(':', 1)[1]}.npy"
            for tok in spec.split("+")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--specs", nargs="+", default=DEFAULT_SPECS)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--out", default="runs/video_probe")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fd = args.features_dir
    meta = pd.read_csv(os.path.join(fd, "meta.csv"))
    real = (meta["source"] == "real").to_numpy()
    ys = np.array([COLLISION_TYPES.index(t) for t in meta["type"]])
    D = {
        "y": torch.tensor(ys, device=dev),
        "loc": torch.tensor(meta[["center_x", "center_y"]].to_numpy(np.float32), device=dev),
        "gt_frac": torch.tensor(np.clip(meta["accident_time"] / meta["duration"].clip(lower=1e-3), 0, 1)
                                .to_numpy(np.float32), device=dev),
    }
    real_train = np.where(real & (meta["split"] == "train").to_numpy())[0]
    real_test_np = np.where(real & (meta["split"] == "test").to_numpy())[0]
    real_test = torch.tensor(real_test_np, device=dev)
    synth = torch.tensor(np.where(~real)[0], device=dev)
    y_test = ys[real_test_np]
    real_prior = np.bincount(ys[real_train], minlength=5) / len(real_train)

    hp_lin = dict(lr=1e-3, wd=1e-2, bs=64, epochs=80, patience=10)
    hp_mlp = dict(lr=5e-4, wd=1e-2, bs=64, epochs=60, patience=10)
    n_folds = 1 if args.quick else args.n_folds
    if args.quick:
        hp_lin["epochs"] = hp_mlp["epochs"] = 2

    rows, store = [], {}
    t0 = time.time()
    for spec in args.specs:
        missing = [f for f in spec_files(spec) if not os.path.exists(os.path.join(fd, f))]
        if missing:
            print(f"[skip] {spec}: missing {missing}", flush=True)
            continue
        X = load_spec(fd, spec, dev)
        dim = X.shape[1]
        tag = spec + ("  [ORACLE]" if is_oracle(spec) else "")

        for fold in range(n_folds):
            fit_pos, val_pos = _kfold_indices(len(real_train), args.n_folds, fold, 42)
            fit_real = torch.tensor(real_train[fit_pos], device=dev)
            val_idx = torch.tensor(real_train[val_pos], device=dev)
            for data_name, fit_idx in (("real", fit_real), ("real+syn", torch.cat([fit_real, synth]))):
                mu = X[fit_idx].mean(0)
                sd = X[fit_idx].std(0).clamp_min(1e-6)
                get_input = lambda ix, mu=mu, sd=sd: (X[ix] - mu) / sd
                cw = compute_class_weights(np.bincount(ys[fit_idx.cpu().numpy()], minlength=5).tolist()).to(dev)
                w_all = cw[D["y"]]
                eff = torch.bincount(D["y"][fit_idx], weights=w_all[fit_idx], minlength=5)
                eff_prior = (eff / eff.sum()).cpu().numpy()

                for head, make, hp in (("linear", lambda: LinearHead(dim, 0.3), hp_lin),
                                       ("mlp", lambda: MLPHead(dim), hp_mlp)):
                    model = make().to(dev)
                    ep = fit_model(model, get_input, fit_idx, val_idx, w_all, cw, D, hp, seed=fold)
                    probs = predict_probs(model, get_input, real_test)
                    pc = softmax_np(np.log(probs + 1e-12) + np.log(real_prior + 1e-9) - np.log(eff_prior + 1e-9))
                    (acc, f1), (pc_acc, pc_f1) = metrics(y_test, probs), metrics(y_test, pc)
                    rec = recall_score(y_test, probs.argmax(1), labels=list(range(5)), average=None, zero_division=0)
                    rows.append(dict(spec=tag, data=data_name, head=head, fold=fold, epochs=ep, acc=acc, f1=f1,
                                     pc_acc=pc_acc, pc_f1=pc_f1, **{f"rec_{c}": r for c, r in zip(COLLISION_TYPES, rec)}))
                    store.setdefault((tag, data_name, head), []).append(probs)
                    print(f"[{(time.time() - t0) / 60:5.1f} min] {tag[:62]:62s} {data_name:8s} {head:6s} fold{fold} "
                          f"acc={acc:.3f} f1={f1:.3f} rec={np.round(rec, 2).tolist()}", flush=True)
        del X
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out + "_runs.csv", index=False)
    rec_cols = [f"rec_{c}" for c in COLLISION_TYPES]
    agg = df.groupby(["spec", "data", "head"])[["acc", "f1", "pc_acc", *rec_cols]].mean().round(3)
    with pd.option_context("display.width", 300, "display.max_rows", 500, "display.max_colwidth", 80):
        print("\n=== mean over folds, sorted by accuracy (recall columns = per-class recall, raw) ===")
        print(agg.sort_values("acc", ascending=False))

    best = max(store, key=lambda k: metrics(y_test, np.mean(store[k], axis=0))[0])
    print_cm(y_test, np.mean(store[best], axis=0), f"best fold-ensemble by accuracy: {' | '.join(best)}")


if __name__ == "__main__":
    main()
