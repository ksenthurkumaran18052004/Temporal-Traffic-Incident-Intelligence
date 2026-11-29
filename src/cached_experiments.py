"""Experiment grid on cached frozen features (see extract_features.py).

Per (backbone x training data x input x head) it runs 5-fold CV on the real
train split (same folds as the fine-tuning runs) and scores each fold's
best-val model on the official real test split.

Rows marked oracle=True use ground-truth time or location as INPUT and are
upper-bound diagnostics only, not valid models.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from benchmark_metrics import spatial_similarity, time_similarity
from dataset import COLLISION_TYPES, TYPE_TO_IDX, _kfold_indices
from losses import compute_class_weights

SIGMAS = (0.5, 1.0, 2.0)
TARGET_S = 0.04  # width of the Gaussian frame target, as a fraction of the clip

# (input kind, head, pooling, oracle)
CONFIGS = [
    ("full", "linear", "mean", False),
    ("full", "gru_attn", "seq", False),
    ("full", "loc_attn", "seq", False),
    ("full", "linear_reg", "mean", False),
    ("full", "linear", "oracle_time", True),
    ("crop", "linear", "mean", True),
    ("crop", "linear", "oracle_time", True),
]


class LinearHead(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(dim, 5)
        self.time = nn.Linear(dim, 1)
        self.loc = nn.Linear(dim, 2)

    def forward(self, pooled):
        z = self.drop(pooled)
        return {"type_logits": self.cls_head(z), "time": torch.sigmoid(self.time(z)).squeeze(-1),
                "loc": torch.sigmoid(self.loc(z))}


class SeqHead(nn.Module):
    """proj -> BiGRU -> per-frame score -> softmax pooling.

    loc_supervised=False: the score is an unsupervised attention weight.
    loc_supervised=True: the score is trained to peak on the accident frame
    (KL to a Gaussian around the true time), and time is read from it.
    """

    def __init__(self, dim, hidden, loc_supervised, dropout):
        super().__init__()
        self.loc_supervised = loc_supervised
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        h2 = 2 * hidden
        self.score = nn.Linear(h2, 1)
        out_dim = 2 * h2 if loc_supervised else h2
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(out_dim, 5)
        self.time = nn.Linear(out_dim, 1)
        self.loc = nn.Linear(out_dim, 2)

    def forward(self, x):
        h, _ = self.gru(self.proj(x))
        logits = self.score(h).squeeze(-1)
        pooled = torch.einsum("bt,btd->bd", torch.softmax(logits, dim=1), h)
        if self.loc_supervised:
            pooled = torch.cat([pooled, h.mean(1)], dim=1)
        z = self.drop(pooled)
        return {"type_logits": self.cls_head(z), "time": torch.sigmoid(self.time(z)).squeeze(-1),
                "loc": torch.sigmoid(self.loc(z)), "frame_logits": logits}


def gaussian_target(fracs, gt):
    w = torch.exp(-(fracs - gt[:, None]) ** 2 / (2 * TARGET_S ** 2))
    return w / w.sum(1, keepdim=True).clamp_min(1e-8)


def predicted_time_frac(out, fracs, loc_supervised):
    if not loc_supervised:
        return out["time"]
    p = torch.softmax(out["frame_logits"], dim=1)
    a = p.argmax(1)
    pos = torch.arange(p.shape[1], device=p.device)[None]
    w = p * ((pos - a[:, None]).abs() <= 3)
    w = w / w.sum(1, keepdim=True).clamp_min(1e-8)
    return (w * fracs).sum(1)


def pool_all(X, mode, fracs_t, gt_frac_t):
    """[N,T,D] fp16 -> [N,D] float32, mean or ground-truth-time-weighted."""
    out = torch.empty(X.shape[0], X.shape[2], device=X.device)
    for i in range(0, X.shape[0], 256):
        x = X[i:i + 256].float()
        if mode == "mean":
            out[i:i + 256] = x.mean(1)
        else:
            w = gaussian_target(fracs_t[i:i + 256], gt_frac_t[i:i + 256])
            out[i:i + 256] = (w[..., None] * x).sum(1)
    return out


def fit_stats(get_rows, fit_idx):
    """Per-dimension mean/std from training rows only (chunked)."""
    s, ss, n = 0.0, 0.0, 0
    for i in range(0, len(fit_idx), 128):
        x = get_rows(fit_idx[i:i + 128]).float()
        x = x.reshape(-1, x.shape[-1])
        s = s + x.sum(0)
        ss = ss + (x ** 2).sum(0)
        n += x.shape[0]
    mu = s / n
    sd = (ss / n - mu ** 2).clamp_min(1e-8).sqrt()
    return mu, sd


@torch.no_grad()
def predict(model, get_input, idx, fracs_t, loc_supervised):
    model.eval()
    logits, tfrac, loc = [], [], []
    for i in range(0, len(idx), 256):
        b = idx[i:i + 256]
        out = model(get_input(b))
        logits.append(out["type_logits"])
        tfrac.append(predicted_time_frac(out, fracs_t[b], loc_supervised))
        loc.append(out["loc"])
    return torch.cat(logits), torch.cat(tfrac), torch.cat(loc)


def run_one(get_input, loc_supervised, model, fit_idx, val_idx, test_idx, T, hp, seed):
    torch.manual_seed(seed)
    dev = T["y"].device
    cw = compute_class_weights(np.bincount(T["y"][fit_idx].cpu().numpy(), minlength=5).tolist()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    best_loss, best_state, bad, ep_run = float("inf"), None, 0, 0

    for ep in range(hp["epochs"]):
        model.train()
        perm = fit_idx[torch.randperm(len(fit_idx), device=dev)]
        for s in range(0, len(perm), hp["bs"]):
            b = perm[s:s + hp["bs"]]
            out = model(get_input(b))
            loss = F.cross_entropy(out["type_logits"], T["y"][b], weight=cw)
            loss = loss + F.smooth_l1_loss(out["loc"], T["loc"][b])
            if loc_supervised:
                logp = F.log_softmax(out["frame_logits"], dim=1)
                loss = loss + 0.5 * -(gaussian_target(T["fracs"][b], T["gt_frac"][b]) * logp).sum(1).mean()
            else:
                loss = loss + F.smooth_l1_loss(out["time"], T["gt_frac"][b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = torch.cat([model(get_input(val_idx[i:i + 256]))["type_logits"]
                                    for i in range(0, len(val_idx), 256)])
            val_loss = F.cross_entropy(val_logits, T["y"][val_idx], weight=cw).item()
        ep_run = ep + 1
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break

    model.load_state_dict(best_state)
    logits, tfrac, loc = predict(model, get_input, test_idx, T["fracs"], loc_supervised)
    y_true = T["y"][test_idx].cpu().numpy()
    y_pred = logits.argmax(1).cpu().numpy()
    dur = T["dur"][test_idx].cpu().numpy()
    res = {
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=list(range(5)), zero_division=0),
        "epochs": ep_run,
        "S": spatial_similarity(loc.cpu().numpy(), T["loc"][test_idx].cpu().numpy(), T["bw"], T["bh"]),
    }
    for sg in SIGMAS:
        res[f"T{sg}"] = time_similarity(tfrac.cpu().numpy() * dur, T["t_sec"][test_idx].cpu().numpy(), sg)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--backbones", nargs="+", default=["resnet18", "dinov2", "siglip2"])
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--out", default="runs/cached_results")
    p.add_argument("--quick", action="store_true", help="smoke test: 1 fold, 2 epochs")
    p.add_argument("--deployable-only", action="store_true",
                   help="full-frame inputs only, skip the oracle rows (and the crop features)")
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

    # sanity check of the metric implementation against the paper's naive baselines
    maj = np.bincount(T["y"][torch.tensor(real_train, device=dev)].cpu().numpy(), minlength=5).argmax()
    print("NAIVE baselines (paper: majority 0.335, midpoint 0.107/0.190/0.295, centre 0.250):")
    for name, ids in (("real test", real_test.cpu().numpy()), ("all real", np.where(real)[0])):
        ys = T["y"][torch.tensor(ids, device=dev)].cpu().numpy()
        print(f"  {name:9s} majority acc {np.mean(ys == maj):.3f} | midpoint T "
              + " / ".join(f"{time_similarity(dur_np[ids] / 2, t_sec_np[ids], s):.3f}" for s in SIGMAS)
              + f" | centre S {spatial_similarity(np.full((len(ids), 2), 0.5), meta.loc[ids, ['center_x', 'center_y']].to_numpy(), bw, bh):.3f}",
              flush=True)

    hp_lin = dict(lr=1e-3, wd=1e-2, bs=64, epochs=80, patience=10)
    hp_seq = dict(lr=5e-4, wd=1e-2, bs=64, epochs=40, patience=8)
    n_folds = 1 if args.quick else args.n_folds
    if args.quick:
        hp_lin["epochs"] = hp_seq["epochs"] = 2

    rows = []
    t0 = time.time()
    kinds = ("full",) if args.deployable_only else ("full", "crop")
    configs = [c for c in CONFIGS if c[0] in kinds and not (args.deployable_only and c[3])]
    for backbone in args.backbones:
        names = backbone.split("+")  # "dinov2+siglip2" = concatenate those backbones' features
        missing = sorted({n for n in names for k in kinds
                          if not os.path.exists(os.path.join(fd, f"{n}_{k}.npy"))})
        if missing:
            print(f"[skip] {backbone}: no features for {missing}", flush=True)
            continue
        feats = {k: torch.cat([torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(fd, f"{n}_{k}.npy"))))
                               for n in names], dim=-1).to(dev) for k in kinds}
        dim = feats["full"].shape[-1]
        needed = {(c[0], c[2]) for c in configs if c[1].startswith("linear")}
        pooled = {key: pool_all(feats[key[0]], key[1], T["fracs"], T["gt_frac"]) for key in needed}

        for fold in range(n_folds):
            fit_pos, val_pos = _kfold_indices(len(real_train), args.n_folds, fold, 42)
            fit_real = torch.tensor(real_train[fit_pos], device=dev)
            val_idx = torch.tensor(real_train[val_pos], device=dev)

            for data_name, fit_idx in (("real", fit_real), ("real+syn", torch.cat([fit_real, synth]))):
                for kind, head, pool, oracle in configs:
                    if head.startswith("linear"):
                        X = pooled[(kind, pool)]
                        mu, sd = fit_stats(lambda ix: X[ix][:, None, :], fit_idx)
                        mu, sd = mu.view(-1), sd.view(-1)
                        get_input = lambda ix, X=X, mu=mu, sd=sd: (X[ix] - mu) / sd
                        reg = head == "linear_reg"
                        model = LinearHead(dim, 0.5 if reg else 0.3)
                        hp, sup = (dict(hp_lin, wd=1e-1) if reg else hp_lin), False
                    else:
                        X = feats[kind]
                        mu, sd = fit_stats(lambda ix, X=X: X[ix], fit_idx)
                        get_input = lambda ix, X=X, mu=mu, sd=sd: (X[ix].float() - mu) / sd
                        sup = head == "loc_attn"
                        model, hp = SeqHead(dim, args.hidden, sup, 0.3), hp_seq
                    res = run_one(get_input, sup, model.to(dev), fit_idx, val_idx, real_test, T, hp, seed=fold)
                    res.update(backbone=backbone, data=data_name, input=kind, head=head, pool=pool,
                               oracle=oracle, fold=fold)
                    rows.append(res)
                    print(f"[{(time.time() - t0) / 60:5.1f} min] {backbone:8s} {data_name:8s} {kind:4s} "
                          f"{head:8s} {pool:11s} fold{fold} acc={res['acc']:.3f} f1={res['macro_f1']:.3f} "
                          f"T1={res['T1.0']:.3f} S={res['S']:.3f} ep={res['epochs']}", flush=True)
        del feats, pooled
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out + ".csv", index=False)
    keys = ["backbone", "data", "input", "head", "pool", "oracle"]
    agg = df.groupby(keys)[["acc", "macro_f1", "T0.5", "T1.0", "T2.0", "S"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.sort_values("acc_mean", ascending=False).round(3)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 50):
        print("\n=== mean/std over folds, sorted by accuracy (oracle=True rows are upper bounds) ===")
        print(agg)
    agg.to_csv(args.out + "_summary.csv")


if __name__ == "__main__":
    main()
