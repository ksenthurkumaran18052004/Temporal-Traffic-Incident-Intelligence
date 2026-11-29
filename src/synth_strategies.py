"""Ways of using the synthetic clips without the real-vs-synthetic shortcut.

Strategies (all with an MLP head on cached features, 5-fold CV on real train,
scored on the real test set; deployable features only):
  real          real clips only
  syn_all       real + every synthetic clip (the shortcut baseline)
  syn_matched1  real + synthetic subsampled to the real class mix, 1x real size
  syn_matched3  same, 3x real size
  two_stage     train on real + all synthetic, then fine-tune on real only
  dann          real + all synthetic with a gradient-reversal domain head so the
                features cannot tell real from synthetic

Every model is scored raw and with a prior correction to the real class mix.
"""
import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import recall_score

from dataset import COLLISION_TYPES, _kfold_indices
from diagnostics import fit_model, metrics, predict_probs, print_cm, softmax_np
from losses import compute_class_weights
from video_probe import MLPHead, load_spec, spec_files

DEFAULT_SPECS = [
    "static:dinov2l+video:videomae_clip_frame+video:xclip_clip_frame",
    "video:videomae_clip_frame+video:xclip_clip_frame",
    "static:dinov2l+video:videomae_clip_frame",
]
STRATEGIES = ["real", "syn_all", "syn_matched1", "syn_matched3", "two_stage", "dann"]


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class DANNHead(nn.Module):
    def __init__(self, dim, hidden=512, dropout=0.5):
        super().__init__()
        self.trunk = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.cls_head = nn.Linear(hidden, 5)
        self.dom_head = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, x, lam=None):
        z = self.trunk(x)
        out = {"type_logits": self.cls_head(z)}
        if lam is not None:
            out["dom_logits"] = self.dom_head(GradReverse.apply(z, lam))
        return out


def matched_synth(ys, fit_real, synth, ratio, rng):
    """Synthetic indices whose class mix equals the real fit set's mix."""
    p = np.bincount(ys[fit_real], minlength=5) / len(fit_real)
    total = int(round(len(fit_real) * ratio))
    chosen = []
    for c in range(5):
        pool = synth[ys[synth] == c]
        need = int(round(total * p[c]))
        if len(pool) and need:
            chosen.append(rng.choice(pool, size=need, replace=need > len(pool)))
    return np.concatenate(chosen)


def fit_dann(model, get_input, fit_idx, val_idx, w_all, cw, D, hp, seed):
    torch.manual_seed(seed)
    dev = D["y"].device
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    dom = D["is_syn"].long()
    dcount = torch.bincount(dom[fit_idx], minlength=2).float().clamp_min(1)
    dw = dcount.sum() / (2 * dcount)
    best_loss, best_state, bad, ep_run = float("inf"), None, 0, 0
    for ep in range(hp["epochs"]):
        lam = float(2.0 / (1.0 + np.exp(-10.0 * ep / max(hp["epochs"] - 1, 1))) - 1.0)
        model.train()
        perm = fit_idx[torch.randperm(len(fit_idx), device=dev)]
        for s in range(0, len(perm), hp["bs"]):
            b = perm[s:s + hp["bs"]]
            out = model(get_input(b), lam=lam)
            ce = F.cross_entropy(out["type_logits"], D["y"][b], reduction="none")
            loss = (ce * w_all[b]).sum() / w_all[b].sum() + F.cross_entropy(out["dom_logits"], dom[b], weight=dw)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = torch.cat([model(get_input(val_idx[i:i + 256]))["type_logits"]
                                    for i in range(0, len(val_idx), 256)])
            val_loss = F.cross_entropy(val_logits, D["y"][val_idx], weight=cw).item()
        ep_run = ep + 1
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= hp["patience"] and ep > hp["epochs"] // 3:
                break
    model.load_state_dict(best_state)
    return ep_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--specs", nargs="+", default=DEFAULT_SPECS)
    p.add_argument("--strategies", nargs="+", default=STRATEGIES)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--out", default="runs/synth_strategies")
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
        "is_syn": torch.tensor(~real, device=dev),
    }
    real_train = np.where(real & (meta["split"] == "train").to_numpy())[0]
    real_test_np = np.where(real & (meta["split"] == "test").to_numpy())[0]
    real_test = torch.tensor(real_test_np, device=dev)
    synth_np = np.where(~real)[0]
    synth = torch.tensor(synth_np, device=dev)
    y_test = ys[real_test_np]
    real_prior = np.bincount(ys[real_train], minlength=5) / len(real_train)

    hp = dict(lr=5e-4, wd=1e-2, bs=64, epochs=60, patience=10)
    hp_dann = dict(lr=5e-4, wd=1e-2, bs=64, epochs=60, patience=15)
    hp_ft = dict(lr=1e-4, wd=1e-2, bs=64, epochs=30, patience=8)
    n_folds = 1 if args.quick else args.n_folds
    if args.quick:
        for h in (hp, hp_dann, hp_ft):
            h["epochs"] = 2

    rows, store = [], {}
    t0 = time.time()
    for spec in args.specs:
        missing = [f for f in spec_files(spec) if not os.path.exists(os.path.join(fd, f))]
        if missing:
            print(f"[skip] {spec}: missing {missing}", flush=True)
            continue
        X = load_spec(fd, spec, dev)
        dim = X.shape[1]
        for fold in range(n_folds):
            fit_pos, val_pos = _kfold_indices(len(real_train), args.n_folds, fold, 42)
            fit_real_np = real_train[fit_pos]
            fit_real = torch.tensor(fit_real_np, device=dev)
            val_idx = torch.tensor(real_train[val_pos], device=dev)
            rng = np.random.RandomState(100 + fold)

            for strat in args.strategies:
                if strat == "real":
                    fit_idx = fit_real
                elif strat in ("syn_all", "two_stage", "dann"):
                    fit_idx = torch.cat([fit_real, synth])
                else:
                    ratio = float(strat.replace("syn_matched", ""))
                    fit_idx = torch.cat([fit_real, torch.tensor(
                        matched_synth(ys, fit_real_np, synth_np, ratio, rng), device=dev)])

                mu, sd = X[fit_idx].mean(0), X[fit_idx].std(0).clamp_min(1e-6)
                get_input = lambda ix, mu=mu, sd=sd: (X[ix] - mu) / sd
                cw = compute_class_weights(np.bincount(ys[fit_idx.cpu().numpy()], minlength=5).tolist()).to(dev)
                w_all = cw[D["y"]]
                last_fit, last_w = fit_idx, w_all

                if strat == "dann":
                    model = DANNHead(dim).to(dev)
                    ep = fit_dann(model, get_input, fit_idx, val_idx, w_all, cw, D, hp_dann, seed=fold)
                else:
                    model = MLPHead(dim).to(dev)
                    ep = fit_model(model, get_input, fit_idx, val_idx, w_all, cw, D, hp, seed=fold)
                if strat == "two_stage":
                    cw2 = compute_class_weights(np.bincount(ys[fit_real_np], minlength=5).tolist()).to(dev)
                    last_fit, last_w = fit_real, cw2[D["y"]]
                    ep += fit_model(model, get_input, fit_real, val_idx, last_w, cw2, D, hp_ft, seed=fold)

                eff = torch.bincount(D["y"][last_fit], weights=last_w[last_fit], minlength=5)
                eff_prior = (eff / eff.sum()).cpu().numpy()
                probs = predict_probs(model, get_input, real_test)
                pc = softmax_np(np.log(probs + 1e-12) + np.log(real_prior + 1e-9) - np.log(eff_prior + 1e-9))
                (acc, f1), (pc_acc, pc_f1) = metrics(y_test, probs), metrics(y_test, pc)
                rec = recall_score(y_test, probs.argmax(1), labels=list(range(5)), average=None, zero_division=0)
                rows.append(dict(spec=spec, strat=strat, fold=fold, epochs=ep, acc=acc, f1=f1, pc_acc=pc_acc,
                                 pc_f1=pc_f1, **{f"rec_{c}": r for c, r in zip(COLLISION_TYPES, rec)}))
                store.setdefault((spec, strat), []).append((probs, pc))
                print(f"[{(time.time() - t0) / 60:5.1f} min] {spec[:48]:48s} {strat:13s} fold{fold} "
                      f"acc={acc:.3f} f1={f1:.3f} pc_acc={pc_acc:.3f} rec={np.round(rec, 2).tolist()}", flush=True)
        del X
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out + "_runs.csv", index=False)
    rc = [f"rec_{c}" for c in COLLISION_TYPES]
    df["spec"] = df["spec"].str.replace("video:", "").str.replace("static:", "S:")
    agg = df.groupby(["spec", "strat"])[["acc", "f1", "pc_acc", "pc_f1", *rc]].mean().round(3)
    with pd.option_context("display.width", 300, "display.max_rows", 500, "display.max_colwidth", 70):
        print("\n=== mean over folds (raw; pc_* = prior-corrected to the real class mix) ===")
        print(agg.sort_values("acc", ascending=False))

    ens = []
    for (spec, strat), prs in store.items():
        for kind, idx in (("raw", 0), ("pc", 1)):
            ens.append((f"{spec.replace('video:', '').replace('static:', 'S:')} | {strat} | {kind}",
                        np.mean([pr[idx] for pr in prs], axis=0)))
    for strat in args.strategies:
        for kind, idx in (("raw", 0), ("pc", 1)):
            plist = [pr[idx] for (s, st), prs in store.items() if st == strat for pr in prs]
            if plist:
                ens.append((f"ALL specs | {strat} | {kind}", np.mean(plist, axis=0)))

    print("\n=== fold/spec ensembles, top 15 by accuracy (rare = mean recall of rear-end, sideswipe, head-on) ===")
    scored = []
    for name, pr in ens:
        acc, f1 = metrics(y_test, pr)
        rec = recall_score(y_test, pr.argmax(1), labels=list(range(5)), average=None, zero_division=0)
        scored.append((acc, f1, rec[2:].mean(), name, pr))
    for acc, f1, rare, name, _ in sorted(scored, key=lambda t: -t[0])[:15]:
        print(f"acc={acc:.3f} macroF1={f1:.3f} rare_recall={rare:.3f}  {name}")
    best_acc = max(scored, key=lambda t: t[0])
    best_f1 = max(scored, key=lambda t: t[1])
    print_cm(y_test, best_acc[4], f"best by accuracy: {best_acc[3]}")
    print_cm(y_test, best_f1[4], f"best by macro F1: {best_f1[3]}")


if __name__ == "__main__":
    main()
