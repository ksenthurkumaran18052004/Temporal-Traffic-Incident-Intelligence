"""Diagnostics on cached features.

1. Class mix of real-train / real-test / synthetic.
2. Does the synthetic-data accuracy gain come from learning the images, or
   just from class frequencies? Every model is scored two ways: raw, and with
   a Bayes prior correction that swaps the training class prior for the real
   one (accuracy-optimal on real clips, usually at the cost of macro F1).
3. Variants: real clips up-weighted in the loss, and separate feature
   normalisation for the real and synthetic domains.
4. Ensembles of the 5 fold models, and across feature sets/heads, plus a
   per-class confusion matrix for the best one.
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from cached_experiments import LinearHead, SeqHead, fit_stats, pool_all
from dataset import COLLISION_TYPES, _kfold_indices
from losses import compute_class_weights

VARIANTS = {
    "base": dict(real_w=1.0, domain_norm=False),
    "rw5": dict(real_w=5.0, domain_norm=False),
    "dn": dict(real_w=1.0, domain_norm=True),
    "rw5+dn": dict(real_w=5.0, domain_norm=True),
}


def softmax_np(logits):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def metrics(y_true, probs):
    pred = probs.argmax(1)
    return (accuracy_score(y_true, pred),
            f1_score(y_true, pred, average="macro", labels=list(range(5)), zero_division=0))


@torch.no_grad()
def predict_probs(model, get_input, idx):
    model.eval()
    return torch.cat([torch.softmax(model(get_input(idx[i:i + 256]))["type_logits"], 1)
                      for i in range(0, len(idx), 256)]).cpu().numpy()


def fit_model(model, get_input, fit_idx, val_idx, w_all, cw, D, hp, seed):
    torch.manual_seed(seed)
    dev = D["y"].device
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    best_loss, best_state, bad, ep_run = float("inf"), None, 0, 0
    for ep in range(hp["epochs"]):
        model.train()
        perm = fit_idx[torch.randperm(len(fit_idx), device=dev)]
        for s in range(0, len(perm), hp["bs"]):
            b = perm[s:s + hp["bs"]]
            out = model(get_input(b))
            ce = F.cross_entropy(out["type_logits"], D["y"][b], reduction="none")
            loss = (ce * w_all[b]).sum() / w_all[b].sum()
            loss = loss + F.smooth_l1_loss(out["loc"], D["loc"][b])
            loss = loss + F.smooth_l1_loss(out["time"], D["gt_frac"][b])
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
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    return ep_run


def print_cm(y_true, probs, title):
    pred = probs.argmax(1)
    cm = confusion_matrix(y_true, pred, labels=list(range(5)))
    print(f"\n{title}  (rows = true, cols = predicted)")
    print(" " * 11 + "".join(f"{c[:8]:>9s}" for c in COLLISION_TYPES) + "   recall")
    for i, row in enumerate(cm):
        rec = row[i] / max(row.sum(), 1)
        print(f"{COLLISION_TYPES[i]:>10s} " + "".join(f"{v:9d}" for v in row) + f"   {rec:6.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--sets", nargs="+", default=["dinov2l", "dinov2l+siglip2so400m+clipl14"])
    p.add_argument("--heads", nargs="+", default=["linear", "gru_attn"])
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--out", default="runs/diagnostics")
    p.add_argument("--quick", action="store_true", help="smoke test: 1 fold, 2 epochs")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fd = args.features_dir
    meta = pd.read_csv(os.path.join(fd, "meta.csv"))
    fracs_np = np.load(os.path.join(fd, "fracs.npy"))
    dur_np = meta["duration"].clip(lower=1e-3).to_numpy(np.float32)
    t_sec_np = meta["accident_time"].to_numpy(np.float32)
    real = (meta["source"] == "real").to_numpy()

    D = {
        "y": torch.tensor([COLLISION_TYPES.index(t) for t in meta["type"]], device=dev),
        "loc": torch.tensor(meta[["center_x", "center_y"]].to_numpy(np.float32), device=dev),
        "gt_frac": torch.tensor(np.clip(t_sec_np / dur_np, 0, 1), device=dev),
        "fracs": torch.tensor(fracs_np, device=dev),
        "is_syn": torch.tensor(~real, device=dev),
    }
    ys = D["y"].cpu().numpy()
    real_train = np.where(real & (meta["split"] == "train").to_numpy())[0]
    real_test_np = np.where(real & (meta["split"] == "test").to_numpy())[0]
    synth_np = np.where(~real)[0]
    real_test = torch.tensor(real_test_np, device=dev)
    synth = torch.tensor(synth_np, device=dev)
    y_test = ys[real_test_np]
    real_prior = np.bincount(ys[real_train], minlength=5) / len(real_train)

    print("CLASS MIX (fraction of clips per collision type)")
    print(" " * 14 + "".join(f"{c:>10s}" for c in COLLISION_TYPES) + "       n")
    for name, ids in (("real train", real_train), ("real test", real_test_np), ("synthetic", synth_np)):
        frac = np.bincount(ys[ids], minlength=5) / len(ids)
        print(f"{name:14s}" + "".join(f"{v:10.3f}" for v in frac) + f"{len(ids):8d}", flush=True)

    hp_lin = dict(lr=1e-3, wd=1e-2, bs=64, epochs=80, patience=10)
    hp_seq = dict(lr=5e-4, wd=1e-2, bs=64, epochs=40, patience=8)
    n_folds = 1 if args.quick else args.n_folds
    if args.quick:
        hp_lin["epochs"] = hp_seq["epochs"] = 2

    rows, store = [], {}
    t0 = time.time()
    for set_name in args.sets:
        names = set_name.split("+")
        missing = [n for n in names if not os.path.exists(os.path.join(fd, f"{n}_full.npy"))]
        if missing:
            print(f"[skip] {set_name}: no features for {missing}", flush=True)
            continue
        X = torch.cat([torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(fd, f"{n}_full.npy"))))
                       for n in names], dim=-1).to(dev)
        dim = X.shape[-1]
        Xm = pool_all(X, "mean", D["fracs"], D["gt_frac"])
        syn_stats = {}

        for fold in range(n_folds):
            fit_pos, val_pos = _kfold_indices(len(real_train), args.n_folds, fold, 42)
            fit_real = torch.tensor(real_train[fit_pos], device=dev)
            val_idx = torch.tensor(real_train[val_pos], device=dev)
            fit_all = torch.cat([fit_real, synth])
            cw = compute_class_weights(np.bincount(ys[fit_all.cpu().numpy()], minlength=5).tolist()).to(dev)

            for head in args.heads:
                seq = head != "linear"
                Xs = X if seq else Xm
                rows_fn = (lambda ix, Xs=Xs: Xs[ix]) if seq else (lambda ix, Xs=Xs: Xs[ix][:, None, :])
                mu_g, sd_g = fit_stats(rows_fn, fit_all)
                mu_r, sd_r = fit_stats(rows_fn, fit_real)
                if head not in syn_stats:
                    syn_stats[head] = fit_stats(rows_fn, synth)
                mu_s, sd_s = syn_stats[head]

                for vname, var in VARIANTS.items():
                    def get_input(ix, Xs=Xs, var=var, mu_g=mu_g, sd_g=sd_g, mu_r=mu_r, sd_r=sd_r,
                                  mu_s=mu_s, sd_s=sd_s):
                        x = Xs[ix].float()
                        if var["domain_norm"]:
                            m = D["is_syn"][ix].view(-1, *([1] * (x.dim() - 1)))
                            return torch.where(m, (x - mu_s) / sd_s, (x - mu_r) / sd_r)
                        return (x - mu_g) / sd_g

                    w_all = cw[D["y"]] * (1.0 + (var["real_w"] - 1.0) * (~D["is_syn"]).float())
                    eff = torch.bincount(D["y"][fit_all], weights=w_all[fit_all], minlength=5)
                    eff_prior = (eff / eff.sum()).cpu().numpy()

                    model = (SeqHead(dim, args.hidden, False, 0.3) if seq else LinearHead(dim, 0.3)).to(dev)
                    ep = fit_model(model, get_input, fit_all, val_idx, w_all, cw, D,
                                   hp_seq if seq else hp_lin, seed=fold)

                    probs = predict_probs(model, get_input, real_test)
                    pc = softmax_np(np.log(probs + 1e-12) + np.log(real_prior) - np.log(eff_prior))
                    (acc, f1), (pc_acc, pc_f1) = metrics(y_test, probs), metrics(y_test, pc)
                    rows.append(dict(set=set_name, head=head, var=vname, fold=fold, epochs=ep,
                                     acc=acc, f1=f1, pc_acc=pc_acc, pc_f1=pc_f1))
                    store.setdefault((set_name, head, vname), []).append((probs, pc))
                    print(f"[{(time.time() - t0) / 60:5.1f} min] {set_name:30s} {head:8s} {vname:7s} fold{fold} "
                          f"raw acc={acc:.3f} f1={f1:.3f} | prior-corrected acc={pc_acc:.3f} f1={pc_f1:.3f} ep={ep}",
                          flush=True)
        del X, Xm
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out + "_runs.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print("\n=== single models: mean over folds (raw = as trained; pc = prior-corrected to the real class mix) ===")
        agg = df.groupby(["set", "head", "var"])[["acc", "f1", "pc_acc", "pc_f1"]].mean().round(3)
        print(agg.sort_values("acc", ascending=False))

    ens = []
    for key, plist in store.items():
        for kind, idx in (("raw", 0), ("pc", 1)):
            p_mean = np.mean([pr[idx] for pr in plist], axis=0)
            ens.append((" | ".join(key) + f" | 5-fold ensemble ({kind})", kind, p_mean))
    for vname in VARIANTS:
        for kind, idx in (("raw", 0), ("pc", 1)):
            plist = [pr[idx] for key, prs in store.items() if key[2] == vname for pr in prs]
            if plist:
                ens.append((f"ALL sets+heads | {vname} | ensemble ({kind})", kind, np.mean(plist, axis=0)))

    print("\n=== ensembles on the real test set, best 15 by accuracy ===")
    scored = sorted(((*metrics(y_test, p), name, kind, p) for name, kind, p in ens), key=lambda t: -t[0])
    for acc, f1, name, kind, _ in scored[:15]:
        print(f"acc={acc:.3f} macroF1={f1:.3f}  {name}")

    best_raw = next((t for t in scored if t[3] == "raw"), None)
    best_pc = next((t for t in scored if t[3] == "pc"), None)
    if best_raw:
        print_cm(y_test, best_raw[4], f"best RAW ensemble: {best_raw[2]}")
    if best_pc:
        print_cm(y_test, best_pc[4], f"best PRIOR-CORRECTED ensemble: {best_pc[2]}")


if __name__ == "__main__":
    main()
