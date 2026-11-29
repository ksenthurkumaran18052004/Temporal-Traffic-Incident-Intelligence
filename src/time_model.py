"""Crash timing (and type) from dense motion features, with a dilated temporal
convolution network, compared with the current demo model.

Every number used to CHOOSE a method is out-of-fold on the 507 real training
clips: each clip is scored by models that never trained on it. That includes
the old demo model (only its fold model for that clip is used), so old and new
are compared fairly. Test scores are reported for the chosen method.

Writes <out>/time_pred.npz and <out>/time_results.json.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from benchmark_metrics import time_similarity
from dataset import COLLISION_TYPES, _kfold_indices
from demo_core import ensemble_predict, load_heads
from losses import compute_class_weights

SIGMAS = (0.5, 1.0, 2.0)
VARIANTS = ("syn", "realonly")
N_CAND = 3


class Store:
    """All clips' step features in one tensor, addressed by (start, length)."""

    def __init__(self, folder, meta, device):
        files = sorted(glob.glob(os.path.join(folder, "shard*.npz")))
        if not files:
            raise SystemExit(f"no motion features in {folder}")
        parts = [np.load(f) for f in files]
        total = int(sum(z["lengths"].sum() for z in parts))
        dim, sdim = parts[0]["feats"].shape[1], parts[0]["stats"].shape[1]
        feats = np.empty((total, dim), np.float16)
        stats = np.empty((total, sdim), np.float32)
        fracs = np.empty(total, np.float32)
        self.start = np.full(len(meta), -1, np.int64)
        self.length = np.zeros(len(meta), np.int64)
        pos = 0
        for z in parts:
            f, s, fr = z["feats"], z["stats"], z["fracs"]
            n = len(f)
            feats[pos:pos + n], stats[pos:pos + n], fracs[pos:pos + n] = f, s, fr
            at = 0
            for r, ln in zip(z["rows"], z["lengths"]):
                s_ = stats[pos + at:pos + at + ln]
                s_[:] = np.log1p(np.maximum(s_, 0))
                s_ -= np.median(s_, axis=0, keepdims=True)      # relative to this clip's normal motion
                self.start[r], self.length[r] = pos + at, ln
                at += ln
            pos += n
        duration = meta["duration"].clip(lower=1e-3).to_numpy(np.float32)
        secs = np.zeros(total, np.float32)
        for r in np.where(self.start >= 0)[0]:
            a, ln = self.start[r], self.length[r]
            secs[a:a + ln] = fracs[a:a + ln] * duration[r]
        try:
            self.feats = torch.from_numpy(feats).to(device)
        except RuntimeError:
            print("features kept in CPU memory (GPU too small)", flush=True)
            self.feats = torch.from_numpy(feats)
        self.stats = torch.from_numpy(stats).to(device)
        self.secs = torch.from_numpy(secs).to(device)
        self.secs_np, self.device, self.dim, self.sdim = secs, device, dim, sdim

    def fit_stats(self, rows):
        s = ss = 0.0
        n = 0
        for r in rows:
            a, ln = self.start[r], self.length[r]
            x = self.feats[a:a + ln].to(self.device).float().double()
            s, ss, n = s + x.sum(0), ss + (x * x).sum(0), n + ln
        mu = s / n
        sd = (ss / n - mu ** 2).clamp_min(1e-6).sqrt()
        st = torch.cat([self.stats[self.start[r]:self.start[r] + self.length[r]] for r in rows])
        return mu.float(), sd.float(), st.std(0).clamp_min(1e-3)

    def batch(self, rows, norm, crops=None):
        """-> x [B,L,D+S], secs [B,L], mask [B,L]. crops: list of (offset, length)."""
        spans = [(0, int(self.length[r])) for r in rows] if crops is None else crops
        longest = max(ln for _, ln in spans)
        starts = torch.tensor([int(self.start[r]) + o for r, (o, _) in zip(rows, spans)], device=self.device)
        lens = torch.tensor([ln for _, ln in spans], device=self.device)
        steps = torch.arange(longest, device=self.device)[None]
        mask = steps < lens[:, None]
        ix = starts[:, None] + torch.minimum(steps, lens[:, None] - 1)
        mu, sd, stat_sd = norm
        feats = self.feats[ix.to(self.feats.device)].to(self.device).float()
        x = torch.cat([(feats - mu) / sd, self.stats[ix] / stat_sd], dim=-1)
        return x * mask[..., None], self.secs[ix], mask


class Block(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, mask):
        y = self.conv(self.norm(h).transpose(1, 2)).transpose(1, 2)
        return (h + self.drop(F.gelu(y))) * mask[..., None]


class TimeNet(nn.Module):
    def __init__(self, dim, width=160, dilations=(1, 2, 4, 8, 16, 32), dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(0.4), nn.Linear(dim, width), nn.GELU())
        self.blocks = nn.ModuleList([Block(width, d, dropout) for d in dilations])
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.cls = nn.Sequential(nn.LayerNorm(3 * width), nn.Dropout(0.4), nn.Linear(3 * width, 5))

    def forward(self, x, mask):
        h = self.proj(x) * mask[..., None]
        for block in self.blocks:
            h = block(h, mask)
        logits = self.score(h).squeeze(-1).masked_fill(~mask, -1e4)
        att = torch.softmax(logits, dim=1).detach()
        around = torch.einsum("bt,btd->bd", att, h)
        mean = h.sum(1) / mask.sum(1, keepdim=True)
        peak = h.masked_fill(~mask[..., None], -1e4).amax(1)
        return logits, self.cls(torch.cat([around, mean, peak], dim=1))


def kernel(delta):
    return sum(torch.exp(-delta ** 2 / (2 * s ** 2)) for s in SIGMAS) / len(SIGMAS)


def random_crops(store, rows, gt_sec):
    """Random sub-clips that still contain the crash, so the model cannot learn
    'crashes happen at this position in a clip'."""
    out = []
    for r in rows:
        ln, a = int(store.length[r]), int(store.start[r])
        if ln <= 48 or np.random.rand() < 0.3:
            out.append((0, ln))
            continue
        size = np.random.randint(48, ln + 1)
        at = int(np.abs(store.secs_np[a:a + ln] - gt_sec[r]).argmin())
        lo, hi = max(at - size + 5, 0), min(max(at - 4, 0), ln - size)
        off = np.random.randint(lo, hi + 1) if hi >= lo else min(max(at - size // 2, 0), ln - size)
        out.append((int(off), int(size)))
    return out


@torch.no_grad()
def run_inference(model, store, rows, norm):
    model.eval()
    probs, types = {}, {}
    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        x, _, mask = store.batch(chunk, norm)
        logits, cls = model(x, mask)
        p = torch.softmax(logits, 1).cpu().numpy()
        c = torch.softmax(cls, 1).cpu().numpy()
        for j, r in enumerate(chunk):
            probs[int(r)] = p[j, :store.length[r]]
            types[int(r)] = c[j]
    return probs, types


def train_one(store, fit_rows, val_rows, predict_rows, y, gt_sec, norm, hp, seed):
    """Trains for a fixed number of epochs and averages the predictions of three
    snapshots (half-way, three-quarters, end). Nothing is picked using the
    held-out clips, so their scores stay honest; they are only printed.
    -> one (per-step probabilities, type probabilities) pair per list of rows."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = store.device
    model = TimeNet(store.dim + store.sdim).to(dev)
    cw = compute_class_weights(np.bincount(y[fit_rows], minlength=5).tolist()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    steps = hp["epochs"] * int(np.ceil(len(fit_rows) / hp["bs"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, hp["lr"], total_steps=steps, pct_start=0.1)
    y_t = torch.tensor(y, device=dev)
    gt_t = torch.tensor(gt_sec, device=dev)
    snapshots = sorted({max(int(round(hp["epochs"] * f)), 1) for f in (0.5, 0.75, 1.0)})
    sums = [({}, {}) for _ in predict_rows]
    log = []
    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        order = np.random.permutation(fit_rows)
        for i in range(0, len(order), hp["bs"]):
            rows = order[i:i + hp["bs"]]
            x, secs, mask = store.batch(rows, norm, random_crops(store, rows, gt_sec))
            logits, cls = model(x, mask)
            gt = gt_t[rows][:, None]
            logp = F.log_softmax(logits, dim=1)
            # if a crop or sampling puts no step near the crash, aim at the nearest one
            target = torch.softmax((-(secs - gt) ** 2 / (2 * 0.4 ** 2)).masked_fill(~mask, -1e4), dim=1)
            loss = -(target * logp).sum(1).mean()
            loss = loss + (1.0 - (logp.exp() * kernel(secs - gt) * mask).sum(1)).mean()
            loss = loss + 0.4 * F.cross_entropy(cls, y_t[rows], weight=cw)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        if epoch in snapshots:
            for (p_sum, c_sum), wanted in zip(sums, predict_rows):
                probs, types = run_inference(model, store, wanted, norm)
                for r in probs:
                    p_sum[r] = p_sum.get(r, 0) + probs[r] / len(snapshots)
                    c_sum[r] = c_sum.get(r, 0) + types[r] / len(snapshots)
            probs, types = run_inference(model, store, val_rows, norm)
            picked = np.array([decode(store.secs_np[store.start[r]:store.start[r] + store.length[r]],
                                      probs[int(r)])[0][0] for r in val_rows])
            t_score = np.mean([time_similarity(picked, gt_sec[val_rows], s) for s in SIGMAS])
            acc = np.mean([types[int(r)].argmax() == y[r] for r in val_rows])
            log.append(f"ep{epoch} time={t_score:.3f} acc={acc:.3f}")
    return sums, " | ".join(log)


def decode(secs, probs, k=N_CAND, gap=1.0):
    """The time with the highest expected benchmark score under the per-step
    probabilities, followed by further candidates at least `gap` seconds away.
    -> (times, expected scores)."""
    secs = np.asarray(secs, np.float64)
    p = np.asarray(probs, np.float64)
    p = p / max(p.sum(), 1e-12)
    grid = np.arange(secs[0], secs[-1] + 0.05, 0.05)
    d = grid[:, None] - secs[None, :]
    value = sum(np.exp(-d ** 2 / (2 * s ** 2)) for s in SIGMAS) / len(SIGMAS) @ p
    times, scores, free = [], [], np.ones(len(grid), bool)
    for _ in range(k):
        if not free.any():
            times.append(times[0])
            scores.append(0.0)
            continue
        j = np.where(free)[0][value[free].argmax()]
        times.append(float(grid[j]))
        scores.append(float(value[j]))
        free &= np.abs(grid - grid[j]) >= gap
    return times, scores


def old_model(meta, feat_dir, heads_path, real_train, test_rows, n_folds, device):
    """The demo model, out-of-fold on the training clips, ensemble on test."""
    heads = load_heads(heads_path, device)
    feats = np.load(os.path.join(feat_dir, "dinov2_full.npy"), mmap_mode="r")
    fracs = np.load(os.path.join(feat_dir, "fracs.npy"))
    groups = [(real_train[_kfold_indices(len(real_train), n_folds, f, 42)[1]], [heads[f]]) for f in range(n_folds)]
    groups.append((test_rows, heads))
    out = {}
    for rows, use in groups:
        for i in range(0, len(rows), 256):
            ix = rows[i:i + 256]
            x = torch.from_numpy(np.asarray(feats[ix], dtype=np.float32)).to(device)
            res = ensemble_predict(use, x, torch.from_numpy(fracs[ix]).to(device))
            for j, r in enumerate(ix):
                out[int(r)] = {"frac": float(res["time_frac"][j]), "frame_p": res["frame_p"][j].cpu().numpy(),
                               "fracs": fracs[r], "types": res["probs"][j].cpu().numpy()}
    return out


def on_steps(secs, old_secs, old_p):
    """Spread the old model's 64-frame probabilities onto the dense time steps."""
    spacing = np.gradient(old_secs) if len(old_secs) > 1 else np.ones(1)
    density = old_p / np.maximum(spacing, 1e-3)
    p = np.interp(secs, old_secs, density)
    return p / max(p.sum(), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--motion", default="motion")
    ap.add_argument("--heads", default="demo_bundle/heads.pt")
    ap.add_argument("--out", default="runs/time")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(os.path.join(args.features_dir, "meta.csv"))
    store = Store(args.motion, meta, device)
    y = np.array([COLLISION_TYPES.index(t) for t in meta["type"]])
    duration = meta["duration"].clip(lower=1e-3).to_numpy(np.float32)
    gt_sec = np.clip(meta["accident_time"].to_numpy(np.float32), 0, duration)
    real = (meta["source"] == "real").to_numpy()
    real_train = np.where(real & (meta["split"] == "train").to_numpy())[0]
    test_rows = np.where(real & (meta["split"] == "test").to_numpy())[0]
    synth = np.where(~real)[0]
    if args.smoke:
        have = store.start >= 0
        real_train, test_rows, synth = real_train[have[real_train]], test_rows[have[test_rows]], synth[have[synth]]
        args.seeds, args.epochs = 1, 4
    need = np.concatenate([real_train, test_rows, synth])
    if (store.start[need] < 0).any():
        raise SystemExit(f"motion features missing for {(store.start[need] < 0).sum()} clips")
    hp = dict(lr=6e-4, wd=0.05, bs=32, epochs=args.epochs)
    print(f"{len(real_train)} real train, {len(test_rows)} real test, {len(synth)} synthetic; "
          f"{store.dim} + {store.sdim} features per step", flush=True)

    # out-of-fold probabilities for train clips, averaged ensemble for test clips
    new = {v: {"p": {}, "c": {}} for v in VARIANTS}
    t0 = time.time()
    for variant in VARIANTS:
        for fold in range(args.n_folds):
            fit_pos, val_pos = _kfold_indices(len(real_train), args.n_folds, fold, 42)
            fit_real, val_rows = real_train[fit_pos], real_train[val_pos]
            fit = np.concatenate([np.repeat(fit_real, 3), synth]) if variant == "syn" else np.repeat(fit_real, 3)
            norm = store.fit_stats(np.unique(fit))
            for seed in range(args.seeds):
                sums, log = train_one(store, fit, val_rows, [val_rows, test_rows], y, gt_sec, norm, hp,
                                      seed=100 * fold + seed)
                shares = (1.0 / args.seeds, 1.0 / (args.seeds * args.n_folds))
                for (p_sum, c_sum), share in zip(sums, shares):
                    for key, got in (("p", p_sum), ("c", c_sum)):
                        for r, v in got.items():
                            new[variant][key][r] = new[variant][key].get(r, 0) + share * v
                print(f"[{(time.time() - t0) / 60:5.1f} min] {variant:8s} fold{fold} seed{seed} {log}", flush=True)

    old = old_model(meta, args.features_dir, args.heads, real_train, test_rows, args.n_folds, device)

    rows_all = np.concatenate([real_train, test_rows])
    steps = {int(r): store.secs_np[store.start[r]:store.start[r] + store.length[r]] for r in rows_all}
    old_steps = {r: on_steps(steps[r], old[r]["fracs"] * duration[r], old[r]["frame_p"]) for r in steps}

    # ---- timing candidates: each is a per-step distribution
    dists = {"old model, new decoding": old_steps}
    for v in VARIANTS:
        dists[f"motion-{v}"] = new[v]["p"]
    dists["motion-both"] = {r: (new["syn"]["p"][r] + new["realonly"]["p"][r]) / 2 for r in steps}
    for name in [f"motion-{v}" for v in VARIANTS] + ["motion-both"]:
        for w in (0.25, 0.5, 0.75):
            dists[f"{name} + old (old weight {w})"] = {r: (1 - w) * dists[name][r] + w * old_steps[r] for r in steps}

    def score_times(times, rows):
        s = {str(sg): time_similarity(times[rows], gt_sec[rows], sg) for sg in SIGMAS}
        s["mean"] = float(np.mean(list(s.values())))
        s["within_1s"] = float(np.mean(np.abs(times[rows] - gt_sec[rows]) <= 1.0))
        return s

    decoded, table = {}, []
    old_times = np.zeros(len(meta), np.float32)
    for r in steps:
        old_times[r] = old[r]["frac"] * duration[r]
    table.append({"method": "old model, as in the demo", "train": score_times(old_times, real_train),
                  "test": score_times(old_times, test_rows)})
    for name, dist in dists.items():
        times = np.zeros(len(meta), np.float32)
        decoded[name] = {r: decode(steps[r], dist[r]) for r in steps}
        for r in steps:
            times[r] = decoded[name][r][0][0]
        table.append({"method": name, "train": score_times(times, real_train), "test": score_times(times, test_rows)})
    table.sort(key=lambda e: -e["train"]["mean"])
    chosen = next(e["method"] for e in table if e["method"] in dists)
    midpoint = score_times(duration / 2, test_rows)

    print("\nCRASH TIME (sorted by TRAINING out-of-fold score, the only selection rule)")
    print(f"{'method':46s}{'train':>7s} | TEST {'0.5s':>6s}{'1s':>7s}{'2s':>7s}{'mean':>7s}{'<=1s':>7s}")
    for e in table:
        t = e["test"]
        print(f"{e['method']:46s}{e['train']['mean']:7.3f} |      {t['0.5']:6.3f}{t['1.0']:7.3f}{t['2.0']:7.3f}"
              f"{t['mean']:7.3f}{t['within_1s']:7.3f}" + ("  <= chosen" if e["method"] == chosen else ""))
    print(f"{'(clip midpoint)':46s}{'':7s} |      {midpoint['0.5']:6.3f}{midpoint['1.0']:7.3f}{midpoint['2.0']:7.3f}"
          f"{midpoint['mean']:7.3f}{midpoint['within_1s']:7.3f}")

    # ---- crash type
    def stack(d, rows):
        return np.stack([d[int(r)] for r in rows])

    old_types = {r: old[r]["types"] for r in steps}
    type_dists = {"old model": old_types}
    for v in VARIANTS:
        type_dists[f"motion-{v}"] = new[v]["c"]
    type_dists["motion-both"] = {r: (new["syn"]["c"][r] + new["realonly"]["c"][r]) / 2 for r in steps}
    for name in [f"motion-{v}" for v in VARIANTS] + ["motion-both"]:
        for w in (0.25, 0.5, 0.75):
            type_dists[f"{name} + old (old weight {w})"] = {
                r: (1 - w) * type_dists[name][r] + w * old_types[r] for r in steps}
    type_table = []
    for name, d in type_dists.items():
        e = {"method": name}
        for split, rows in (("train", real_train), ("test", test_rows)):
            pred = stack(d, rows).argmax(1)
            e[split] = {"acc": float(accuracy_score(y[rows], pred)),
                        "macro_f1": float(f1_score(y[rows], pred, average="macro", labels=list(range(5)),
                                                   zero_division=0))}
        type_table.append(e)
    type_table.sort(key=lambda e: (-e["train"]["acc"], -e["train"]["macro_f1"]))
    type_chosen = type_table[0]["method"]
    print("\nCRASH TYPE (sorted by TRAINING out-of-fold accuracy)")
    print(f"{'method':46s}{'train acc':>10s} | {'TEST acc':>9s}{'TEST F1':>9s}")
    for e in type_table:
        print(f"{e['method']:46s}{e['train']['acc']:10.3f} | {e['test']['acc']:9.3f}{e['test']['macro_f1']:9.3f}"
              + ("  <= chosen" if e["method"] == type_chosen else ""))

    # ---- hand-off to the location step
    os.makedirs(args.out, exist_ok=True)
    out = {"rows": rows_all, "old_time": old_times[rows_all],
           "cand_time": np.array([decoded[chosen][int(r)][0] for r in rows_all], np.float32),
           "cand_score": np.array([decoded[chosen][int(r)][1] for r in rows_all], np.float32),
           "types": stack(type_dists[type_chosen], rows_all).astype(np.float32)}
    out["step_len"] = np.array([len(steps[int(r)]) for r in rows_all])
    out["step_secs"] = np.concatenate([steps[int(r)] for r in rows_all])
    out["step_p"] = np.concatenate([dists[chosen][int(r)] for r in rows_all]).astype(np.float32)
    np.savez_compressed(os.path.join(args.out, "time_pred.npz"), **out)
    result = {"chosen_time": chosen, "time_table": table, "midpoint_test": midpoint,
              "chosen_type": type_chosen, "type_table": type_table}
    with open(os.path.join(args.out, "time_results.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("TIME_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
