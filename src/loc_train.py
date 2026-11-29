"""Train one fold of the impact heat-map model and save its heat maps for the
held-out real validation clips and the real test clips."""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from benchmark_metrics import spatial_similarity
from dataset import _kfold_indices
from loc_model import ImpactNet, augment, decode_points, heatmap_loss


class Windows(Dataset):
    """Returns 3 of the 5 cached frames. Training also shifts the middle frame by
    up to 0.4 s so the model tolerates imperfect timing."""

    def __init__(self, cache, mem_rows, points, train):
        self.path = os.path.join(cache, "frames.npy")
        self.mem_rows, self.points, self.train = mem_rows, points, train
        self.frames = None

    def __len__(self):
        return len(self.mem_rows)

    def __getitem__(self, i):
        if self.frames is None:
            self.frames = np.load(self.path, mmap_mode="r")
        mid = np.random.randint(1, 4) if self.train else 2
        clip = np.array(self.frames[self.mem_rows[i], mid - 1:mid + 2])
        return torch.from_numpy(clip), torch.from_numpy(self.points[i])


@torch.no_grad()
def predict_maps(model, loader, device, amp):
    model.eval()
    maps = []
    for clips, pts in loader:
        x, _ = augment(clips.to(device), pts.to(device), train=False)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            a = model(x)
            b = model(x.flip(-1)).flip(-1)       # test-time mirroring
        p = (torch.softmax(a.float().flatten(1), 1) + torch.softmax(b.float().flatten(1), 1)) / 2
        maps.append(p.reshape(-1, a.shape[-1], a.shape[-1]).cpu())
    return torch.cat(maps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--cache", default="loc_cache")
    p.add_argument("--variant", choices=["syn", "realonly"], required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--train-blocks", type=int, default=4)
    p.add_argument("--out", default="runs/loc")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.fold)
    np.random.seed(args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    meta = pd.read_csv(os.path.join(args.features_dir, "meta.csv"))
    index = pd.read_csv(os.path.join(args.cache, "index.csv"))
    where = {(int(r), k): i for i, (r, k) in enumerate(zip(index["row"], index["kind"]))}
    xy = meta[["center_x", "center_y"]].to_numpy(np.float32)
    real = (meta["source"] == "real").to_numpy()
    bw = float((meta.loc[real, "x2"] - meta.loc[real, "x1"]).mean())
    bh = float((meta.loc[real, "y2"] - meta.loc[real, "y1"]).mean())

    real_train = np.where(real & (meta["split"] == "train").to_numpy())[0]
    test_rows = np.where(real & (meta["split"] == "test").to_numpy())[0]
    synth = np.where(~real)[0]
    fit_pos, val_pos = _kfold_indices(len(real_train), 5, args.fold, 42)
    fit_rows, val_rows = real_train[fit_pos], real_train[val_pos]
    if args.variant == "syn":
        train_rows = np.concatenate([np.repeat(fit_rows, 3), synth])   # real clips drawn 3x
    else:
        train_rows = np.repeat(fit_rows, 4)
    if args.smoke:
        train_rows, val_rows, test_rows = train_rows[:4], val_rows[:3], test_rows[:3]
        args.epochs = 1

    def loader(rows, kind, train):
        ds = Windows(args.cache, [where[(int(r), kind)] for r in rows], xy[rows], train)
        return DataLoader(ds, batch_size=2 if args.smoke else args.batch, shuffle=train, drop_last=train,
                          num_workers=args.workers, pin_memory=amp)

    train_loader = loader(train_rows, "gt", True)
    val_loaders = {k: loader(val_rows, k, False) for k in ("gt", "pred")}

    def score(maps, rows):
        pts = decode_points(maps.to(device), bw, bh).cpu().numpy()
        return spatial_similarity(pts, xy[rows], bw, bh)

    model = ImpactNet(train_blocks=args.train_blocks).to(device)
    head = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith("backbone")]
    back = [q for n, q in model.named_parameters() if q.requires_grad and n.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": head, "lr": 4e-4}, {"params": back, "lr": 1.5e-5}], weight_decay=0.05)
    steps = max(len(train_loader) * args.epochs, 1)
    warm = max(len(train_loader), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0)))))
    scaler = torch.amp.GradScaler(enabled=amp)

    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.variant}_fold{args.fold}"
    ckpt = os.path.join(args.out, f"{tag}.pt")
    best, bad = -1.0, 0
    print(f"{tag}: {len(train_loader.dataset)} training samples, {len(val_rows)} val, {len(test_rows)} test; "
          f"mean box {bw:.3f} x {bh:.3f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.backbone.eval()      # keep the backbone's dropout/statistics fixed
        t0, losses = time.time(), []
        for clips, pts in train_loader:
            x, moved = augment(clips.to(device, non_blocking=True), pts.to(device), train=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = heatmap_loss(logits.float(), moved, bw, bh)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head + back, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        vals = {k: score(predict_maps(model, val_loaders[k], device, amp), val_rows) for k in val_loaders}
        key = (vals["gt"] + vals["pred"]) / 2
        print(f"[epoch {epoch}/{args.epochs}] loss={np.mean(losses):.3f} val_S_truetime={vals['gt']:.3f} "
              f"val_S_predtime={vals['pred']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if key > best:
            best, bad = key, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch}", flush=True)
                break

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    out = {"val_rows": val_rows, "test_rows": test_rows}
    for split, rows in (("val", val_rows), ("test", test_rows)):
        for kind in ("gt", "pred"):
            out[f"{split}_{kind}"] = predict_maps(model, loader(rows, kind, False), device, amp).numpy().astype(np.float16)
    np.savez_compressed(os.path.join(args.out, f"{tag}.npz"), **out)
    print(f"FOLD_COMPLETE {tag} best_val={best:.3f}", flush=True)


if __name__ == "__main__":
    main()
