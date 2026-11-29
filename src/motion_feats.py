"""Dense motion features for crash timing.

Frames are read at a fixed rate (8 per second) instead of 64 per clip, and the
summary of each frame keeps what CHANGED, patch by patch: a small crash moves
only a few patches, which a whole-frame average washes out.

Per time step (DINOv2-base, 336 px, 24x24 patches):
  mean patch features                                         768
  change over 0.25 s: mean |change|, and for the 16 patches
  that changed most their mean change and mean features    3 x 768
  change over 1 s: mean |change|                              768
plus 12 numbers describing how large and how concentrated the change is.
Writes <out>/shard{i}.npz.
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

SIZE = 336
FPS = 8.0
MAX_STEPS = 480
LAGS = (2, 8)        # 0.25 s and 1 s at 8 steps per second
TOP = 16


class Clips(Dataset):
    def __init__(self, meta, rows, root):
        self.meta, self.rows, self.root = meta, rows, root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.meta.iloc[self.rows[i]]
        cap = cv2.VideoCapture(os.path.join(self.root, row["video"]))
        total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        duration = max(float(row["duration"]), 1e-3)
        steps = int(min(max(round(duration * FPS), 8), MAX_STEPS))
        want = np.round(np.linspace(0, total - 1, steps)).astype(int)
        needed, got, cur = set(want.tolist()), {}, 0
        while cur <= want[-1] and cap.grab():
            if cur in needed:
                ok, frame = cap.retrieve()
                if ok:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    got[cur] = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            cur += 1
        cap.release()
        prev = got[min(got)] if got else np.zeros((SIZE, SIZE, 3), np.uint8)
        frames = []
        for w in want:
            prev = got.get(int(w), prev)
            frames.append(prev)
        fracs = (want / max(total - 1, 1)).astype(np.float32)
        return self.rows[i], torch.from_numpy(np.stack(frames)), torch.from_numpy(fracs), len(got)


def summarise(tok):
    """tok [T,P,D] patch features -> ([T,5D] features, [T,12] change statistics)."""
    t, p, d = tok.shape
    side = int(round(p ** 0.5))
    coords = (torch.arange(side, device=tok.device, dtype=torch.float32) + 0.5) / side
    ys, xs = coords.repeat_interleave(side), coords.repeat(side)
    feats, stats = [tok.mean(1)], []
    for li, lag in enumerate(LAGS):
        earlier = (torch.arange(t, device=tok.device) - lag).clamp_min(0)
        # the first steps have no earlier frame: compare with the later one instead
        earlier = torch.where(torch.arange(t, device=tok.device) < lag,
                              (torch.arange(t, device=tok.device) + lag).clamp_max(t - 1), earlier)
        diff = tok - tok[earlier]
        norm = diff.norm(dim=2)                                   # [T,P]
        top_val, top_ix = norm.topk(TOP, dim=1)
        pick = top_ix[..., None].expand(-1, -1, d)
        feats.append(diff.abs().mean(1))
        if li == 0:
            feats.append(diff.gather(1, pick).mean(1))
            feats.append(tok.gather(1, pick).mean(1))
        stats += [top_val[:, 0], norm.mean(1), top_val.mean(1), top_val.mean(1) / norm.mean(1).clamp_min(1e-6),
                  xs[top_ix].std(1), ys[top_ix].std(1)]
    return torch.cat(feats, dim=1), torch.stack(stats, dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--root", default="ACCIDENT/dataset")
    p.add_argument("--out", default="motion")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--repo", default="facebook/dinov2-base")
    args = p.parse_args()

    from transformers import AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    meta = pd.read_csv(os.path.join(args.features_dir, "meta.csv"))
    rows = list(range(len(meta)))[args.shard::args.num_shards]
    if args.limit:
        rows = rows[:args.limit]
    model = AutoModel.from_pretrained(args.repo).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    loader = DataLoader(Clips(meta, rows, args.root), batch_size=None, shuffle=False,
                        num_workers=args.workers, prefetch_factor=2 if args.workers else None)
    ids, lengths, feats, stats, fracs, empty = [], [], [], [], [], []
    t0 = time.time()
    for n, (row, frames, frac, decoded) in enumerate(loader, 1):
        chunks = []
        for i in range(0, len(frames), 64):
            x = frames[i:i + 64].to(device).permute(0, 3, 1, 2).float() / 255.0
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(pixel_values=(x - mean) / std).last_hidden_state[:, 1:]
            chunks.append(out.float())
        f, s = summarise(torch.cat(chunks))
        ids.append(int(row))
        lengths.append(len(frames))
        feats.append(f.cpu().numpy().astype(np.float16))
        stats.append(s.cpu().numpy().astype(np.float32))
        fracs.append(frac.numpy())
        if int(decoded) == 0:
            empty.append(int(row))
        if n % 50 == 0 or n == 1:
            rate = n / (time.time() - t0)
            print(f"{n}/{len(rows)} clips ({rate:.2f}/s, eta {(len(rows) - n) / max(rate, 1e-6) / 60:.0f} min)",
                  flush=True)
    if len(empty) > 0.01 * len(rows):
        raise SystemExit(f"{len(empty)} of {len(rows)} videos could not be decoded")

    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, f"tmp{args.shard}.npz")
    np.savez(tmp, rows=np.array(ids), lengths=np.array(lengths), feats=np.concatenate(feats),
             stats=np.concatenate(stats), fracs=np.concatenate(fracs))
    os.replace(tmp, os.path.join(args.out, f"shard{args.shard}.npz"))
    print(f"MOTION_COMPLETE shard {args.shard}: {len(ids)} clips, {sum(lengths)} steps, "
          f"{len(empty)} undecodable, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
