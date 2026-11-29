"""Cache sharp frames around the crash moment for impact localization.

For every clip a "gt" window (centred on the labelled accident time) and, for
real clips, a "pred" window (centred on the demo model's predicted time, which
is what an end-to-end system would have). Each window is 5 frames at -0.8,
-0.4, 0, +0.4, +0.8 seconds, stored at 512x512.
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from demo_core import ensemble_predict, load_heads

OFFSETS = (-0.8, -0.4, 0.0, 0.4, 0.8)
SIZE = 512


def predicted_time_fracs(meta, feat_dir, heads_path, device):
    """Demo-model time prediction (0-1 fraction of the clip) for the real clips."""
    heads = load_heads(heads_path, device)
    feats = np.load(os.path.join(feat_dir, "dinov2_full.npy"), mmap_mode="r")
    fracs = np.load(os.path.join(feat_dir, "fracs.npy"))
    rows = np.where(meta["source"] == "real")[0]
    out = {}
    for i in range(0, len(rows), 256):
        ix = rows[i:i + 256]
        x = torch.from_numpy(np.asarray(feats[ix], dtype=np.float32)).to(device)
        res = ensemble_predict(heads, x, torch.from_numpy(fracs[ix]).to(device))
        for r, t in zip(ix, res["time_frac"].cpu().numpy()):
            out[int(r)] = float(t)
    return out


class WindowFrames(Dataset):
    def __init__(self, index, meta, root):
        self.index, self.meta, self.root = index, meta, root

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        item = self.index.iloc[i]
        row = self.meta.iloc[int(item["row"])]
        cap = cv2.VideoCapture(os.path.join(self.root, row["video"]))
        total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        per_second = (total - 1) / max(float(row["duration"]), 1e-3)
        centre = float(item["center_frac"]) * (total - 1)
        want = [int(round(min(max(centre + o * per_second, 0), total - 1))) for o in OFFSETS]
        needed, got, cur = set(want), {}, 0
        while cur <= max(want) and cap.grab():
            if cur in needed:
                ok, frame = cap.retrieve()
                if ok:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    got[cur] = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            cur += 1
        cap.release()
        keys = np.array(sorted(got))
        blank = np.zeros((SIZE, SIZE, 3), np.uint8)
        out = np.stack([got[int(keys[np.abs(keys - w).argmin()])] if len(keys) else blank for w in want])
        return i, torch.from_numpy(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--heads", default="demo_bundle/heads.pt")
    p.add_argument("--root", default="ACCIDENT/dataset")
    p.add_argument("--out", default="loc_cache")
    p.add_argument("--num-workers", type=int, default=32)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(os.path.join(args.features_dir, "meta.csv"))
    pred = predicted_time_fracs(meta, args.features_dir, args.heads, device)

    gt = np.clip(meta["accident_time"] / meta["duration"].clip(lower=1e-3), 0, 1)
    rows = [{"row": r, "kind": "gt", "center_frac": float(gt.iloc[r])} for r in range(len(meta))]
    rows += [{"row": r, "kind": "pred", "center_frac": t} for r, t in sorted(pred.items())]
    index = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    index.to_csv(os.path.join(args.out, "index.csv"), index=False)
    print(f"{len(index)} windows, about {len(index) * len(OFFSETS) * SIZE * SIZE * 3 / 1e9:.1f} GB", flush=True)

    frames = np.lib.format.open_memmap(os.path.join(args.out, "frames.npy"), mode="w+", dtype=np.uint8,
                                       shape=(len(index), len(OFFSETS), SIZE, SIZE, 3))
    loader = DataLoader(WindowFrames(index, meta, args.root), batch_size=4, shuffle=False,
                        num_workers=args.num_workers, prefetch_factor=2 if args.num_workers else None)
    done, t0 = 0, time.time()
    for step, (ids, batch) in enumerate(loader):
        frames[ids.numpy()] = batch.numpy()
        done += len(ids)
        if step % 50 == 0:
            rate = done / (time.time() - t0)
            print(f"{done}/{len(index)} windows ({rate:.1f}/s, eta {(len(index) - done) / max(rate, 1e-6) / 60:.0f} min)",
                  flush=True)
    frames.flush()
    open(os.path.join(args.out, "COMPLETE"), "w").close()
    print("LOC_CACHE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
