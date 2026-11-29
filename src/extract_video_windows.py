"""Motion-aware clip features from video models on windows around the accident.

For every clip and every window (w2 = 2 s, w5 = 5 s centred on the labelled
accident frame, clip = 16 frames spread over the whole video) we feed 16
frames to each video model and keep one feature vector per window, for the
full frame and for a crop around the impact point.

ORACLE WARNING: w2/w5 use the ground-truth accident time and the crop uses the
ground-truth location. They are upper bounds that show whether motion features
help at all; only the `clip` window is usable without labels.

Outputs in --feat-dir: {model}_{window}_{frame|crop}.npy  [N, D] float16,
rows in the same order as meta.csv from extract_features.py.
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

SIZE = 224
T = 16
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIPNORM = ((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758))
WINDOWS = {"w2": 2.0, "w5": 5.0, "clip": None}
KINDS = ("frame", "crop")


def load_meta(feat_dir, real_csv, syn_csv, limit):
    meta = pd.read_csv(os.path.join(feat_dir, "meta.csv"))
    real = pd.read_csv(real_csv)[["path", "accident_frame", "no_frames"]].rename(columns={"path": "video"})
    syn = pd.read_csv(syn_csv)[["rgb_path", "accident_frame", "no_frames"]].rename(columns={"rgb_path": "video"})
    merged = meta.merge(pd.concat([real, syn], ignore_index=True), on="video", how="left")
    assert len(merged) == len(meta) and merged["accident_frame"].notna().all(), "meta/CSV mismatch"
    if limit:
        merged = merged.groupby("split", sort=False).head(limit).reset_index(drop=True)
    return merged


def window_indices(row, total, secs):
    if secs is None:
        return np.linspace(0, total - 1, T).round().astype(int)
    scale = (total - 1) / max(row["no_frames"] - 1, 1)
    center = row["accident_frame"] * scale
    fps = row["no_frames"] / max(row["duration"], 1e-3)
    half = secs / 2 * fps * scale
    start, end = center - half, center + half
    if start < 0:
        end, start = min(end - start, total - 1.0), 0.0
    if end > total - 1:
        start, end = max(start - (end - (total - 1)), 0.0), total - 1.0
    return np.linspace(start, end, T).round().astype(int)


class WindowDataset(Dataset):
    def __init__(self, meta, root, crop_frac):
        self.meta = meta.reset_index(drop=True)
        self.root = root
        self.crop_frac = crop_frac

    def __len__(self):
        return len(self.meta)

    def _crop(self, frame, cx, cy):
        h, w = frame.shape[:2]
        side = max(8, int(self.crop_frac * min(h, w)))
        x0 = int(np.clip(cx * w - side / 2, 0, max(w - side, 0)))
        y0 = int(np.clip(cy * h - side / 2, 0, max(h - side, 0)))
        return frame[y0:y0 + side, x0:x0 + side]

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        cap = cv2.VideoCapture(os.path.join(self.root, row["video"]))
        total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        idx = {name: window_indices(row, total, secs) for name, secs in WINDOWS.items()}
        wanted = set(int(f) for v in idx.values() for f in v)
        last = max(wanted)

        got, cur = {}, 0
        while cur <= last and cap.grab():
            if cur in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    full = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                    crop = cv2.resize(self._crop(frame, row["center_x"], row["center_y"]),
                                      (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                    got[cur] = (full, crop)
            cur += 1
        cap.release()

        keys = np.array(sorted(got))
        blank = np.zeros((SIZE, SIZE, 3), np.uint8)
        out = np.zeros((len(WINDOWS), len(KINDS), T, SIZE, SIZE, 3), np.uint8)
        for wi, name in enumerate(WINDOWS):
            for t, f in enumerate(idx[name]):
                if len(keys):
                    pair = got[int(keys[np.abs(keys - f).argmin()])]
                else:
                    pair = (blank, blank)
                out[wi, 0, t], out[wi, 1, t] = pair
        return torch.from_numpy(out)


def make_model(name, device):
    if name == "videomae":
        from transformers import VideoMAEModel
        m = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics").to(device).eval()
        mean, std = IMAGENET

        def fn(x):
            return m(pixel_values=x).last_hidden_state.mean(1)
    elif name == "xclip":
        from transformers import XCLIPModel
        m = XCLIPModel.from_pretrained("microsoft/xclip-base-patch16").to(device).eval()
        mean, std = CLIPNORM

        def fn(x):
            return m.get_video_features(pixel_values=x[:, ::2])  # X-CLIP uses 8 frames
    elif name == "fake":  # smoke-test stand-in, no download
        mean, std = IMAGENET

        def fn(x):
            return x.mean(dim=(1, 3, 4))
    else:
        raise ValueError(f"unknown model {name}")

    mean_t = torch.tensor(mean, device=device).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 1, 3, 1, 1)

    def run(frames_u8):  # [B,T,H,W,3] uint8 -> [B,D]
        x = frames_u8.permute(0, 1, 4, 2, 3).float() / 255.0
        return fn((x - mean_t) / std_t)

    with torch.no_grad():
        dim = run(torch.zeros(1, T, SIZE, SIZE, 3, dtype=torch.uint8, device=device)).shape[-1]
    return run, dim


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feat-dir", default="features")
    p.add_argument("--root", default="ACCIDENT/dataset")
    p.add_argument("--real-csv", default="ACCIDENT/dataset/metadata-real.csv")
    p.add_argument("--syn-csv", default="ACCIDENT/dataset/metadata-synthetic.csv")
    p.add_argument("--models", nargs="+", default=["videomae", "xclip"])
    p.add_argument("--crop-frac", type=float, default=0.5)
    p.add_argument("--num-workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="smoke test: rows per split")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    meta = load_meta(args.feat_dir, args.real_csv, args.syn_csv, args.limit)
    n = len(meta)
    print(f"{n} clips, windows {list(WINDOWS)}, device={device}", flush=True)

    models, arrays = {}, {}
    for name in args.models:
        try:
            run, dim = make_model(name, device)
        except Exception as e:
            print(f"[skip] {name}: {e}", flush=True)
            continue
        models[name] = run
        for wname in WINDOWS:
            for kname in KINDS:
                arrays[(name, wname, kname)] = np.lib.format.open_memmap(
                    os.path.join(args.feat_dir, f"{name}_{wname}_{kname}.npy"),
                    mode="w+", dtype=np.float16, shape=(n, dim))
        print(f"loaded {name} (dim {dim})", flush=True)
    if not models:
        raise SystemExit("no model could be loaded")

    loader = DataLoader(WindowDataset(meta, args.root, args.crop_frac), batch_size=2, shuffle=False,
                        num_workers=args.num_workers, prefetch_factor=2 if args.num_workers else None)
    pos, t0 = 0, time.time()
    for step, batch in enumerate(loader):
        b = batch.shape[0]
        for wi, wname in enumerate(WINDOWS):
            for ki, kname in enumerate(KINDS):
                frames = batch[:, wi, ki].to(device, non_blocking=True)
                for name, run in models.items():
                    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        feats = run(frames)
                    arrays[(name, wname, kname)][pos:pos + b] = feats.float().cpu().numpy().astype(np.float16)
        pos += b
        if step % 25 == 0:
            rate = pos / (time.time() - t0)
            print(f"{pos}/{n} clips ({rate:.2f}/s, eta {(n - pos) / max(rate, 1e-6) / 60:.1f} min)", flush=True)

    for arr in arrays.values():
        arr.flush()
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
