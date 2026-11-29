"""Decode every clip once and cache frozen-backbone features.

For each clip: `--num-frames` frames sampled evenly, features from every
requested backbone for (a) the full frame and (b) a square crop centred on the
ground-truth impact location. The crop is an ORACLE input (it uses the label),
kept only to measure how much localization could help.

Outputs in --out-dir: meta.csv, fracs.npy [N,T] (frame position as a 0-1
fraction of the clip), and {backbone}_{full|crop}.npy [N,T,D] float16.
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
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
COLS = ["source", "video", "split", "type", "accident_time", "center_x", "center_y",
        "x1", "y1", "x2", "y2", "duration"]


def build_meta(real_csv, syn_csv, limit):
    real = pd.read_csv(real_csv)
    syn = pd.read_csv(syn_csv)
    real = real.assign(source="real", video=real["path"], split=real["split_in_distribution"])
    syn = syn.assign(source="synthetic", video=syn["rgb_path"], split="synthetic")
    meta = pd.concat([real[COLS], syn[COLS]], ignore_index=True)
    if limit:
        parts = [meta[meta.split == s].head(limit) for s in ("train", "test", "synthetic")]
        meta = pd.concat(parts, ignore_index=True)
    return meta


class ClipDataset(Dataset):
    def __init__(self, meta, root, num_frames, crop_frac):
        self.meta = meta.reset_index(drop=True)
        self.root = root
        self.T = num_frames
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
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = np.linspace(0, max(total - 1, 0), self.T).astype(int)
        wanted = set(idx.tolist())
        last = int(idx.max())

        got = {}
        cur = 0
        while cur <= last and cap.grab():
            if cur in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    full = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                    crop = cv2.resize(
                        self._crop(frame, row["center_x"], row["center_y"]),
                        (SIZE, SIZE), interpolation=cv2.INTER_AREA,
                    )
                    got[cur] = (full, crop)
            cur += 1
        cap.release()

        blank = np.zeros((SIZE, SIZE, 3), np.uint8)
        prev = (blank, blank)
        fulls, crops = [], []
        for f in idx:
            prev = got.get(int(f), prev)
            fulls.append(prev[0])
            crops.append(prev[1])

        return {
            "full": torch.from_numpy(np.stack(fulls)),
            "crop": torch.from_numpy(np.stack(crops)),
            "frac": torch.from_numpy((idx / max(total - 1, 1)).astype(np.float32)),
        }


def make_backbone(name, device):
    if name == "resnet18":
        import torchvision.models as tvm
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
        m = torch.nn.Sequential(*list(m.children())[:-1]).to(device).eval()
        mean, std = IMAGENET

        def fn(x):
            return m(x).flatten(1)
    elif name in ("dinov2", "dinov2l"):
        from transformers import AutoModel
        repo = {"dinov2": "facebook/dinov2-base", "dinov2l": "facebook/dinov2-large"}[name]
        m = AutoModel.from_pretrained(repo).to(device).eval()
        mean, std = IMAGENET

        def fn(x):
            h = m(pixel_values=x).last_hidden_state
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
    elif name in ("siglip2", "siglip2so400m"):
        from transformers import AutoModel
        repo = {"siglip2": "google/siglip2-base-patch16-224",
                "siglip2so400m": "google/siglip2-so400m-patch14-224"}[name]
        m = AutoModel.from_pretrained(repo).to(device).eval()
        mean, std = HALF

        def fn(x):
            out = m.get_image_features(pixel_values=x)
            return out if torch.is_tensor(out) else out.pooler_output
    elif name == "clipl14":
        from transformers import CLIPModel
        m = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
        mean, std = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)

        def fn(x):
            out = m.get_image_features(pixel_values=x)
            return out if torch.is_tensor(out) else out.pooler_output
    else:
        raise ValueError(f"unknown backbone {name}")

    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def run(frames_u8):
        x = frames_u8.permute(0, 3, 1, 2).float() / 255.0
        return fn((x - mean_t) / std_t)

    with torch.no_grad():
        dim = run(torch.zeros(1, SIZE, SIZE, 3, dtype=torch.uint8, device=device)).shape[-1]
    return run, dim


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--real-csv", default="ACCIDENT/dataset/metadata-real.csv")
    p.add_argument("--syn-csv", default="ACCIDENT/dataset/metadata-synthetic.csv")
    p.add_argument("--root", default="ACCIDENT/dataset")
    p.add_argument("--out-dir", default="features")
    p.add_argument("--backbones", nargs="+", default=["resnet18", "dinov2", "siglip2"])
    p.add_argument("--num-frames", type=int, default=64)
    p.add_argument("--crop-frac", type=float, default=0.35)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="smoke test: rows per group")
    p.add_argument("--no-shared", action="store_true",
                   help="reuse the existing meta.csv and skip writing meta/fracs (for parallel per-backbone jobs)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    os.makedirs(args.out_dir, exist_ok=True)

    if args.no_shared:
        meta = pd.read_csv(os.path.join(args.out_dir, "meta.csv"))
    else:
        meta = build_meta(args.real_csv, args.syn_csv, args.limit)
        meta.to_csv(os.path.join(args.out_dir, "meta.csv"), index=False)
    n, T = len(meta), args.num_frames
    print(f"{n} clips, {T} frames each, device={device}", flush=True)

    backbones, arrays = {}, {}
    for name in args.backbones:
        try:
            run, dim = make_backbone(name, device)
        except Exception as e:  # keep going if one model cannot be loaded
            print(f"[skip] {name}: {e}", flush=True)
            continue
        backbones[name] = run
        for kind in ("full", "crop"):
            path = os.path.join(args.out_dir, f"{name}_{kind}.npy")
            arrays[(name, kind)] = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float16, shape=(n, T, dim))
        print(f"loaded {name} (dim {dim})", flush=True)
    if not backbones:
        raise SystemExit("no backbone could be loaded")

    fracs = np.zeros((n, T), np.float32)
    loader = DataLoader(
        ClipDataset(meta, args.root, T, args.crop_frac), batch_size=2,
        shuffle=False, num_workers=args.num_workers, prefetch_factor=2 if args.num_workers else None,
    )

    pos, t0 = 0, time.time()
    for step, batch in enumerate(loader):
        b = batch["full"].shape[0]
        for kind in ("full", "crop"):
            frames = batch[kind].to(device, non_blocking=True).reshape(b * T, SIZE, SIZE, 3)
            for name, run in backbones.items():
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    feats = torch.cat([run(frames[i:i + 256]) for i in range(0, b * T, 256)])
                arrays[(name, kind)][pos:pos + b] = feats.float().cpu().numpy().astype(np.float16).reshape(b, T, -1)
        fracs[pos:pos + b] = batch["frac"].numpy()
        pos += b
        if step % 25 == 0:
            rate = pos / (time.time() - t0)
            print(f"{pos}/{n} clips ({rate:.2f}/s, eta {(n - pos) / max(rate, 1e-6) / 60:.1f} min)", flush=True)

    for arr in arrays.values():
        arr.flush()
    if not args.no_shared:
        np.save(os.path.join(args.out_dir, "fracs.npy"), fracs)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
