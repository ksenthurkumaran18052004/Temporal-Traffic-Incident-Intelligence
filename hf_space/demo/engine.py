"""Local inference: video -> 64 frames -> DINOv2-base features -> 5-model head ensemble.

Frame sampling and preprocessing mirror src/extract_features.py so that the
local result matches what was computed on Quest.
"""
import base64
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from dataset import COLLISION_TYPES  # noqa: E402
from demo_core import ensemble_predict, load_heads  # noqa: E402

NUM_FRAMES = 64
SIZE = 224
THUMB_W = 260


def sample_frames(path):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if total <= 0:
        cap.release()
        raise ValueError("This file could not be read as a video.")
    idx = np.linspace(0, max(total - 1, 0), NUM_FRAMES).astype(int)
    wanted = set(idx.tolist())
    got, cur, last = {}, 0, int(idx.max())
    while cur <= last and cap.grab():
        if cur in wanted:
            ok, frame = cap.retrieve()
            if ok:
                full = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
                thumb = cv2.resize(frame, (THUMB_W, max(1, int(h * THUMB_W / w))), interpolation=cv2.INTER_AREA)
                got[cur] = (full, thumb)
        cur += 1
    cap.release()
    if not got:
        raise ValueError("No frames could be decoded from this video.")
    prev = got[min(got)]
    frames, thumbs = [], []
    for f in idx:
        prev = got.get(int(f), prev)
        frames.append(prev[0])
        thumbs.append(prev[1])
    fracs = (idx / max(total - 1, 1)).astype(np.float32)
    duration = total / fps if fps > 0 else None
    return np.stack(frames), thumbs, fracs, duration


class Engine:
    def __init__(self, bundle_dir, batch=16):
        from transformers import AutoModel

        torch.set_num_threads(os.cpu_count() or 1)  # fastest setting measured on this laptop
        self.backbone = AutoModel.from_pretrained("facebook/dinov2-base").eval()
        self.heads = load_heads(os.path.join(bundle_dir, "heads.pt"))
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.batch = batch

    @torch.no_grad()
    def features(self, frames_u8):
        out = []
        for i in range(0, len(frames_u8), self.batch):
            x = torch.from_numpy(frames_u8[i:i + self.batch]).permute(0, 3, 1, 2).float() / 255.0
            h = self.backbone(pixel_values=(x - self.mean) / self.std).last_hidden_state
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1))
        # the training cache was stored at half precision, so round the same way
        return torch.cat(out).half().float()

    def predict(self, path, duration=None):
        t0 = time.time()
        frames, thumbs, fracs, video_duration = sample_frames(path)
        feats = self.features(frames)
        res = ensemble_predict(self.heads, feats[None], torch.from_numpy(fracs)[None])
        frame_p = res["frame_p"][0].numpy()
        top = sorted(np.argsort(-frame_p)[:5].tolist())
        key_frames = []
        for i in top:
            ok, buf = cv2.imencode(".jpg", thumbs[i], [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                key_frames.append({"frac": float(fracs[i]), "score": float(frame_p[i]),
                                   "jpg": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()})
        return {
            "probs": res["probs"][0].tolist(),
            "frame_p": frame_p.tolist(),
            "fracs": fracs.tolist(),
            "time_frac": float(res["time_frac"][0]),
            "loc": res["loc"][0].tolist(),
            "duration": duration or video_duration,
            "key_frames": key_frames,
            "classes": COLLISION_TYPES,
            "seconds": round(time.time() - t0, 1),
        }
