"""Run the trained heat-map model at the new predicted crash times and combine.

Because the exact crash time is uncertain, besides using the single best time
this also averages the heat maps from the three most likely times, weighted by
how likely each is. The method is chosen ONLY by out-of-fold training clips.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from benchmark_metrics import spatial_similarity
from dataset import COLLISION_TYPES, _kfold_indices
from loc_model import GRID, ImpactNet, augment, decode_points

OFFSETS = (-0.4, 0.0, 0.4)
SIZE = 512


class Windows(Dataset):
    """For one clip, 3 frames around each of several candidate times."""

    def __init__(self, meta, rows, times, root):
        self.meta, self.rows, self.times, self.root = meta, rows, times, root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.meta.iloc[int(self.rows[i])]
        cap = cv2.VideoCapture(os.path.join(self.root, row["video"]))
        total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        duration = max(float(row["duration"]), 1e-3)
        per_second = (total - 1) / duration
        want = []
        for t in self.times[i]:
            centre = min(max(float(t) / duration, 0.0), 1.0) * (total - 1)
            want.append([int(round(min(max(centre + o * per_second, 0), total - 1))) for o in OFFSETS])
        needed, got, cur = {w for ws in want for w in ws}, {}, 0
        while cur <= max(needed) and cap.grab():
            if cur in needed:
                ok, frame = cap.retrieve()
                if ok:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    got[cur] = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            cur += 1
        cap.release()
        keys = np.array(sorted(got))
        blank = np.zeros((SIZE, SIZE, 3), np.uint8)
        clips = np.stack([[got[int(keys[np.abs(keys - w).argmin()])] if len(keys) else blank for w in ws]
                          for ws in want])
        return i, torch.from_numpy(clips)


@torch.no_grad()
def maps_for(models, clips, device, amp):
    """clips [N,3,512,512,3] -> averaged, mirrored heat maps [N,GRID,GRID]."""
    pts = torch.full((len(clips), 2), 0.5, device=device)
    x, _ = augment(clips.to(device), pts, train=False)
    total = 0
    for m in models:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            a = m(x)
            b = m(x.flip(-1)).flip(-1)
        total = total + (torch.softmax(a.float().flatten(1), 1) + torch.softmax(b.float().flatten(1), 1)) / 2
    return (total / len(models)).reshape(-1, GRID, GRID).cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--root", default="ACCIDENT/dataset")
    p.add_argument("--time-dir", default="runs/time")
    p.add_argument("--loc-runs", default="runs/loc")
    p.add_argument("--variant", default="syn", help="the heat-map variant chosen earlier on training clips")
    p.add_argument("--demo-samples", default="demo_bundle/samples.json")
    p.add_argument("--out", default="time_export")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    meta = pd.read_csv(os.path.join(args.features_dir, "meta.csv"))
    xy = meta[["center_x", "center_y"]].to_numpy(np.float32)
    duration = meta["duration"].clip(lower=1e-3).to_numpy(np.float32)
    real = (meta["source"] == "real").to_numpy()
    bw = float((meta.loc[real, "x2"] - meta.loc[real, "x1"]).mean())
    bh = float((meta.loc[real, "y2"] - meta.loc[real, "y1"]).mean())
    real_train = np.where(real & (meta["split"] == "train").to_numpy())[0]
    test_rows = np.where(real & (meta["split"] == "test").to_numpy())[0]

    z = np.load(os.path.join(args.time_dir, "time_pred.npz"))
    at = {int(r): i for i, r in enumerate(z["rows"])}
    if args.smoke:
        real_train = np.array([r for r in real_train if int(r) in at])
        test_rows = np.array([r for r in test_rows if int(r) in at])

    def load(fold):
        m = ImpactNet(train_blocks=0)
        m.load_state_dict(torch.load(os.path.join(args.loc_runs, f"{args.variant}_fold{fold}.pt"),
                                     map_location="cpu", weights_only=True))
        return m.to(device).eval()

    models = [load(f) for f in range(args.n_folds)]
    # each training clip: only the fold model that never saw it; test: all five
    use = {int(r): list(range(args.n_folds)) for r in test_rows}
    for fold in range(args.n_folds):
        val_pos = _kfold_indices(len(real_train), args.n_folds, fold, 42)[1]
        for r in real_train[val_pos]:
            use[int(r)] = [fold]

    rows = np.concatenate([real_train, test_rows])
    # column 0: the old model's time; columns 1-3: the new candidate times
    times = np.stack([np.concatenate([[z["old_time"][at[int(r)]]], z["cand_time"][at[int(r)]]]) for r in rows])
    maps = np.zeros((len(rows), times.shape[1], GRID, GRID), np.float32)
    loader = DataLoader(Windows(meta, rows, times, args.root), batch_size=1 if args.smoke else 4,
                        shuffle=False, num_workers=args.workers, prefetch_factor=2 if args.workers else None)
    done, t0 = 0, time.time()
    for ids, clips in loader:
        ids = ids.numpy()
        groups = {}
        for j, i in enumerate(ids):
            groups.setdefault(tuple(use[int(rows[i])]), []).append(j)
        for folds, js in groups.items():
            flat = clips[js].flatten(0, 1)
            out = maps_for([models[f] for f in folds], flat, device, amp)
            maps[ids[js]] = out.reshape(len(js), times.shape[1], GRID, GRID).numpy()
        done += len(ids)
        if done % 200 < len(ids):
            print(f"{done}/{len(rows)} clips ({done / (time.time() - t0):.2f}/s)", flush=True)

    score = np.stack([z["cand_score"][at[int(r)]] for r in rows])
    maps_t = torch.from_numpy(maps)

    def marginal(power):
        w = torch.from_numpy(score).clamp_min(0) ** power
        w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
        return (maps_t[:, 1:] * w[:, :, None, None]).sum(1)

    methods = {"old time (current demo)": maps_t[:, 0], "new best time": maps_t[:, 1]}
    for power in (1, 2, 4):
        mix = marginal(power)
        methods[f"3 likely times (weight power {power})"] = mix
        for w in (0.25, 0.5):
            methods[f"3 likely times (power {power}) + old time (weight {w})"] = (1 - w) * mix + w * maps_t[:, 0]
    methods["old time + new best time, equal"] = (maps_t[:, 0] + maps_t[:, 1]) / 2

    pos = {int(r): i for i, r in enumerate(rows)}
    train_ix = np.array([pos[int(r)] for r in real_train])
    test_ix = np.array([pos[int(r)] for r in test_rows])
    points, table = {}, []
    for name, m in methods.items():
        pts = decode_points(m / m.sum((1, 2), keepdim=True), bw, bh).numpy()
        points[name] = pts
        table.append({"method": name,
                      "train": spatial_similarity(pts[train_ix], xy[real_train], bw, bh),
                      "test": spatial_similarity(pts[test_ix], xy[test_rows], bw, bh)})
    table.sort(key=lambda e: -e["train"])
    chosen = table[0]["method"]
    centre = spatial_similarity(np.full((len(test_rows), 2), 0.5), xy[test_rows], bw, bh)

    print("\nLOCATION, end to end (sorted by TRAINING out-of-fold score, the only selection rule)")
    print(f"{'method':58s}{'train':>7s}{'TEST':>8s}")
    for e in table:
        print(f"{e['method']:58s}{e['train']:7.3f}{e['test']:8.3f}" + ("  <= chosen" if e["method"] == chosen else ""))
    print(f"{'(image centre)':58s}{'':7s}{centre:8.3f}")

    os.makedirs(args.out, exist_ok=True)
    result = json.load(open(os.path.join(args.time_dir, "time_results.json")))
    result.update(chosen_location=chosen, location_table=table, location_centre_test=centre, mean_box=[bw, bh])
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(result, f, indent=1)

    # new outputs for the demo clips (the demo is only changed after review)
    if os.path.exists(args.demo_samples):
        starts = np.concatenate([[0], np.cumsum(z["step_len"])])
        lookup = {v: i for i, v in enumerate(meta["video"])}
        demo = []
        for s in json.load(open(args.demo_samples)):
            r = lookup[s["source_video"]]
            if r not in pos:
                continue
            i, j = pos[r], at[r]
            heat = methods[chosen][i].reshape(GRID // 2, 2, GRID // 2, 2).sum((1, 3))
            secs = z["step_secs"][starts[j]:starts[j + 1]]
            demo.append({
                "source_video": s["source_video"],
                "time_frac": float(z["cand_time"][j][0] / duration[r]),
                "candidates_sec": [float(v) for v in z["cand_time"][j]],
                "fracs": [round(float(v), 5) for v in secs / duration[r]],
                "frame_p": [round(float(v), 6) for v in z["step_p"][starts[j]:starts[j + 1]]],
                "probs": [float(v) for v in z["types"][j]],
                "classes": COLLISION_TYPES,
                "point": [float(v) for v in points[chosen][i]],
                "heat": np.round((heat / heat.max()).numpy(), 3).tolist(),
            })
        with open(os.path.join(args.out, "demo_update.json"), "w") as f:
            json.dump(demo, f)
        print(f"demo outputs written for {len(demo)} clips")
    print("LOC2_COMPLETE")


if __name__ == "__main__":
    main()
