"""One picture of every demo clip: the frame at the true crash moment, the
model's call and the correct answer. All clips are shown, hits and misses.

    python demo/make_detection_sheet.py
"""
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.join(HERE, "bundle")
OUT = os.path.join(os.path.dirname(HERE), "figures", "detections_real_clips.png")

samples = json.load(open(os.path.join(BUNDLE, "samples.json")))
metrics = json.load(open(os.path.join(BUNDLE, "metrics.json")))
classes = metrics["classes"]
plt.rcParams["font.family"] = "Segoe UI"


def frame_at(path, frac):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target = int(round(min(max(frac, 0), 1) * max(total - 1, 0)))
    frame, cur = None, 0
    while cur <= target and cap.grab():
        ok, f = cap.retrieve()
        if ok:
            frame = f
        cur += 1
    cap.release()
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)


cols, rows = 3, (len(samples) + 2) // 3
fig = plt.figure(figsize=(18, 4.35 * rows + 1.5), dpi=110)
top = 1 - 1.35 / fig.get_figheight()
grid = fig.add_gridspec(rows, cols, left=0.015, right=0.985, top=top, bottom=0.025, hspace=0.34, wspace=0.04)
correct = 0
for i, s in enumerate(samples):
    p = s["prediction"]
    best = max(range(5), key=p["probs"].__getitem__)
    hit = classes[best] == s["true_type"]
    correct += hit
    color = "#1d8a52" if hit else "#c2382f"
    ax = fig.add_subplot(grid[i // cols, i % cols])
    ax.imshow(frame_at(os.path.join(BUNDLE, "videos", s["file"]), s["true_time"] / s["duration"]))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(color)
        sp.set_linewidth(5)
    ax.add_patch(Rectangle((0, 1.0), 1, 0.135, transform=ax.transAxes, color=color, clip_on=False))
    ax.text(0.5, 1.067, f"{'CORRECT' if hit else 'WRONG'}:  model says {classes[best].upper()} ({p['probs'][best]:.0%})",
            transform=ax.transAxes, ha="center", va="center", color="white", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"Clip {i + 1}  ·  actual: {s['true_type']}  ·  crash at {s['true_time']:.1f} s, "
                  f"model said {p['time_frac'] * s['duration']:.1f} s", fontsize=12.5, labelpad=7)

fig.text(0.015, 1 - 0.38 / fig.get_figheight(), "What the model detected on real traffic-camera clips",
         fontsize=25, fontweight="bold", va="center")
fig.text(0.015, 1 - 0.85 / fig.get_figheight(),
         f"{len(samples)} test clips drawn at random, 3 per crash type: {correct} correct. "
         f"On all {metrics['n_test']:,} real test clips the accuracy is {metrics['accuracy']:.3f}. "
         "Each picture is the frame at the actual crash moment.  Footage: ACCIDENT benchmark (CC BY-NC-SA 4.0).",
         fontsize=13.5, color="#47525e", va="center")
fig.savefig(OUT, facecolor="white")
print("saved", OUT, "| correct", correct, "of", len(samples))
