"""Check that this laptop reproduces the predictions computed on Quest.

    demo/.venv/Scripts/python.exe demo/verify.py
"""
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from engine import HERE, Engine  # noqa: E402

bundle = os.path.join(HERE, "bundle")
samples = json.load(open(os.path.join(bundle, "samples.json")))
engine = Engine(bundle)

same_type, correct_live, max_prob_gap, time_gaps, seconds = 0, 0, 0.0, [], []
for i, s in enumerate(samples):
    live = engine.predict(os.path.join(bundle, "videos", s["file"]), s["duration"])
    saved = s["prediction"]
    top_live = max(range(5), key=live["probs"].__getitem__)
    top_saved = max(range(5), key=saved["probs"].__getitem__)
    gap = max(abs(a - b) for a, b in zip(live["probs"], saved["probs"]))
    t_gap = abs(live["time_frac"] - saved["time_frac"]) * s["duration"]
    same_type += top_live == top_saved
    correct_live += live["classes"][top_live] == s["true_type"]
    max_prob_gap = max(max_prob_gap, gap)
    time_gaps.append(t_gap)
    seconds.append(live["seconds"])
    print(f"clip {i + 1:2d}: true={s['true_type']:9s} laptop={live['classes'][top_live]:9s} "
          f"quest={live['classes'][top_saved]:9s} prob gap={gap:.3f} time gap={t_gap:.2f}s ({live['seconds']}s)", flush=True)

print(f"\nSame predicted type as Quest: {same_type}/{len(samples)} | largest probability gap {max_prob_gap:.3f} "
      f"| mean time gap {sum(time_gaps) / len(time_gaps):.2f}s | correct on these clips: {correct_live}/{len(samples)} "
      f"| mean run time {sum(seconds) / len(seconds):.1f}s")
