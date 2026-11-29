"""Zero-shot pointing with a large vision-language model (Qwen3-VL).

For each real clip and time window it sees three frames and is asked for the
impact point in the middle one. Nothing is trained. One JSON line per window.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from PIL import Image

PROMPT = (
    "These are three frames from one fixed traffic camera, 0.4 seconds apart, in time order. "
    "A road accident happens at about the time of the second frame: a vehicle hits another vehicle, "
    "an object or the roadside, or loses control. Find the point of impact in the SECOND frame. "
    'Reply with JSON only, in the form {"point_2d": [x, y]}.'
)


def parse_point(text):
    """Qwen3-VL gives coordinates on a 0-1000 scale. Returns (x, y) in 0-1 or None."""
    m = re.search(r"point_2d\W*\[\s*([\d.]+)\s*,\s*([\d.]+)", text) or \
        re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", text)
    if not m:
        return None
    x, y = float(m.group(1)), float(m.group(2))
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return x / 1000.0, y / 1000.0


def whole_number_prod_on_cpu(original):
    """On Quest, multiplying whole numbers together on the GPU (torch.prod, which
    Qwen3-VL uses to count image patches) fails with "CUDA driver error: invalid
    argument". These are tiny tensors, so do that one operation on the CPU."""
    def prod(x, *args, **kwargs):
        if x.is_cuda and not x.is_floating_point() and not x.is_complex():
            return original(x.cpu(), *args, **kwargs).to(x.device)
        return original(x, *args, **kwargs)
    return prod


def main():
    torch.prod = whole_number_prod_on_cpu(torch.prod)
    torch.Tensor.prod = whole_number_prod_on_cpu(torch.Tensor.prod)
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", default="features")
    p.add_argument("--cache", default="loc_cache")
    p.add_argument("--repo", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="runs/vlm")
    p.add_argument("--attn", default="", help="attention implementation, e.g. eager")
    args = p.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    meta = pd.read_csv(os.path.join(args.features_dir, "meta.csv"))
    index = pd.read_csv(os.path.join(args.cache, "index.csv"))
    frames = np.load(os.path.join(args.cache, "frames.npy"), mmap_mode="r")
    use = [i for i, (r, kind) in enumerate(zip(index["row"], index["kind"]))
           if meta.at[int(r), "source"] == "real" and kind in ("gt", "pred")]
    use = use[args.shard::args.num_shards]
    if args.limit:
        use = use[:args.limit]

    processor = AutoProcessor.from_pretrained(args.repo)
    extra = {"attn_implementation": args.attn} if args.attn else {}
    model = AutoModelForImageTextToText.from_pretrained(args.repo, torch_dtype=torch.bfloat16, device_map="cuda",
                                                        **extra).eval()

    os.makedirs(args.out, exist_ok=True)
    suffix = "smoke" if args.limit else f"shard{args.shard}"
    path = os.path.join(args.out, f"{suffix}.jsonl")

    # resume: keep complete replies from an earlier attempt and skip those windows
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                d = json.loads(line)
                done[(d["row"], d["kind"])] = d
            except (ValueError, KeyError):
                pass
    wanted = {(int(index.at[i, "row"]), index.at[i, "kind"]) for i in use}
    done = {k: d for k, d in done.items() if k in wanted}
    total = len(use)
    use = [i for i in use if (int(index.at[i, "row"]), index.at[i, "kind"]) not in done]
    parsed = sum(d["point"] is not None for d in done.values())
    print(f"{suffix}: {total} windows, {len(done)} already done", flush=True)
    with open(path, "w") as f:
        for d in done.values():
            f.write(json.dumps(d) + "\n")
        f.flush()
        for n, i in enumerate(use, 1):
            images = [Image.fromarray(np.array(frames[i, k])) for k in (1, 2, 3)]
            messages = [{"role": "user", "content": [{"type": "image", "image": im} for im in images]
                         + [{"type": "text", "text": PROMPT}]}]
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
            text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            point = parse_point(text)
            parsed += point is not None
            f.write(json.dumps({"row": int(index.at[i, "row"]), "kind": index.at[i, "kind"],
                                "point": point, "raw": text[:200]}) + "\n")
            f.flush()
            if n <= 3 or n % 100 == 0:
                print(f"{n}/{len(use)} parsed={parsed} last reply: {text[:120]!r}", flush=True)
            if n == 20 and parsed < 10:
                raise SystemExit(f"only {parsed}/20 replies contained a point; last reply: {text[:200]!r}")
    if parsed < 0.5 * max(total, 1):
        raise SystemExit(f"only {parsed}/{total} replies contained a point -- check the reply format")
    print(f"VLM_COMPLETE {suffix}: {parsed}/{total} parsed", flush=True)


if __name__ == "__main__":
    main()
