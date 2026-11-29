"""Inference shared by the Quest export job and the local demo, so both
compute predictions in exactly the same way."""
import torch

from cached_experiments import SeqHead, predicted_time_frac


def load_heads(path, device="cpu"):
    blob = torch.load(path, map_location=device, weights_only=True)
    heads = []
    for state, mu, sd in zip(blob["states"], blob["mu"], blob["sd"]):
        model = SeqHead(blob["dim"], blob["hidden"], True, 0.3)
        model.load_state_dict(state)
        heads.append((model.to(device).eval(), mu.to(device), sd.to(device)))
    return heads


@torch.no_grad()
def ensemble_predict(heads, feats, fracs):
    """feats [B,T,D] float32, fracs [B,T] -> dict of ensemble outputs.

    Class probabilities, per-frame accident scores and the impact point are
    averaged over the fold models; the time is read from the averaged
    per-frame scores.
    """
    probs, frame_p, loc = 0, 0, 0
    for model, mu, sd in heads:
        out = model((feats - mu) / sd)
        probs = probs + torch.softmax(out["type_logits"], dim=1)
        frame_p = frame_p + torch.softmax(out["frame_logits"], dim=1)
        loc = loc + out["loc"]
    n = len(heads)
    probs, frame_p, loc = probs / n, frame_p / n, loc / n
    time_frac = predicted_time_frac({"frame_logits": torch.log(frame_p + 1e-12)}, fracs, True)
    return {"probs": probs, "frame_p": frame_p, "time_frac": time_frac, "loc": loc}
