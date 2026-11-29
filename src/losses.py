import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):
    """Combined loss: cross-entropy (type) + Smooth L1 (time) + Smooth L1 (location).

    class_weights: optional tensor of per-class weights for the (imbalanced)
    collision-type cross-entropy term -- e.g. inverse class frequency, so the
    model isn't just rewarded for always predicting the majority class.
    """

    def __init__(
        self, type_weight=1.0, time_weight=1.0, location_weight=1.0,
        class_weights=None,
    ):
        super().__init__()
        self.type_weight = type_weight
        self.time_weight = time_weight
        self.location_weight = location_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(self, outputs, batch):
        type_loss = self.ce(outputs["type_logits"], batch["type"])
        time_loss = self.smooth_l1(outputs["time"], batch["time"])
        location_loss = self.smooth_l1(outputs["location"], batch["location"])

        total = (
            self.type_weight * type_loss
            + self.time_weight * time_loss
            + self.location_weight * location_loss
        )
        return total, {
            "type_loss": type_loss.item(),
            "time_loss": time_loss.item(),
            "location_loss": location_loss.item(),
            "total_loss": total.item(),
        }


def compute_class_weights(type_counts):
    """type_counts: dict or list of counts per class index 0..4 (COLLISION_TYPES order).
    Returns inverse-frequency weights normalized to mean 1.0."""
    counts = torch.tensor(type_counts, dtype=torch.float32)
    weights = 1.0 / counts.clamp(min=1)
    weights = weights / weights.mean()
    return weights
