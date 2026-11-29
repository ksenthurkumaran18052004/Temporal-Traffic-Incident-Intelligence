import torch
import torch.nn as nn
import torchvision.models as tv_models

NUM_CLASSES = 5

# (use_gru, use_attention) per model name -- a clean 2x2 ablation grid:
#   baseline    = neither (plain frame-average, no temporal reasoning at all)
#   gru_only    = GRU reasons across time, but output is still plain-averaged
#   attn_only   = no recurrence, but a learned per-frame weight replaces averaging
#   temporal    = both: GRU + learned attention pooling (the full proposal model)
MODEL_VARIANTS = {
    "baseline": (False, False),
    "gru_only": (True, False),
    "attn_only": (False, True),
    "temporal": (True, True),
}


class ResNetEncoder(nn.Module):
    """Per-frame feature extractor: ResNet-18 with its classification head removed.

    freeze_backbone=True freezes conv1/bn1/layer1/layer2 (the generic
    low-level visual features) and only fine-tunes layer3/layer4 -- with a
    few hundred real training clips, adapting the whole network risks
    overfitting before it ever learns anything useful.
    """

    def __init__(self, pretrained=True, freeze_backbone=True):
        super().__init__()
        backbone = tv_models.resnet18(
            weights=tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # drop fc
        self.out_dim = 512

        if freeze_backbone:
            frozen_prefixes = ("0.", "1.", "4.", "5.")  # conv1, bn1, layer1, layer2
            for name, param in self.features.named_parameters():
                if name.startswith(frozen_prefixes):
                    param.requires_grad = False

    def forward(self, x):
        # x: [B, C, H, W] -> [B, out_dim]
        feats = self.features(x)
        return feats.flatten(1)


class PredictionHeads(nn.Module):
    """Shared multi-task output heads with dropout for regularization."""

    def __init__(self, in_dim, dropout=0.3):
        super().__init__()
        self.type_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, NUM_CLASSES)
        )
        self.time_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 1), nn.Sigmoid()
        )
        self.location_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 2), nn.Sigmoid()
        )

    def forward(self, pooled):
        return {
            "type_logits": self.type_head(pooled),
            "time": self.time_head(pooled).squeeze(-1),
            "location": self.location_head(pooled),
        }


class AttentionPool(nn.Module):
    """Learns a scalar importance weight per time step and takes a weighted sum.

    Unlike plain mean pooling, this lets the model decide *which frames
    matter most* for the final prediction -- the attention weights are
    inspectable after training (see train.py's attention report).
    """

    def __init__(self, in_dim):
        super().__init__()
        self.score = nn.Linear(in_dim, 1)

    def forward(self, seq):
        # seq: [B, T, D]
        scores = self.score(seq).squeeze(-1)  # [B, T]
        weights = torch.softmax(scores, dim=1)  # [B, T]
        pooled = torch.einsum("bt,btd->bd", weights, seq)
        return pooled, weights


class SequenceModel(nn.Module):
    """ResNet-18 per-frame features -> optional bidirectional GRU -> optional
    learned attention pooling (else plain mean pooling) -> multi-task heads.

    Parameterized so the same class produces all 4 ablation variants in
    MODEL_VARIANTS -- isolating whether the GRU's temporal reasoning,
    the attention-based pooling, or both together are what actually helps.
    """

    def __init__(
        self, use_gru, use_attention, pretrained=True, freeze_backbone=True,
        gru_hidden=256, dropout=0.3,
    ):
        super().__init__()
        self.use_gru = use_gru
        self.use_attention = use_attention

        self.encoder = ResNetEncoder(pretrained=pretrained, freeze_backbone=freeze_backbone)
        feat_dim = self.encoder.out_dim

        if use_gru:
            self.gru = nn.GRU(
                input_size=feat_dim, hidden_size=gru_hidden,
                num_layers=1, batch_first=True, bidirectional=True,
            )
            seq_dim = gru_hidden * 2
        else:
            self.gru = None
            seq_dim = feat_dim

        self.attn_pool = AttentionPool(seq_dim) if use_attention else None
        self.heads = PredictionHeads(seq_dim, dropout=dropout)

    def forward(self, clip, return_attention=False):
        b, t, c, h, w = clip.shape
        feats = self.encoder(clip.view(b * t, c, h, w)).view(b, t, -1)
        seq = self.gru(feats)[0] if self.use_gru else feats

        if self.use_attention:
            pooled, attn_weights = self.attn_pool(seq)
        else:
            pooled = seq.mean(dim=1)
            attn_weights = None

        out = self.heads(pooled)
        if return_attention and attn_weights is not None:
            out["attention"] = attn_weights
        return out


def build_model(name, pretrained=True, freeze_backbone=True):
    if name not in MODEL_VARIANTS:
        raise ValueError(f"Unknown model name: {name} (expected one of {list(MODEL_VARIANTS)})")
    use_gru, use_attention = MODEL_VARIANTS[name]
    return SequenceModel(
        use_gru=use_gru, use_attention=use_attention,
        pretrained=pretrained, freeze_backbone=freeze_backbone,
    )
