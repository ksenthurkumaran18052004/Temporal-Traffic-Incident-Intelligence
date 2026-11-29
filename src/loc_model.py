"""Impact-point heat-map model: DINOv2 patch grid + frame differences."""
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT = 448          # 448 / 14 = a 32 x 32 patch grid
GRID = 64            # heat map resolution


class ImpactNet(nn.Module):
    """Three frames (before, at, after) share one DINOv2 backbone. The head sees,
    for every patch, the middle frame plus how it changed from the previous
    frame and into the next one, and scores every location."""

    def __init__(self, train_blocks=4, width=256, repo="facebook/dinov2-base"):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(repo)
        dim = self.backbone.config.hidden_size
        for p in self.backbone.parameters():
            p.requires_grad = False
        if train_blocks:
            for block in self.backbone.encoder.layer[-train_blocks:]:
                for p in block.parameters():
                    p.requires_grad = True
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True

        def block(i, o, k):
            return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.GroupNorm(16, o), nn.GELU())

        self.reduce = nn.Sequential(nn.Dropout2d(0.1), block(dim * 3, width, 1), block(width, width, 3))
        self.refine = nn.Sequential(block(width, width // 2, 3), nn.Conv2d(width // 2, 1, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, clips):
        """clips [B,3,3,448,448] in 0-1 -> heat-map logits [B,GRID,GRID]."""
        b = clips.shape[0]
        x = (clips.flatten(0, 1) - self.mean) / self.std
        tokens = self.backbone(pixel_values=x).last_hidden_state[:, 1:]
        side = int(round(tokens.shape[1] ** 0.5))
        grid = tokens.reshape(b, 3, side, side, -1).permute(0, 1, 4, 2, 3)
        prev, mid, nxt = grid[:, 0], grid[:, 1], grid[:, 2]
        feats = torch.cat([mid, mid - prev, nxt - mid], dim=1)
        h = self.reduce(feats)
        h = F.interpolate(h, size=(GRID, GRID), mode="bilinear", align_corners=False)
        return self.refine(h)[:, 0]


def cell_centres(device):
    return (torch.arange(GRID, device=device, dtype=torch.float32) + 0.5) / GRID


def gaussian_maps(points, sx, sy):
    """points [B,2] in 0-1 -> unnormalised Gaussian maps [B,GRID,GRID] (rows = y)."""
    c = cell_centres(points.device)
    gx = torch.exp(-0.5 * ((c[None, :] - points[:, :1]) / sx) ** 2)
    gy = torch.exp(-0.5 * ((c[None, :] - points[:, 1:]) / sy) ** 2)
    return gy[:, :, None] * gx[:, None, :]


def heatmap_loss(logits, points, bw, bh):
    """Cross-entropy to a Gaussian target, plus a term that directly raises the
    expected benchmark score under the predicted distribution."""
    logp = F.log_softmax(logits.flatten(1), dim=1)
    target = gaussian_maps(points, max(0.6 * bw, 1.5 / GRID), max(0.6 * bh, 1.5 / GRID)).flatten(1)
    target = target / target.sum(1, keepdim=True).clamp_min(1e-8)
    ce = -(target * logp).sum(1).mean()
    score_map = gaussian_maps(points, bw, bh).flatten(1)
    expected = (logp.exp() * score_map).sum(1).mean()
    return ce + (1.0 - expected)


def decode_points(probs, bw, bh):
    """The single point with the highest expected benchmark score under probs
    [B,GRID,GRID]: smooth with the metric's own kernel, then take the peak."""
    c = cell_centres(probs.device)
    kx = torch.exp(-0.5 * ((c[:, None] - c[None, :]) / bw) ** 2)
    ky = torch.exp(-0.5 * ((c[:, None] - c[None, :]) / bh) ** 2)
    value = ky @ probs.float() @ kx
    best = value.flatten(1).argmax(1)
    return torch.stack([c[best % GRID], c[best // GRID]], dim=1)


def augment(clips_u8, points, train):
    """clips_u8 [B,3,512,512,3] -> ([B,3,3,448,448] in 0-1, moved points).
    The same random zoom, flip and colour change is applied to all 3 frames."""
    b, device = clips_u8.shape[0], clips_u8.device
    x = clips_u8.permute(0, 1, 4, 2, 3).float() / 255.0
    pts = points.clone()
    theta = torch.zeros(b, 2, 3, device=device)
    if train:
        scale = torch.rand(b, device=device) * 0.4 + 0.6
        lo = torch.maximum(pts - scale[:, None] * 0.9, torch.zeros_like(pts))
        hi = torch.minimum(pts - scale[:, None] * 0.1, (1.0 - scale)[:, None].expand_as(pts))
        hi = torch.maximum(hi, lo)
        lo = torch.minimum(lo, (1.0 - scale)[:, None].expand_as(pts))
        hi = torch.minimum(torch.maximum(hi, lo), (1.0 - scale)[:, None].expand_as(pts))
        origin = lo + torch.rand_like(pts) * (hi - lo)
        pts = (pts - origin) / scale[:, None]
        sign = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)
        pts[:, 0] = torch.where(sign < 0, 1.0 - pts[:, 0], pts[:, 0])
        theta[:, 0, 0] = scale * sign
        theta[:, 1, 1] = scale
        theta[:, 0, 2] = 2 * origin[:, 0] + scale - 1
        theta[:, 1, 2] = 2 * origin[:, 1] + scale - 1
    else:
        theta[:, 0, 0] = 1
        theta[:, 1, 1] = 1
    grid = F.affine_grid(theta.repeat_interleave(3, dim=0), (b * 3, 3, INPUT, INPUT), align_corners=False)
    x = F.grid_sample(x.flatten(0, 1), grid, mode="bilinear", padding_mode="border", align_corners=False)
    x = x.reshape(b, 3, 3, INPUT, INPUT)
    if train:
        gain = torch.rand(b, 1, 1, 1, 1, device=device) * 0.4 + 0.8
        shift = torch.rand(b, 1, 1, 1, 1, device=device) * 0.16 - 0.08
        x = ((x - 0.5) * gain + 0.5 + shift).clamp(0, 1)
    return x, pts
