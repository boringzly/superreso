from __future__ import annotations

import torch
from torch.nn import functional as F

from data import SCALE


def suppress_periodic_grid(prediction: torch.Tensor, valid_lr: torch.Tensor | None = None) -> torch.Tensor:
    """Estimate a zero-mean 4 × 4 pattern in flat areas and remove it away from strong edges."""
    visible = prediction.clamp(0, 1)
    cell_means = F.avg_pool2d(visible, SCALE)
    largest = F.max_pool2d(cell_means, 3, stride=1, padding=1)
    smallest = -F.max_pool2d(-cell_means, 3, stride=1, padding=1)
    contrast = (largest - smallest).amax(dim=1, keepdim=True)
    estimate_weight = ((.050 - contrast) / .035).clamp(0, 1)
    apply_weight = ((.16 - contrast) / .13).clamp(0, 1)
    if valid_lr is not None:
        neighborhood_valid = F.max_pool2d((~valid_lr).float(), 3, stride=1, padding=1) == 0
        estimate_weight = estimate_weight * neighborhood_valid
        apply_weight = apply_weight * neighborhood_valid

    ramp = F.interpolate(cell_means, scale_factor=SCALE, mode='bilinear', align_corners=False)
    phases = F.pixel_unshuffle(visible - ramp, SCALE).unflatten(1, (visible.size(1), SCALE * SCALE))
    estimate_weight = estimate_weight.unsqueeze(2)
    bias = (phases.clamp(-6 / 255, 6 / 255) * estimate_weight).sum(dim=(-2, -1), keepdim=True)
    bias = bias / estimate_weight.sum(dim=(-2, -1), keepdim=True).clamp_min(20)
    bias = bias - bias.mean(dim=2, keepdim=True)
    correction = (bias * apply_weight.unsqueeze(2)).flatten(1, 2)
    return prediction - F.pixel_shuffle(correction, SCALE)
