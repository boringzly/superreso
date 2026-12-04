from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from data import SCALE


def bicubic_rgb(lr: torch.Tensor) -> torch.Tensor:
    # The source visible channels are blue, green and red in that order.
    rgb = lr[:, [2, 1, 0]].clamp(0, 1)
    return F.interpolate(rgb, scale_factor=SCALE, mode='bicubic', align_corners=False)


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
                                    nn.Conv2d(width, width, 3, padding=1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.layers(features) * .1


class SatelliteSR(nn.Module):
    def __init__(self, width: int = 64, blocks: int = 16):
        super().__init__()
        self.head = nn.Conv2d(4, width, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)),
                                  nn.Conv2d(width, width, 3, padding=1))
        self.up = nn.Sequential(nn.Conv2d(width, width * 4, 3, padding=1), nn.PixelShuffle(2),
                                nn.ReLU(inplace=True), nn.Conv2d(width, 3 * 4, 3, padding=1), nn.PixelShuffle(2))
        nn.init.zeros_(self.up[-2].bias)
        nn.init.normal_(self.up[-2].weight, std=.001)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        initial = self.head(lr - .5)
        return bicubic_rgb(lr) + self.up(self.body(initial) + initial)


def aligned_gradient_loss(residual, target, edge_mask):
    luminance = target.new_tensor((.2126, .7152, .0722))[None, :, None, None]
    errors = (residual * luminance).sum(dim=1)
    reference = (target * luminance).sum(dim=1)
    mask = edge_mask.repeat_interleave(SCALE, dim=-2).repeat_interleave(SCALE, dim=-1).bool()
    horizontal = mask[..., :-1] & mask[..., 1:]
    vertical = mask[..., :-1, :] & mask[..., 1:, :]
    losses = []
    for axis, valid in ((-1, horizontal), (-2, vertical)):
        contrast = torch.diff(reference, dim=axis).abs()
        weight = (1 + (20 * contrast).clamp(max=3)) * valid
        # Avoid a disproportionate gradient update when only a small corner of a crop is aligned.
        losses.append((torch.diff(errors, dim=axis).abs() * weight).sum()
                      / weight.sum().clamp_min(.15 * valid.numel()))
    return (losses[0] + losses[1]) / 2


def robust_loss(prediction: torch.Tensor, target: torch.Tensor, edge_weight: float, edge_mask=None) -> torch.Tensor:
    residual = prediction.float() - target.float()
    pixel = (residual.square() + 1e-6).sqrt().mean()
    if not edge_weight:
        return pixel
    if edge_mask is not None:
        return pixel + edge_weight * aligned_gradient_loss(residual, target.float(), edge_mask)
    horizontal = residual[..., 1:] - residual[..., :-1]
    vertical = residual[..., 1:, :] - residual[..., :-1, :]
    return pixel + edge_weight * (horizontal.abs().mean() + vertical.abs().mean()) / 2


def make_model(config: dict, pretrained=None) -> nn.Module:
    architecture = config.get('architecture', 'residual')
    if architecture == 'residual':
        return SatelliteSR(width=config['width'], blocks=config['blocks'])
    if architecture == 'frair':
        from frair import FraIRSatelliteSR
        return FraIRSatelliteSR(adapter_rank=config['adapter_rank'], pretrained=pretrained)
    raise ValueError(f'Unsupported architecture: {architecture}')
