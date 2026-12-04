from __future__ import annotations

import torch
from torch import nn

from third_party.swinir.network_swinir import SwinIR


class FourierRecomposition(nn.Module):
    """Input-space reparameterization of the shared linear FraIR operator."""

    def __init__(self, channels: int, rank: int):
        super().__init__()
        self.basis = nn.Parameter(torch.empty(channels, rank))
        self.scale = nn.Parameter(torch.zeros(rank))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.gate = nn.Parameter(torch.tensor(.1))
        nn.init.orthogonal_(self.basis)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # A shared real channel map commutes with the FFT over the token axis.
        # The DC term is represented directly as a spatially constant bias.
        reduced = (tokens @ self.basis) * self.scale
        update = reduced @ self.basis.T + self.bias
        return tokens + self.gate * update


class FraIRSatelliteSR(nn.Module):
    def __init__(self, adapter_rank=4, pretrained=None):
        super().__init__()
        self.backbone = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.,
                               depths=(6, 6, 6, 6), embed_dim=60, num_heads=(6, 6, 6, 6),
                               mlp_ratio=2., upsampler='pixelshuffledirect', resi_connection='1conv',
                               drop_path_rate=0.)
        if pretrained is not None:
            weights = torch.load(pretrained, map_location='cpu', weights_only=True)
            self.backbone.load_state_dict(weights['params'], strict=True)
        self.backbone.requires_grad_(False)
        for group in self.backbone.layers:
            for block in group.residual_group.blocks:
                block.norm1 = nn.Sequential(block.norm1, FourierRecomposition(60, adapter_rank))
                block.norm2 = nn.Sequential(block.norm2, FourierRecomposition(60, adapter_rank))
        self.spectral = nn.Conv2d(4, 3, kernel_size=1)
        self.rgb = nn.Conv2d(3, 3, kernel_size=1)
        with torch.no_grad():
            self.spectral.weight.zero_()
            self.spectral.bias.zero_()
            self.spectral.weight[0, 2, 0, 0] = 1
            self.spectral.weight[1, 1, 0, 0] = 1
            self.spectral.weight[2, 0, 0, 0] = 1
            self.rgb.weight.copy_(torch.eye(3).view(3, 3, 1, 1))
            self.rgb.bias.zero_()

    def train_reconstruction_only(self):
        self.requires_grad_(False)
        self.backbone.upsample.requires_grad_(True)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        rgb = self.spectral(lr).clamp(0, 1)
        return self.rgb(self.backbone(rgb))
