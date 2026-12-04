from __future__ import annotations

import torch
from torch.nn import functional as F

from data import SCALE


class StrongEdges:
    """Match strong aerial edges with a tolerance of two HR pixels."""

    def __init__(self, device):
        self.luminance = torch.tensor((.2126, .7152, .0722), device=device)[None, :, None, None]
        kernel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device) / 8
        self.sobel = torch.stack((kernel, kernel.T))[:, None]

    def magnitude(self, rgb):
        inner = rgb[..., SCALE:-SCALE, SCALE:-SCALE]
        gray = (inner.float().clamp(0, 1) * self.luminance).sum(dim=1, keepdim=True)
        return F.conv2d(gray, self.sobel).square().sum(dim=1, keepdim=True).sqrt()

    def reference(self, hr):
        magnitude = self.magnitude(hr)
        threshold = torch.quantile(magnitude.flatten(1), .90, dim=1).clamp_min(2 / 255)[:, None, None, None]
        edges = magnitude >= threshold
        near_edges = F.max_pool2d(edges.float(), 5, stride=1, padding=2).bool()
        return threshold, edges, near_edges

    def scores(self, prediction, reference):
        threshold, edges, near_edges = reference
        pred = self.magnitude(prediction) >= threshold
        near_pred = F.max_pool2d(pred.float(), 5, stride=1, padding=2).bool()
        precision = (pred & near_edges).flatten(1).sum(1) / pred.flatten(1).sum(1).clamp_min(1)
        recall = (edges & near_pred).flatten(1).sum(1) / edges.flatten(1).sum(1).clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
        return torch.stack((precision.sum(), recall.sum(), f1.sum()))
