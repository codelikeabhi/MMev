"""Interpolate a fitted readout only near supported frozen representations."""

from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F


class Support(nn.Module):
    """One normalized prototype and two similarity cutoffs per group, no stored examples."""

    def __init__(self, scale, centers, bounds, codes):
        super().__init__()
        if (
            scale.ndim != 1
            or centers.ndim != 2
            or centers.shape[1] != scale.shape[0]
            or not 0 < centers.shape[0] <= 1024
            or bounds.shape != (centers.shape[0], 2)
            or codes.shape != (centers.shape[0],)
            or codes.dtype != torch.long
            or any(
                t.dtype != torch.float32 or not t.isfinite().all() for t in (scale, centers, bounds)
            )
            or (scale <= 0).any()
            or (bounds[:, 0] >= bounds[:, 1]).any()
        ):
            raise ValueError("Invalid support tensors")
        self.register_buffer("scale", scale)
        self.register_buffer("centers", centers)
        self.register_buffer("bounds", bounds)
        self.register_buffer("codes", codes)

    @staticmethod
    def code(kind, width):
        # Separate binary Yes/No from choices and ordered ratings of the same width.
        return {"noul": 0, "choice": width, "score": -width}[kind]

    def forward(self, x, codes):
        similarities = F.normalize(x / self.scale) @ self.centers.T
        lo, hi = self.bounds.T
        factors = ((similarities - lo) / (hi - lo)).clamp(0, 1)
        return factors.masked_fill(self.codes != codes[:, None], 0).amax(dim=1, keepdim=True)

    @classmethod
    def fit(cls, x, groups, codes):
        """Estimate coverage without using correct answers, dev data, or test data."""
        by_group = defaultdict(list)
        for i, (group, code) in enumerate(zip(groups, codes.tolist(), strict=True)):
            by_group[group, code].append(i)
        scale = x.square().mean(0).sqrt().clamp_min(0.25)
        normalized = F.normalize(x / scale)
        centers, bounds, keys = [], [], []
        for (_, code), indices in by_group.items():
            if len(indices) < 16:
                continue
            rows = normalized[indices]
            total = rows.sum(0)
            # Leave each example out of the prototype used to score it.
            similarity = (rows * F.normalize(total - rows)).sum(1)
            low, high = similarity.quantile(torch.tensor([0.025, 0.25]))
            centers.append(F.normalize(total, dim=0))
            bounds.append([low.item(), max(low.item() + 1e-4, high.item())])
            keys.append(code)
        if not centers:
            raise ValueError("Not enough examples for support estimation")
        return cls(scale, torch.stack(centers), torch.tensor(bounds), torch.tensor(keys))
