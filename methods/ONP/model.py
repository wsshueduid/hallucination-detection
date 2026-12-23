"""Image-only classifier with the reference initialization and parameter layout."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .._probes import configuration, standardize_stats

CFG = configuration(__file__)


class ONP(nn.Module):
    """The 128 features are split into two groups of 64 for checkpoint parity."""

    def __init__(self):
        super().__init__()
        # Match the reference RNG consumption. Only the last 68 of these 132
        # weight columns survive, including 4 columns fed constant zeros.
        width = CFG["hidden_dim"]
        first = nn.Linear(132, width)
        self.balanced = nn.Sequential(
            first, nn.ReLU(), nn.Dropout(CFG["dropout"]), nn.Linear(width, 1)
        )
        first.weight = nn.Parameter(first.weight.detach()[:, 64:].clone())
        first.in_features = 68
        self.add = nn.Parameter(torch.zeros(width, 64))
        for name, width in (("mean", 68), ("scale", 68), ("dm", 64), ("ds", 64)):
            values = torch.zeros(width) if name in ("mean", "dm") else torch.ones(width)
            self.register_buffer(name, values)

    def calibrate(self, x, d, support):
        mean, sd = standardize_stats(x[support, :64])
        self.mean[:64], self.scale[:64] = mean, sd
        self.dm, self.ds = standardize_stats(d[support])

    def forward(self, x, d):
        z = self.balanced[0]((x - self.mean) / self.scale) + F.linear(
            (d - self.dm) / self.ds, self.add
        )
        for layer in list(self.balanced.children())[1:]:
            z = layer(z)
        return z.squeeze(1)


def inputs(z, device):
    if z.ndim != 2 or z.shape[1] != 128:
        raise ValueError("Expected 128 PCA coordinates")
    x = torch.from_numpy(np.column_stack((z[:, :64], np.zeros((len(z), 4), np.float32))))
    d = torch.from_numpy(np.ascontiguousarray(z[:, 64:]))
    return x.to(device), d.to(device)
