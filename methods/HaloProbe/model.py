"""Two correctness estimators following the LLaVA feature layout in Table 6."""

import numpy as np
import torch
from torch import nn
from .._probes import configuration

CFG = configuration(__file__)


class HaloProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(4102))
        self.register_buffer("scale", torch.ones(4102))
        hidden = CFG["hidden_dim"]
        self.balanced = nn.Sequential(nn.Linear(4102, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.prior = nn.Linear(2, 1)
        nn.init.zeros_(self.prior.weight)
        nn.init.zeros_(self.prior.bias)

    def balanced_logits(self, x):
        return self.balanced((x - self.mean) / self.scale).squeeze(1)

    def prior_logits(self, x):
        return self.prior(x[:, -2:]).squeeze(1)

    def forward(self, x):
        return self.balanced_logits(x).double() + self.prior_logits(x).double()


def inputs(frame, matrix, rows):
    """Append structural features in their original order to the cached statistics."""
    data = frame.iloc[rows]
    occ = np.clip(data.occurrence.to_numpy(dtype=np.int64), 1, 4)
    position = data.position.to_numpy(dtype=np.int64)
    x = np.column_stack((matrix[rows], occ == 1, (occ - 1) / 3, position / 512)).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite HaloProbe input")
    return torch.from_numpy(x)
