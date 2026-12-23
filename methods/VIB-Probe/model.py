"""VIB-Probe adaptation from the architecture in Section 3.2 and Appendix B."""

import torch
from torch import nn
from torch.nn import functional as F

DIM = 32 * 4096
LATENT = 256


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Linear(LATENT, LATENT),
            nn.LayerNorm(LATENT),
            nn.GELU(),
            nn.Linear(LATENT, LATENT),
        )
        self.norm = nn.LayerNorm(LATENT)

    def forward(self, x):
        return F.gelu(self.norm(x + self.transform(x)))


class VIBProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(DIM, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, LATENT),
            nn.LayerNorm(LATENT),
            nn.GELU(),
            Residual(),
            Residual(),
        )
        self.posterior = nn.Linear(LATENT, 2 * LATENT)
        self.classifier = nn.Linear(LATENT, 1)

    def forward(self, x):
        mu, logvar = self.posterior(self.encoder(x.float())).chunk(2, dim=1)
        z = mu
        if self.training:
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        return self.classifier(z).squeeze(-1), mu, logvar
