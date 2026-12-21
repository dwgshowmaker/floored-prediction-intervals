"""Centre and two-sided error predictors."""

import torch
from torch import nn
from torch.nn import functional as F


class Patch(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(18, 48)
        self.pos = nn.Parameter(torch.randn(1, 9, 48) * 0.02)
        self.layers = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    48, 4, 96, 0.0, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 8))

    def forward(self, x):
        a = self.proj(x.reshape(len(x), 9, 18)) + self.pos
        return self.head(self.layers(a)[:, -1]).view(-1, 2, 4, 1)


def model(name):
    if name == "rossler":
        return Patch()
    return Operator(name)


class Block(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.local = nn.Linear(width, width)
        self.weight = nn.Parameter(torch.randn(modes, 2, width, width) / (2 * width) ** 0.5)

    def forward(self, x, c, s):
        # Positive harmonics of the real DFT and inverse, no Nyquist mode.
        r = (c @ x).transpose(0, 1)
        i = (s @ x).transpose(0, 1)
        w = self.weight
        u = torch.bmm(r, w[:, 0]) - torch.bmm(i, w[:, 1])
        v = torch.bmm(r, w[:, 1]) + torch.bmm(i, w[:, 0])
        part = c.T @ u.transpose(0, 1) + s.T @ v.transpose(0, 1)
        return F.gelu(self.local(x) + part)


class Operator(nn.Module):
    def __init__(self, name):
        super().__init__()
        n, m = (8, 4) if name == "two" else (64, 12)
        angle = (
            -2 * torch.pi * torch.outer(torch.arange(m, dtype=torch.float64), torch.arange(n)) / n
        )
        z = torch.full((m, 1), (2 / n) ** 0.5, dtype=torch.float64)
        z[0] = n**-0.5
        self.register_buffer("c", (z * angle.cos()).float())
        self.register_buffer("s", (z * angle.sin()).float())
        self.lift = nn.Linear(16, 24)
        self.blocks = nn.ModuleList([Block(24, m) for _ in range(3)])
        self.out = nn.Sequential(nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 8))

    def forward(self, x):
        y = self.lift(x.transpose(1, 2))
        for layer in self.blocks:
            y = layer(y, self.c, self.s)
        return self.out(y).transpose(1, 2).reshape(len(x), 2, 4, -1)
