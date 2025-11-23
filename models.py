from __future__ import annotations

import math
from typing import List

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

class CoordMLP(nn.Module):
    def __init__(self, hidden, layers, use_fourier, fourier_bands, max_freq):

        super().__init__()
        self.use_fourier = use_fourier and fourier_bands > 0
        if self.use_fourier:
            freqs = torch.logspace(
                0.0, math.log2(max(max_freq, 2.0)), steps=fourier_bands, base=2.0
            )
            self.register_buffer("freqs", freqs)
            input_dim = 2 + fourier_bands * 4  # sin/cos per axis
        else:
            self.register_buffer("freqs", torch.empty(0))
            input_dim = 2

        modules: List[nn.Module] = []
        for idx in range(layers):
            in_features = input_dim if idx == 0 else hidden
            modules.append(nn.Linear(in_features, hidden))
            modules.append(nn.GELU())
        modules.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*modules)

    def encode(self, coords):
        if not self.use_fourier:
            return coords
        freqs = self.freqs.to(coords.device)
        expanded = coords.unsqueeze(-1) * freqs  # (N, 2, bands)
        sin = torch.sin(math.pi * expanded)
        cos = torch.cos(math.pi * expanded)
        encoded = torch.cat(
            [coords, sin.reshape(coords.size(0), -1), cos.reshape(coords.size(0), -1)],
            dim=-1,
        )
        return encoded

    def forward(self, coords):
        return self.net(self.encode(coords))