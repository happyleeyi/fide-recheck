"""The denoiser: the Transformer of the released FIDE code (Code/model.py) without the
block-maximum input. hidden_dim = 64 and 8 attention layers with one head are the values
of the released code."""
import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """As in the released FIDE code: half linear, half sinusoidal."""

    def __init__(self, dim, max_value):
        super().__init__()
        self.max_value = max_value
        linear_dim = dim // 2
        periodic_dim = dim - linear_dim
        scale = torch.exp(-2 * torch.arange(0, periodic_dim).float() * math.log(max_value) / periodic_dim)
        shift = torch.zeros(periodic_dim)
        shift[::2] = 0.5 * math.pi
        self.register_buffer("scale", scale)
        self.register_buffer("shift", shift)
        self.linear_proj = nn.Linear(1, linear_dim)

    def forward(self, t):                       # t: (..., 1)
        periodic = torch.sin(t * self.scale + self.shift)
        linear = self.linear_proj(t / self.max_value)
        return torch.cat([linear, periodic], -1)


class Denoiser(nn.Module):
    def __init__(self, seq_len, max_i, hidden_dim=64, num_layers=8):
        super().__init__()
        self.t_enc = PositionalEncoding(hidden_dim, max_value=1)        # time step within the window
        self.i_enc = PositionalEncoding(hidden_dim, max_value=max_i)    # diffusion step
        self.input_proj = nn.Linear(1, hidden_dim)
        self.proj = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU())
        self.enc_att = nn.ModuleList(
            [nn.MultiheadAttention(hidden_dim, num_heads=1, batch_first=True) for _ in range(num_layers)])
        self.output_proj = nn.Linear(hidden_dim, 1)
        self.register_buffer("t", torch.arange(1, seq_len + 1, dtype=torch.float32).view(1, seq_len, 1))

    def forward(self, x, i):
        """x: (B, T) noised windows. i: (B,) diffusion step of each window. Returns (B, T)."""
        b, t = x.shape
        h = self.input_proj(x.unsqueeze(-1))
        te = self.t_enc(self.t.expand(b, t, 1))
        ie = self.i_enc(i.float().view(b, 1, 1).expand(b, t, 1))
        h = self.proj(torch.cat([h, te, ie], -1))
        for att in self.enc_att:
            y, _ = att(h, h, h, need_weights=False)
            h = h + torch.relu(y)
        return self.output_proj(h).squeeze(-1)
