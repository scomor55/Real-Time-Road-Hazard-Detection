"""Models that read the history step by step, and attention over neighbours.

All of them take the same flat input vector as the MLP, laid out as
``[history sequence (T x C) | static features (S) | neighbours (K x Cn)]``
(see :func:`src.training.data.model_data`), turn the history into one vector
(the *encoding*) and pass it, with the static features and the neighbour
summary, to the same :class:`~src.models.mlp.Head` as the MLP:

* ``gru`` / ``lstm``: recurrent network; the encoding is its state after the last step ("now");
* ``cnn``: causal 1D convolutions with growing dilation (a small TCN); the
  encoding is the output at the last step, which sees the whole history;
* ``transformer``: self-attention between the history steps (with a learned
  position embedding); the encoding is the output at the last step;
* ``flat``: one fully connected layer over the flattened history (an MLP
  encoder, used to give the MLP the same neighbour attention).

Neighbours (optional): every neighbour's features go through a small MLP, and
the encoding of our road user asks, through attention, which neighbours matter.
A learned "nobody" entry is always present, so a road user without neighbours
still gets a defined summary.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.mlp import Head

ENCODERS = ("gru", "lstm", "cnn", "transformer", "flat")


class CausalConv(nn.Module):
    """Conv1d that only looks at the current and earlier steps (padding on the left)."""

    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (N, C, T)
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCN(nn.Module):
    """Stack of causal convolutions with dilation 1, 2, 4, ... and residual connections."""

    def __init__(self, c_in: int, size: int, layers: int, kernel: int = 3, dropout: float = 0.0):
        super().__init__()
        self.inp = nn.Conv1d(c_in, size, 1)
        self.convs = nn.ModuleList(CausalConv(size, size, kernel, 2 ** i) for i in range(layers))
        self.drop = nn.Dropout(dropout)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:        # (N, T, C) -> (N, size)
        h = self.inp(seq.transpose(1, 2))
        for conv in self.convs:
            h = h + self.drop(torch.relu(conv(h)))
        return h[:, :, -1]


class NeighbourAttention(nn.Module):
    """Summary of the neighbours, weighted by attention from our road user's encoding."""

    def __init__(self, n_features: int, size: int, heads: int = 4):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, size), nn.ReLU(), nn.Linear(size, size))
        self.nobody = nn.Parameter(torch.zeros(1, 1, size))
        self.query = nn.Linear(size, size)
        self.attn = nn.MultiheadAttention(size, heads, batch_first=True)

    def forward(self, h: torch.Tensor, nb: torch.Tensor, return_weights: bool = False):
        present = nb[..., 0] > 0.5                                           # (N, K)
        keys = torch.cat([self.nobody.expand(len(nb), 1, -1), self.embed(nb)], 1)
        ignore = torch.cat([torch.zeros_like(present[:, :1]), ~present], 1)  # True = not a neighbour
        out, w = self.attn(self.query(h)[:, None], keys, keys, key_padding_mask=ignore,
                           need_weights=return_weights)
        return (out[:, 0], w[:, 0]) if return_weights else out[:, 0]


class SequenceNet(nn.Module):
    def __init__(self, encoder: str, seq_shape, n_static: int, nb_shape=None, size: int = 128, layers: int = 1,
                 hidden=(256, 256), dropout: float = 0.0, fut_steps: int = 50, modes: int = 1, heads: int = 4):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"unknown encoder {encoder!r}, expected one of {ENCODERS}")
        self.kind = encoder
        self.t, self.c = seq_shape
        self.n_static = n_static
        self.nb_shape = tuple(nb_shape) if nb_shape else None
        if encoder in ("gru", "lstm"):
            rnn = nn.GRU if encoder == "gru" else nn.LSTM
            self.encoder = rnn(self.c, size, num_layers=layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        elif encoder == "cnn":
            self.encoder = TCN(self.c, size, layers, dropout=dropout)
        elif encoder == "transformer":
            self.inp = nn.Linear(self.c, size)
            self.pos = nn.Parameter(torch.randn(self.t, size) * 0.02)
            layer = nn.TransformerEncoderLayer(size, heads, 2 * size, dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(self.t * self.c, size), nn.ReLU())
        self.neighbours = NeighbourAttention(self.nb_shape[1], size, heads) if self.nb_shape else None
        n_head = size + n_static + (size if self.nb_shape else 0)
        self.head = Head(n_head, fut_steps, hidden, dropout, modes)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        if self.kind in ("gru", "lstm"):
            out, _ = self.encoder(seq)
            return out[:, -1]
        if self.kind == "transformer":
            return self.encoder(self.inp(seq) + self.pos)[:, -1]
        return self.encoder(seq)

    def split(self, x: torch.Tensor):
        n_seq = self.t * self.c
        seq = x[:, :n_seq].reshape(-1, self.t, self.c)
        static = x[:, n_seq:n_seq + self.n_static]
        nb = x[:, n_seq + self.n_static:].reshape(-1, *self.nb_shape) if self.nb_shape else None
        return seq, static, nb

    def forward(self, x: torch.Tensor):
        seq, static, nb = self.split(x)
        h = self.encode(seq)
        parts = [h, static]
        if self.neighbours is not None:
            parts.append(self.neighbours(h, nb))
        return self.head(torch.cat(parts, 1))
