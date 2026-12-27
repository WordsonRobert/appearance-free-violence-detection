"""LSTM with nn.LSTM's exact parameterisation and math, written with plain tensor ops so that it
works under torch.func.vmap (aten::lstm has no batching rule). batch_first only.

Gates (PyTorch order): i, f, g, o. h' = o * tanh(c'), c' = f * c + i * g.
Inter-layer dropout as in nn.LSTM (applied to outputs of every layer except the last, training only).
Parameter names match nn.LSTM (weight_ih_l{k}, weight_hh_l{k}, bias_ih_l{k}, bias_hh_l{k}),
so state dicts are interchangeable and equality can be tested.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class VmapLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hidden_size, self.num_layers, self.dropout = hidden_size, num_layers, dropout
        k = 1.0 / math.sqrt(hidden_size)
        for layer in range(num_layers):
            ins = input_size if layer == 0 else hidden_size
            for name, shape in [(f"weight_ih_l{layer}", (4 * hidden_size, ins)),
                                (f"weight_hh_l{layer}", (4 * hidden_size, hidden_size)),
                                (f"bias_ih_l{layer}", (4 * hidden_size,)),
                                (f"bias_hh_l{layer}", (4 * hidden_size,))]:
                p = nn.Parameter(torch.empty(shape))
                nn.init.uniform_(p, -k, k)
                self.register_parameter(name, p)

    def forward(self, x: torch.Tensor):
        """x [B, T, F] -> (out [B, T, H], None)."""
        b, t, _ = x.shape
        h_dim = self.hidden_size
        inp = x
        for layer in range(self.num_layers):
            w_ih = getattr(self, f"weight_ih_l{layer}")
            w_hh = getattr(self, f"weight_hh_l{layer}")
            bias = getattr(self, f"bias_ih_l{layer}") + getattr(self, f"bias_hh_l{layer}")
            xw = inp @ w_ih.T + bias  # [B, T, 4H]
            h = x.new_zeros(b, h_dim)
            c = x.new_zeros(b, h_dim)
            outs = []
            for s in range(t):
                gates = xw[:, s] + h @ w_hh.T
                i, f, g, o = gates.split(h_dim, dim=-1)
                c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
                h = torch.sigmoid(o) * torch.tanh(c)
                outs.append(h)
            inp = torch.stack(outs, dim=1)
            if layer < self.num_layers - 1 and self.dropout > 0:
                inp = F.dropout(inp, self.dropout, self.training)
        return inp, None
