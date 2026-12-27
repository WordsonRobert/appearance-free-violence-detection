"""Dense GATConv equivalent to torch_geometric.nn.GATConv (v1 attention) on padded graphs.

Semantics matched to PyG defaults: add_self_loops=True, negative_slope=0.2, bias=True,
attention dropout on the normalised coefficients, concat or mean over heads.
Message direction: edge j -> i (adj[..., i, j] = True means j sends to i), softmax over the
senders j of each receiver i. Padded nodes (mask False) neither send nor receive; their
outputs are zeroed. Pure tensor ops: works under torch.func.vmap.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseGATConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, heads: int = 1, concat: bool = True, dropout: float = 0.0,
                 negative_slope: float = 0.2):
        super().__init__()
        self.h, self.c, self.concat = heads, out_ch, concat
        self.dropout, self.slope = dropout, negative_slope
        self.lin = nn.Linear(in_ch, heads * out_ch, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_ch))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_ch))
        self.bias = nn.Parameter(torch.zeros(heads * out_ch if concat else out_ch))
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [..., N, F], adj [..., N, N] bool (receiver i, sender j), mask [..., N] bool."""
        *lead, n, _ = x.shape
        hx = self.lin(x).view(*lead, n, self.h, self.c)  # [..., N, H, C]
        a_src = (hx * self.att_src).sum(-1)  # [..., N, H]
        a_dst = (hx * self.att_dst).sum(-1)
        e = a_dst.unsqueeze(-2) + a_src.unsqueeze(-3)  # [..., N(i), N(j), H]
        e = F.leaky_relu(e, self.slope)
        eye = torch.eye(n, dtype=torch.bool, device=x.device)
        valid = (adj | eye) & mask.unsqueeze(-1) & mask.unsqueeze(-2)  # self loops for real nodes
        e = e.masked_fill(~valid.unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(e, dim=-2)
        alpha = torch.nan_to_num(alpha, nan=0.0)  # rows of padded nodes are all -inf
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        out = torch.einsum("...ijh,...jhc->...ihc", alpha, hx)
        out = out.reshape(*lead, n, self.h * self.c) if self.concat else out.mean(dim=-2)
        out = out + self.bias
        return out * mask.unsqueeze(-1).to(out.dtype)
