"""L0 model: the original GAT-LSTM architecture (docs/OLD_REPO_AUDIT.md), dense/batched.

Per frame: DenseGATConv(10->32, 2 heads, concat) -> LayerNorm -> ELU -> dropout 0.3 ->
DenseGATConv(64->32, 1 head) -> LayerNorm -> ELU -> masked mean over nodes.
Sequence: 2-layer LSTM(32, dropout 0.3) -> last step -> Linear(32,16) -> ReLU -> Dropout(0.4)
-> Linear(16, 2). Output: 2 logits; P(violent) = softmax[..., 1].
Note: LayerNorm is applied to padded nodes too, but they are re-masked before pooling.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from .dense_gat import DenseGATConv
from .vmap_lstm import VmapLSTM


class L0GatLstm(nn.Module):
    def __init__(self, in_dim: int = 10, hidden: int = 32, heads: int = 2, p_gat: float = 0.3,
                 p_lstm: float = 0.3, p_cls: float = 0.4):
        super().__init__()
        self.p_gat = p_gat
        self.gat1 = DenseGATConv(in_dim, hidden, heads=heads, concat=True, dropout=p_gat)
        self.ln1 = nn.LayerNorm(hidden * heads)
        self.gat2 = DenseGATConv(hidden * heads, hidden, heads=1, concat=False, dropout=p_gat)
        self.ln2 = nn.LayerNorm(hidden)
        self.lstm = VmapLSTM(hidden, hidden, num_layers=2, dropout=p_lstm)  # == nn.LSTM, vmap-safe
        self.cls = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Dropout(p_cls), nn.Linear(16, 2))

    def forward(self, x, adj, mask):
        """x [B,T,N,F], adj [B,T,N,N] bool, mask [B,T,N] bool -> logits [B,2]."""
        h = F.elu(self.ln1(self.gat1(x, adj, mask)))
        h = F.dropout(h, self.p_gat, self.training)
        h = F.elu(self.ln2(self.gat2(h, adj, mask)))
        m = mask.unsqueeze(-1).to(h.dtype)
        g = (h * m).sum(-2) / m.sum(-2).clamp_min(1.0)  # [B,T,H]
        out, _ = self.lstm(g)
        return self.cls(out[:, -1])
