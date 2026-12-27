"""PersonGraphNet: one architecture for ladder rungs L1-L4 (D-021); a rung changes only the input columns.

Input (dense, padded): node [B,T,K,F] (float16 ok), edge [B,T,K,K,E], nmask [B,T,K] bool, tmask [B,T] bool.
1. Standardise with train-set statistics (buffers), clamp to +-5, zero padded nodes.
2. Node MLP F->d. Edge MLP E->d_e.
3. Per-slot temporal block (slot = track identity): h_t += MLP([h_{t-1}, h_t, h_{t+1}]) (identity edges).
4. L interaction layers per frame: GATv2-style attention over present persons with edge features
   (self-loop included), residual + LayerNorm, then another temporal block.
5. Readout: masked attention pooling + masked mean over all (frame, slot) nodes -> MLP -> 2 logits.
   An empty clip (no tracks) pools to zeros and is scored from the bias (kept and scored, SAP §11).
Pure tensor ops: vmap-safe (torch.func).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    def __init__(self, d: int, p: float):
        super().__init__()
        self.lin = nn.Linear(3 * d, d)
        self.ln = nn.LayerNorm(d)
        self.p = p

    def forward(self, h, m):
        """h [B,T,K,d], m [B,T,K,1] float."""
        prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        nxt = torch.cat([h[:, 1:], torch.zeros_like(h[:, :1])], 1)
        u = F.gelu(self.lin(torch.cat([prev, h, nxt], -1)))
        return self.ln(h + F.dropout(u, self.p, self.training)) * m


class EdgeGATv2(nn.Module):
    def __init__(self, d: int, de: int, heads: int, p: float):
        super().__init__()
        self.h, self.c, self.p = heads, d // heads, p
        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.we = nn.Linear(de, d, bias=False)
        self.att = nn.Parameter(torch.empty(heads, d // heads))
        self.wv = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.ln = nn.LayerNorm(d)
        nn.init.xavier_uniform_(self.att)

    def forward(self, h, e, nm, m, adj=None):
        """h [B,T,K,d], e [B,T,K,K,de], nm [B,T,K] bool, m [B,T,K,1] float; adj [B,T,K(i),K(j)] bool restricts the
        senders j of receiver i (A-002 multiverse edge rule; None = all present pairs, the main specification)."""
        B, T, K, d = h.shape
        q = self.wq(h).view(B, T, K, 1, self.h, self.c)
        k = self.wk(h).view(B, T, 1, K, self.h, self.c)
        ee = self.we(e).view(B, T, K, K, self.h, self.c)
        s = (F.leaky_relu(q + k + ee, 0.2) * self.att).sum(-1)  # [B,T,K(i),K(j),H]
        eye = torch.eye(K, dtype=torch.bool, device=h.device)
        valid = nm.unsqueeze(-1) & nm.unsqueeze(-2) | (eye & nm.unsqueeze(-1))
        if adj is not None:
            valid = valid & (adj | eye)
        s = s.masked_fill(~valid.unsqueeze(-1), float("-inf"))
        a = torch.nan_to_num(torch.softmax(s, dim=-2), nan=0.0)
        a = F.dropout(a, self.p, self.training)
        v = self.wv(h).view(B, T, 1, K, self.h, self.c) + ee
        msg = (a.unsqueeze(-1) * v).sum(-3).reshape(B, T, K, d)
        return self.ln(h + F.dropout(self.out(F.gelu(msg)), self.p, self.training)) * m


class PersonGraphNet(nn.Module):
    def __init__(self, f_in: int, e_in: int, node_mu, node_sd, edge_mu, edge_sd, d: int = 64, de: int = 16,
                 layers: int = 2, heads: int = 4, p: float = 0.2):
        super().__init__()
        self.register_buffer("node_mu", torch.as_tensor(node_mu, dtype=torch.float32))
        self.register_buffer("node_sd", torch.as_tensor(node_sd, dtype=torch.float32))
        self.register_buffer("edge_mu", torch.as_tensor(edge_mu, dtype=torch.float32))
        self.register_buffer("edge_sd", torch.as_tensor(edge_sd, dtype=torch.float32))
        self.p = p
        self.enc = nn.Sequential(nn.Linear(f_in, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.eenc = nn.Sequential(nn.Linear(e_in, de), nn.GELU())
        self.t0 = TemporalBlock(d, p)
        self.gat = nn.ModuleList([EdgeGATv2(d, de, heads, p) for _ in range(layers)])
        self.tb = nn.ModuleList([TemporalBlock(d, p) for _ in range(layers)])
        self.pool = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 2))

    def forward(self, node, edge, nmask, tmask):
        nm = nmask & tmask.unsqueeze(-1)
        m = nm.unsqueeze(-1).to(torch.float32)
        x = ((node.float() - self.node_mu) / self.node_sd).clamp(-5, 5) * m
        pm = (nm.unsqueeze(-1) & nm.unsqueeze(-2)).unsqueeze(-1).to(torch.float32)
        ex = ((edge.float() - self.edge_mu) / self.edge_sd).clamp(-5, 5) * pm
        h = self.enc(x) * m
        e = self.eenc(ex)
        h = self.t0(h, m)
        for g, t in zip(self.gat, self.tb):
            h = t(g(h, e, nm, m), m)
        s = self.pool(h).squeeze(-1).masked_fill(~nm, float("-inf"))  # [B,T,K]
        B = s.shape[0]
        w = torch.nan_to_num(torch.softmax(s.reshape(B, -1), -1), nan=0.0).view_as(s).unsqueeze(-1)
        att = (w * h).sum((1, 2))
        mean = (h * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1.0)
        return self.head(torch.cat([att, mean], -1))


class NodeDeepSets(nn.Module):
    """Node-only DeepSets baseline (MASTER_PLAN 2.4): phi per (frame, person) node, masked mean + max pooling over
    all nodes, rho MLP. No edges, no person-person attention, no temporal identity links. Same inputs/standardisation
    as PersonGraphNet (edges are accepted and ignored so the training code is shared)."""

    def __init__(self, f_in: int, e_in: int, node_mu, node_sd, edge_mu, edge_sd, d: int = 64, de: int = 16,
                 layers: int = 2, heads: int = 4, p: float = 0.2):
        super().__init__()
        self.register_buffer("node_mu", torch.as_tensor(node_mu, dtype=torch.float32))
        self.register_buffer("node_sd", torch.as_tensor(node_sd, dtype=torch.float32))
        self.phi = nn.Sequential(nn.Linear(f_in, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.rho = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 2))

    def forward(self, node, edge, nmask, tmask):
        nm = nmask & tmask.unsqueeze(-1)
        m = nm.unsqueeze(-1).to(torch.float32)
        x = ((node.float() - self.node_mu) / self.node_sd).clamp(-5, 5) * m
        h = self.phi(x) * m
        mean = h.sum((1, 2)) / m.sum((1, 2)).clamp_min(1.0)
        mx = h.masked_fill(~nm.unsqueeze(-1), -1e4).amax((1, 2))
        mx = torch.where(nm.any(-1).any(-1, keepdim=True), mx, torch.zeros_like(mx))
        return self.rho(torch.cat([mean, mx], -1))
