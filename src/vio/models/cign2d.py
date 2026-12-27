"""CIGN-2D: early 2D flagship (v2 §B1 without 3D/MotionBERT), D-025.

Backbone = PersonGraphNet blocks on all L4 node features and L3 edges, plus:
- contact/physics edges computed on the fly from raw (un-standardised) features (L7, 2D version):
  min distance from j's wrists/ankles to any of i's 17 body keypoints / mean body height, contact flag
  (< CONTACT_THR x height, frozen in the SAP), its frame-to-frame change (limb closing), and the max speed of j's
  wrists/ankles relative to i's centre (units: heights/s). Keypoints with score < 0.3 are ignored.
- pair readout: pair state MLP([h_i, h_j, e_ij]) over valid ordered pairs, attention-pooled over (time, pairs).
- training-time domain-generalisation tools (inside forward, only when self.training):
  pose-noise (Gaussian jitter of relative keypoints, sigma ~ U(0.02, 0.10) box heights) and keypoint dropout
  (rate ~ U(0.1, 0.4)) on the pose blocks; MixStyle (p=0.5, Beta(0.1, 0.1)) on per-clip node-embedding statistics.
Person-object edges and track-swap augmentation are not in this early version (documented in D-025).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..graphs.person_graph import NODE_BLOCKS, block_slices
from .person_graph_net import EdgeGATv2, TemporalBlock

NS = block_slices(NODE_BLOCKS)
EXTREMITIES = [9, 10, 15, 16]  # wrists, ankles (COCO body order)
CONTACT_THR = 0.1
N_CONTACT = 4


def contact_edges(node: torch.Tensor, nm: torch.Tensor) -> torch.Tensor:
    """node raw [B,T,K,746] (float), nm [B,T,K] bool -> [B,T,K(i),K(j),4]."""
    box = node[..., NS["box"]]
    ctr, h = box[..., 0:2], box[..., 3:4].clamp_min(1e-3)
    p17 = node[..., NS["pose17"]]
    rel = p17[..., :34].unflatten(-1, (17, 2))
    sc = p17[..., 34:51]
    pos = ctr.unsqueeze(-2) + rel * h.unsqueeze(-1)  # [B,T,K,17,2] in clip-scale units
    ok = (sc > 0.3) & nm.unsqueeze(-1)
    ext = pos[..., EXTREMITIES, :]  # [B,T,K,4,2]
    ext_ok = ok[..., EXTREMITIES]
    d = (ext.unsqueeze(2).unsqueeze(-2) - pos.unsqueeze(3).unsqueeze(-3)).norm(dim=-1)  # [B,T,i,j,4,17]
    valid = ext_ok.unsqueeze(2).unsqueeze(-1) & ok.unsqueeze(3).unsqueeze(-2)
    big = torch.full_like(d, 1e3)
    dmin = torch.where(valid, d, big).amin((-1, -2))  # [B,T,i,j]
    hh = (h.squeeze(-1).unsqueeze(-1) + h.squeeze(-1).unsqueeze(-2)) / 2
    dn = (dmin / hh).clamp(max=3.0)
    has = valid.any(-1).any(-1)
    dn = torch.where(has, dn, torch.full_like(dn, 3.0))
    flag = (dn < CONTACT_THR).to(dn.dtype)
    ddiff = torch.cat([torch.zeros_like(dn[:, :1]), dn[:, 1:] - dn[:, :-1]], 1)
    hprev = torch.cat([torch.zeros_like(has[:, :1]), has[:, :-1]], 1)
    ddiff = torch.where(has & hprev, ddiff, torch.zeros_like(ddiff))
    kin = node[..., NS["kin17"]]
    vctr = kin[..., 0:2]
    vk = kin[..., 6:40].unflatten(-1, (17, 2))[..., EXTREMITIES, :]  # [B,T,K,4,2]
    rv = (vk.unsqueeze(2) - vctr.unsqueeze(3).unsqueeze(-2)).norm(dim=-1)  # [B,T,i,j,4]
    rv = torch.where(ext_ok.unsqueeze(2), rv, torch.zeros_like(rv)).amax(-1)
    rv = torch.log1p(rv.clamp(max=1e3))
    out = torch.stack([dn, flag, ddiff.clamp(-3, 3), rv], -1)
    eye = torch.eye(node.shape[2], dtype=torch.bool, device=node.device)
    pair = nm.unsqueeze(-1) & nm.unsqueeze(-2) & ~eye
    return out * pair.unsqueeze(-1).to(out.dtype)


class CIGN2D(nn.Module):
    def __init__(self, f_in: int, e_in: int, node_mu, node_sd, edge_mu, edge_sd, d: int = 64, de: int = 16,
                 layers: int = 2, heads: int = 4, p: float = 0.2, aug: bool = True, mixstyle: bool = True):
        super().__init__()
        assert f_in == sum(NODE_BLOCKS.values()), "CIGN2D needs all L4 node columns (raw layout)"
        for k, v in [("node_mu", node_mu), ("node_sd", node_sd), ("edge_mu", edge_mu), ("edge_sd", edge_sd)]:
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        self.p, self.aug, self.mixstyle = p, aug, mixstyle
        self.enc = nn.Sequential(nn.Linear(f_in, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.eenc = nn.Sequential(nn.Linear(e_in + N_CONTACT, de), nn.GELU())
        self.t0 = TemporalBlock(d, p)
        self.gat = nn.ModuleList([EdgeGATv2(d, de, heads, p) for _ in range(layers)])
        self.tb = nn.ModuleList([TemporalBlock(d, p) for _ in range(layers)])
        self.pool = nn.Linear(d, 1)
        self.pair = nn.Sequential(nn.Linear(2 * d + de, d), nn.GELU(), nn.Linear(d, d))
        self.ppool = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 2))

    def _augment(self, node, nm):
        B = node.shape[0]
        sig = 0.02 + 0.08 * torch.rand(B, 1, 1, 1, device=node.device)
        rate = 0.1 + 0.3 * torch.rand(B, 1, 1, 1, device=node.device)
        parts = []
        for name, sl in NS.items():  # blocks are contiguous and in order
            x = node[..., sl]
            if name in ("pose17", "pose133x"):
                nk = 17 if name == "pose17" else 116
                rel, sc, rest = x[..., : 2 * nk], x[..., 2 * nk : 3 * nk], x[..., 3 * nk :]
                keep = (torch.rand(rel.shape[:-1] + (nk,), device=node.device) >= rate).to(rel.dtype)
                rel = (rel + torch.randn_like(rel) * sig) * keep.repeat_interleave(2, -1)
                x = torch.cat([rel, sc * keep, rest], -1)
            parts.append(x)
        return torch.cat(parts, -1) * nm.unsqueeze(-1).to(node.dtype)

    def _mixstyle(self, h, m):
        B = h.shape[0]
        n = m.sum((1, 2)).clamp_min(1.0)  # [B,1]
        mu = (h * m).sum((1, 2)) / n
        var = (((h - mu[:, None, None]) ** 2) * m).sum((1, 2)) / n
        sd = (var + 1e-6).sqrt()
        perm = torch.argsort(torch.rand(B, device=h.device))
        ga = torch._standard_gamma(torch.full((B, 1), 0.1, device=h.device))
        gb = torch._standard_gamma(torch.full((B, 1), 0.1, device=h.device))
        lam = ga / (ga + gb).clamp_min(1e-12)  # Beta(0.1, 0.1)
        apply = (torch.rand(B, 1, device=h.device) < 0.5).to(h.dtype)
        mu2 = lam * mu + (1 - lam) * mu[perm]
        sd2 = lam * sd + (1 - lam) * sd[perm]
        mixed = (h - mu[:, None, None]) / sd[:, None, None] * sd2[:, None, None] + mu2[:, None, None]
        a = apply[:, None, None]
        return (a * mixed + (1 - a) * h) * m

    def forward(self, node, edge, nmask, tmask):
        nm = nmask & tmask.unsqueeze(-1)
        m = nm.unsqueeze(-1).to(torch.float32)
        raw = node.float() * m
        if self.training and self.aug:
            raw = self._augment(raw, nm)
        ce = contact_edges(raw, nm)
        x = ((raw - self.node_mu) / self.node_sd).clamp(-5, 5) * m
        pm = (nm.unsqueeze(-1) & nm.unsqueeze(-2)).unsqueeze(-1).to(torch.float32)
        ex = ((edge.float() - self.edge_mu) / self.edge_sd).clamp(-5, 5) * pm
        e = self.eenc(torch.cat([ex, ce], -1))
        h = self.enc(x) * m
        if self.training and self.mixstyle:
            h = self._mixstyle(h, m)
        h = self.t0(h, m)
        for g, t in zip(self.gat, self.tb):
            h = t(g(h, e, nm, m), m)
        B, T, K, d = h.shape
        s = self.pool(h).squeeze(-1).masked_fill(~nm, float("-inf"))
        w = torch.nan_to_num(torch.softmax(s.reshape(B, -1), -1), nan=0.0).view_as(s).unsqueeze(-1)
        att = (w * h).sum((1, 2))
        mean = (h * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1.0)
        hi = h.unsqueeze(3).expand(B, T, K, K, d)
        hj = h.unsqueeze(2).expand(B, T, K, K, d)
        ps = self.pair(torch.cat([hi, hj, e], -1))
        eye = torch.eye(K, dtype=torch.bool, device=h.device)
        pv = nm.unsqueeze(-1) & nm.unsqueeze(-2) & ~eye
        sp = self.ppool(ps).squeeze(-1).masked_fill(~pv, float("-inf"))
        wp = torch.nan_to_num(torch.softmax(sp.reshape(B, -1), -1), nan=0.0).view_as(sp).unsqueeze(-1)
        pair = (wp * ps).sum((1, 2, 3))
        return self.head(torch.cat([att, mean, pair], -1))
