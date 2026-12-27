"""CIGN-3D flagship (v2 report §B1; D-030), MotionBERT-lift version (D-028).

Input = rung L8 layout: 746 2D columns (person_graph NODE_BLOCKS) + j3d 51, traj3d 3, kin3d 54, obj 8, mbrep 512
(vio.graphs.lift_blocks) = 1374 node columns; edges = L3 2D edges (6).
- Node encoder: separate MLPs for the 2D, canonical-3D + person-object (nearest bat/knife/bottle/chair per hand,
  aggregated per person, D-031) and frozen-MotionBERT parts, summed.
- Edges: L3 edges + contact/physics (CIGN-2D definition, D-025) + facing (does i face j horizontally, from the
  3D shoulder/hip frame; i->j, j->i, product).
- 3 EdgeGATv2 interaction layers with per-slot temporal blocks (identity edges).
- Pair temporal stage: pair states MLP([h_i, h_j, e_ij]); the top-3 ordered pairs by mean contact closeness enter a
  2-layer pre-LN Transformer over time; pair-attention pooling (time x pairs).
- Readout: [node attention pool, node mean, pair pool] -> MLP -> 2 logits. Temperature: fitted post hoc on the
  validation fold by the evaluation code, not here.
- Training-time DG (only when self.training): 2D pose noise + keypoint dropout (as CIGN-2D), 3D joint jitter and
  joint dropout at the same per-clip sigma/rate, random yaw about the vertical axis, track swaps (with prob 0.5 one
  pair of slots exchanges identity from a random frame on), MixStyle on node embeddings. Group-DRO is in the trainer.
Pure tensor ops (no in-place writes, no data-dependent Python control flow): vmap-safe.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..graphs.lift_blocks import LIFT_BLOCKS
from ..graphs.person_graph import NODE_BLOCKS
from .cign2d import CIGN2D, N_CONTACT, contact_edges
from .person_graph_net import EdgeGATv2, TemporalBlock

F2D = sum(NODE_BLOCKS.values())
F3D = LIFT_BLOCKS["j3d"] + LIFT_BLOCKS["traj3d"] + LIFT_BLOCKS["kin3d"]  # 108
FOBJ = LIFT_BLOCKS["obj"]
FREP = LIFT_BLOCKS["mbrep"]
F_IN = F2D + F3D + FOBJ + FREP
N_FACING = 3
TOP_PAIRS = 3
# H36M joints: 0 root, 1 RHip, 4 LHip, 8 thorax, 11 LShoulder, 14 RShoulder
R_HIP, L_HIP, THORAX, L_SH, R_SH = 1, 4, 8, 11, 14


def _rot_y(v, c, s):
    """Rotate [B, ..., 3] vectors about y by per-sample angles with cos c, sin s of shape [B]."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    c = c.reshape((-1,) + (1,) * (x.ndim - 1))
    s = s.reshape((-1,) + (1,) * (x.ndim - 1))
    return torch.stack([c * x + s * z, y, -s * x + c * z], -1)


def facing_edges(node: torch.Tensor, nm: torch.Tensor) -> torch.Tensor:
    """node raw [B,T,K,F_IN], nm [B,T,K] -> [B,T,K,K,3]: toward_ij, toward_ji, product (0 where 3D missing)."""
    j = node[..., F2D:F2D + 51].unflatten(-1, (17, 3))
    across = (j[..., R_SH, :] - j[..., L_SH, :]) + (j[..., R_HIP, :] - j[..., L_HIP, :])
    up = j[..., THORAX, :]  # root-relative: thorax - root
    f = torch.linalg.cross(up, across, dim=-1)
    n = f.norm(dim=-1, keepdim=True)
    has = (n.squeeze(-1) > 1e-4) & nm
    fx = torch.where(has, f[..., 0] / n.squeeze(-1).clamp_min(1e-4), torch.zeros_like(n.squeeze(-1)))
    cx = node[..., 0]  # box centre x (clip-scale units)
    dx = torch.sign(cx.unsqueeze(-2) - cx.unsqueeze(-1))  # [B,T,i,j] sign(x_j - x_i)
    tij = fx.unsqueeze(-1) * dx
    tji = fx.unsqueeze(-2) * (-dx)
    eye = torch.eye(node.shape[2], dtype=torch.bool, device=node.device)
    pair = (has.unsqueeze(-1) & has.unsqueeze(-2) & ~eye).to(node.dtype)
    return torch.stack([tij, tji, tij * tji], -1) * pair.unsqueeze(-1)


EDGE_RULES = ("complete", "knn3", "radius")
BOX_H, EDGE_DIST = 3, 2  # node column of box height, edge column of centre distance (clip-median-height units)


def edge_rule_adj(rule: str, raw: torch.Tensor, edge: torch.Tensor, nm: torch.Tensor):
    """A-002 multiverse edge rule -> adj [B,T,K(i),K(j)] bool (None for 'complete'). kNN-3: each receiver keeps its 3
    nearest present senders by centre distance; radius: keep j for receiver i if dist_ij < 1.5 x h_i."""
    if rule == "complete":
        return None
    K = nm.shape[-1]
    eye = torch.eye(K, dtype=torch.bool, device=nm.device)
    pv = nm.unsqueeze(-1) & nm.unsqueeze(-2) & ~eye
    dist = edge[..., EDGE_DIST]
    if rule == "radius":
        return pv & (dist < 1.5 * raw[..., BOX_H].unsqueeze(-1))
    k = min(3, K - 1)
    d = dist.masked_fill(~pv, float("inf"))
    idx = torch.topk(d, k, dim=-1, largest=False).indices
    adj = torch.zeros_like(pv).scatter_(-1, idx, True)
    return adj & pv


class PairTransformerLayer(nn.Module):
    def __init__(self, d: int, heads: int, p: float):
        super().__init__()
        self.h, self.c, self.p = heads, d // heads, p
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, m):
        """x [B,P,T,d], m [B,P,T] bool."""
        B, P, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, P, T, 3, self.h, self.c).unbind(3)
        s = torch.einsum("bpthc,bpshc->bphts", q, k) / self.c ** 0.5
        s = s.masked_fill(~m[:, :, None, None, :], float("-inf"))
        a = torch.nan_to_num(torch.softmax(s, -1), nan=0.0)
        a = F.dropout(a, self.p, self.training)
        y = torch.einsum("bphts,bpshc->bpthc", a, v).reshape(B, P, T, d)
        x = x + F.dropout(self.o(y), self.p, self.training)
        x = x + F.dropout(self.ff(self.ln2(x)), self.p, self.training)
        return x * m.unsqueeze(-1).to(x.dtype)


class CIGN3D(nn.Module):
    def __init__(self, f_in: int, e_in: int, node_mu, node_sd, edge_mu, edge_sd, d: int = 64, de: int = 16,
                 layers: int = 3, heads: int = 4, p: float = 0.2, aug: bool = True, mixstyle: bool = True,
                 swap_p: float = 0.5, edge_rule: str = "complete"):
        super().__init__()
        assert edge_rule in EDGE_RULES, edge_rule
        self.edge_rule = edge_rule
        assert f_in == F_IN, f"CIGN3D needs the L8 layout ({F_IN} node columns)"
        for k, v in [("node_mu", node_mu), ("node_sd", node_sd), ("edge_mu", edge_mu), ("edge_sd", edge_sd)]:
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        self.p, self.aug, self.mixstyle, self.swap_p = p, aug, mixstyle, swap_p
        self.enc2 = nn.Sequential(nn.Linear(F2D, d), nn.GELU(), nn.Linear(d, d))
        self.enc3 = nn.Sequential(nn.Linear(F3D + FOBJ, d), nn.GELU(), nn.Linear(d, d))
        self.encr = nn.Sequential(nn.Linear(FREP, d), nn.GELU(), nn.Linear(d, d))
        self.ln = nn.LayerNorm(d)
        self.eenc = nn.Sequential(nn.Linear(e_in + N_CONTACT + N_FACING, de), nn.GELU())
        self.t0 = TemporalBlock(d, p)
        self.gat = nn.ModuleList([EdgeGATv2(d, de, heads, p) for _ in range(layers)])
        self.tb = nn.ModuleList([TemporalBlock(d, p) for _ in range(layers)])
        self.pool = nn.Linear(d, 1)
        self.pair = nn.Sequential(nn.Linear(2 * d + de, d), nn.GELU(), nn.Linear(d, d))
        self.ptx = nn.ModuleList([PairTransformerLayer(d, heads, p) for _ in range(2)])
        self.ppool = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 2))

    # ---- training-time augmentation -------------------------------------------------------------------------
    def _aug3d(self, x3, nm):
        """x3 [B,T,K,108] = j3d 51 | traj 3 | kin3d 54 (j3d vel 51 | traj vel 3)."""
        B = x3.shape[0]
        dev = x3.device
        th = (torch.rand(B, device=dev) * 2 - 1) * torch.pi
        c, s = torch.cos(th), torch.sin(th)
        j = _rot_y(x3[..., 0:51].unflatten(-1, (17, 3)), c, s)
        tr = _rot_y(x3[..., 51:54], c, s)
        jv = _rot_y(x3[..., 54:105].unflatten(-1, (17, 3)), c, s)
        tv = _rot_y(x3[..., 105:108], c, s)
        sig = 0.02 + 0.08 * torch.rand(B, 1, 1, 1, 1, device=dev)
        rate = 0.1 + 0.3 * torch.rand(B, 1, 1, 1, 1, device=dev)
        keep = (torch.rand(j.shape[:-1] + (1,), device=dev) >= rate).to(j.dtype)
        j = (j + torch.randn_like(j) * sig) * keep
        jv = jv * keep
        out = torch.cat([j.flatten(-2), tr, jv.flatten(-2), tv], -1)
        return out * nm.unsqueeze(-1).to(out.dtype)

    def _track_swap(self, node, edge, nmask):
        B, T, K = nmask.shape
        dev = node.device
        a = torch.randint(0, K, (B, 1, 1), device=dev)
        b = (a + torch.randint(1, K, (B, 1, 1), device=dev)) % K
        t0 = torch.randint(1, T, (B, 1, 1), device=dev)
        do = torch.rand(B, 1, 1, device=dev) < self.swap_p
        k = torch.arange(K, device=dev).view(1, 1, K)
        t = torch.arange(T, device=dev).view(1, T, 1)
        sw = do & (t >= t0)
        perm = torch.where(sw & (k == a), b, torch.where(sw & (k == b), a, k)).expand(B, T, K)
        node = torch.take_along_dim(node, perm.unsqueeze(-1), 2)
        nmask = torch.take_along_dim(nmask, perm, 2)
        edge = torch.take_along_dim(edge, perm[..., :, None, None], 2)
        edge = torch.take_along_dim(edge, perm[..., None, :, None], 3)
        return node, edge, nmask

    # ---- forward -----------------------------------------------------------------------------------------------
    def forward(self, node, edge, nmask, tmask):
        node, edge = node.float(), edge.float()
        if self.training and self.aug:
            node, edge, nmask = self._track_swap(node, edge, nmask)
        nm = nmask & tmask.unsqueeze(-1)
        m = nm.unsqueeze(-1).to(torch.float32)
        raw = node * m
        if self.training and self.aug:
            r2 = CIGN2D._augment(self, raw[..., :F2D], nm)
            r3 = self._aug3d(raw[..., F2D:F2D + F3D], nm)
            raw = torch.cat([r2, r3, raw[..., F2D + F3D:]], -1)
        ce = contact_edges(raw[..., :F2D], nm)
        fe = facing_edges(raw, nm)
        x = ((raw - self.node_mu) / self.node_sd).clamp(-5, 5) * m
        pm = (nm.unsqueeze(-1) & nm.unsqueeze(-2)).unsqueeze(-1).to(torch.float32)
        ex = ((edge - self.edge_mu) / self.edge_sd).clamp(-5, 5) * pm
        e = self.eenc(torch.cat([ex, ce, fe], -1))
        h = self.ln(self.enc2(x[..., :F2D]) + self.enc3(x[..., F2D:F2D + F3D + FOBJ])
                    + self.encr(x[..., F2D + F3D + FOBJ:])) * m
        if self.training and self.mixstyle:
            h = CIGN2D._mixstyle(self, h, m)
        h = self.t0(h, m)
        adj = edge_rule_adj(self.edge_rule, raw, edge, nm)
        for g, t in zip(self.gat, self.tb):
            h = t(g(h, e, nm, m, adj), m)
        B, T, K, d = h.shape
        s = self.pool(h).squeeze(-1).masked_fill(~nm, float("-inf"))
        w = torch.nan_to_num(torch.softmax(s.reshape(B, -1), -1), nan=0.0).view_as(s).unsqueeze(-1)
        att = (w * h).sum((1, 2))
        mean = (h * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1.0)
        # pair temporal stage
        hi = h.unsqueeze(3).expand(B, T, K, K, d)
        hj = h.unsqueeze(2).expand(B, T, K, K, d)
        ps = self.pair(torch.cat([hi, hj, e], -1))  # [B,T,K,K,d]
        eye = torch.eye(K, dtype=torch.bool, device=h.device)
        pv = nm.unsqueeze(-1) & nm.unsqueeze(-2) & ~eye  # [B,T,K,K]
        pvf = pv.to(torch.float32)
        close = ((3.0 - ce[..., 0]) * pvf).sum(1) / pvf.sum(1).clamp_min(1.0)  # [B,K,K] higher = closer
        anyv = pv.any(1)
        score = torch.where(anyv, close, torch.full_like(close, -1e4)).reshape(B, K * K)
        top = torch.topk(score, TOP_PAIRS, dim=-1).indices  # [B,P]
        seq = ps.permute(0, 2, 3, 1, 4).reshape(B, K * K, T, d)
        seq = torch.take_along_dim(seq, top[:, :, None, None], 1)  # [B,P,T,d]
        sm = torch.take_along_dim(pv.permute(0, 2, 3, 1).reshape(B, K * K, T), top[:, :, None], 1)  # [B,P,T]
        sm = sm & torch.take_along_dim(anyv.reshape(B, K * K), top, 1).unsqueeze(-1)
        z = seq * sm.unsqueeze(-1).to(seq.dtype)
        for layer in self.ptx:
            z = layer(z, sm)
        sp = self.ppool(z).squeeze(-1).masked_fill(~sm, float("-inf"))
        wp = torch.nan_to_num(torch.softmax(sp.reshape(B, -1), -1), nan=0.0).view_as(sp).unsqueeze(-1)
        pair = (wp * z).sum((1, 2))
        return self.head(torch.cat([att, mean, pair], -1))
