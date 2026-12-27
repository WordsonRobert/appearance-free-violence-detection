"""3D node blocks (ladder rungs L5, L8) from the lift3d cache, aligned with graph_pg columns.

Blocks appended after the 746 2D node columns:
  j3d    51  root-relative H36M-17 joints / lifted body height (MotionBERT-lite)
  traj3d  3  root trajectory relative to the slot's first valid frame / height
  kin3d  54  per-second backward differences of (j3d, traj3d) over real sampled-frame times
  obj     8  person-object features (vio.graphs.object_feats; L7+), from the objfeat cache
  mbrep 512  frozen DSTformer representation, mean over joints (L8)
Edge block for L7: contact 4 (vio.models.cign2d.contact_edges on the 2D node, precomputed).
"""

from __future__ import annotations

import numpy as np

LIFT_BLOCKS = {"j3d": 51, "traj3d": 3, "kin3d": 54, "obj": 8, "mbrep": 512}
RUNG3D = {
    "L5": (["j3d", "traj3d", "kin3d"], False),
    "L7": (["j3d", "traj3d", "kin3d", "obj"], True),
    "L8": (["j3d", "traj3d", "kin3d", "obj", "mbrep"], True),
}


def lift_nodes(z: dict, blocks: list[str]) -> np.ndarray:
    """z: lift arrays (+ "obj" [N,T,K,8] when the obj block is used). Returns [N, T, K, sum(blocks)] float32,
    zero where the slot is absent (~ok; ok = graph slot present, identical in lift and objfeat caches)."""
    ok = z["ok"].astype(bool)
    pos = np.concatenate([z["j3d"].astype(np.float32), z["traj"].astype(np.float32)], -1)  # [N,T,K,54]
    t = z["tsec"].astype(np.float64)  # [N,T]
    dt = np.diff(t, axis=1)
    dt = np.where(dt > 1e-6, dt, np.nan)[:, :, None, None]
    both = (ok[:, 1:] & ok[:, :-1])[..., None]
    v = (pos[:, 1:] - pos[:, :-1]) / dt
    v = np.where(both & np.isfinite(v), v, 0.0)
    kin = np.concatenate([np.zeros_like(pos[:, :1]), v], 1).astype(np.float32)
    parts = {"j3d": pos[..., :51], "traj3d": pos[..., 51:], "kin3d": kin}
    out = []
    for b in blocks:
        out.append(z["rep"].astype(np.float32) if b == "mbrep" else z["obj"].astype(np.float32) if b == "obj"
                   else parts[b])
    x = np.concatenate(out, -1) * ok[..., None]
    return np.clip(x, -1e4, 1e4).astype(np.float32)


def contact_block(node2d: np.ndarray, nmask: np.ndarray, chunk: int = 256) -> np.ndarray:
    """[N,T,K,746] raw 2D node + [N,T,K] mask -> [N,T,K,K,4] contact edge features (CPU torch, chunked)."""
    import torch

    from vio.models.cign2d import contact_edges
    out = []
    for i in range(0, len(node2d), chunk):
        with torch.no_grad():
            out.append(contact_edges(torch.from_numpy(node2d[i:i + chunk].astype(np.float32)),
                                     torch.from_numpy(nmask[i:i + chunk])).numpy())
    return np.concatenate(out).astype(np.float32)


def build_3d_inputs(G: dict, Z: dict, ncol, ecol, blocks: list[str], with_contact: bool,
                    chunk: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Chunked (over clips) build of the 3D-rung node/edge arrays, float16. Numerically identical to
    concat([node2d[..., ncol] f32, lift_nodes(Z)]) -> f16 and concat([edge[..., ecol] f32, contact_block]) -> f16,
    because every step is per clip; only peak host memory differs (D-039)."""
    n = len(G["node"])
    node = edge = None
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        zc = {k: v[s:e] for k, v in Z.items()}
        nd = np.concatenate([G["node"][s:e][..., ncol].astype(np.float32), lift_nodes(zc, blocks)], -1)
        ed = G["edge"][s:e][..., ecol].astype(np.float32)
        if with_contact:
            ed = np.concatenate([ed, contact_block(G["node"][s:e], G["nmask"][s:e])], -1)
        if node is None:
            node = np.empty((n, *nd.shape[1:]), np.float16)
            edge = np.empty((n, *ed.shape[1:]), np.float16)
        node[s:e], edge[s:e] = nd.astype(np.float16), ed.astype(np.float16)
    return node, edge
