"""Dedup stage 2: DINOv2 clip embeddings (data hygiene; never used by any classifier).

Clip embedding = L2-normalised mean of the CLS embeddings of 8 evenly spaced frames (224x224 resize, ImageNet norm).
Pair similarity = cosine of clip embeddings. Code from the official facebookresearch/dinov2 repo via torch.hub at a
pinned commit; the weights' sha256 is recorded.
"""

from __future__ import annotations

import numpy as np

DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
K = 8


def load_dinov2(name: str = "dinov2_vits14", device: str = "cpu"):
    import torch

    m = torch.hub.load(f"facebookresearch/dinov2:{DINOV2_COMMIT}", name, trust_repo=True)
    return m.eval().to(device)


def preprocess(frames_bgr: list[np.ndarray]) -> np.ndarray:
    import cv2

    out = []
    for f in frames_bgr:
        x = cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
        out.append(((x - MEAN) / STD).transpose(2, 0, 1))
    return np.stack(out)


def clip_embedding(model, frames_bgr: list[np.ndarray], device: str = "cpu") -> np.ndarray:
    import torch

    with torch.no_grad():
        x = torch.from_numpy(preprocess(frames_bgr)).to(device)
        e = model(x).float().cpu().numpy()
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    m = e.mean(0)
    return m / np.linalg.norm(m)


def top_pairs(ids: list[str], emb: np.ndarray, min_cos: float) -> list[tuple[str, str, float]]:
    """All pairs with cosine >= min_cos (upper triangle)."""
    sim = emb @ emb.T
    iu = np.triu_indices(len(ids), k=1)
    s = sim[iu]
    keep = s >= min_cos
    return [(ids[i], ids[j], float(v)) for i, j, v in zip(iu[0][keep], iu[1][keep], s[keep])]
