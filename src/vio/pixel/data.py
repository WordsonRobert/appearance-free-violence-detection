"""Frame-cache dataset for the pixel baselines (reference models; consume pixels).

Frames come from caches/frames/<key>/<stem>.npz (32 frames per clip, short side 256, JPEG; extract_frames.py).
A model takes T of them (uniform subsample) at crop size S.
Train augmentation ("strong augmentation", DG parity with pose-noise on the geometric side): one random resized crop
(scale 0.5-1, ratio 3/4-4/3) and one horizontal flip per clip (same for all frames), colour jitter (brightness,
contrast, saturation 0.4; hue 0.1) per clip, random temporal offset of the uniform subsample. Eval: resize short
side to S*256/224 and centre crop S.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def frames_cache(root: Path, ds: str) -> Path:
    c = []
    for m in (root / "caches/frames").glob("*/meta.json"):
        j = json.loads(m.read_text())
        if j.get("dataset") == ds:
            c.append((j["created_at"], m.parent))
    if not c:
        raise FileNotFoundError(f"no frames cache for {ds}")
    return sorted(c)[-1][1]


def load_jpegs(path: Path) -> list[np.ndarray]:
    import cv2

    z = np.load(path)
    jpg, off = z["jpg"], z["off"]
    return [cv2.imdecode(jpg[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[:, :, ::-1] for i in range(len(off) - 1)]  # RGB


class LazyJpegs:
    """Frames of one clip npz, decoded on access (decode only the frames a model samples). fr[j] == load_jpegs()[j]."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.jpg, self.off = z["jpg"], z["off"]
        self._c = {}

    def __len__(self):
        return len(self.off) - 1

    def __getitem__(self, i):
        import cv2

        i = int(i)
        if i not in self._c:
            self._c[i] = cv2.imdecode(self.jpg[self.off[i]:self.off[i + 1]], cv2.IMREAD_COLOR)[:, :, ::-1]
        return self._c[i]


def pick(n: int, t: int, offset: float = 0.0) -> np.ndarray:
    """t indices uniformly over n frames; offset in [0,1) shifts the grid by a fraction of one step (train jitter)."""
    if n <= 0:
        return np.zeros(t, np.int64)
    pos = (np.arange(t) + 0.5 + (offset - 0.5)) * n / t
    return np.clip(np.floor(pos).astype(np.int64), 0, n - 1)


class ClipFrames(torch.utils.data.Dataset):
    def __init__(self, root: Path, clip_ids: list[str], labels: np.ndarray, t: int, size: int, mean, std,
                 train: bool, seed: int = 0):
        self.root, self.ids, self.y = root, list(clip_ids), np.asarray(labels)
        self.t, self.size, self.train = t, size, train
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        self.dirs = {}
        self.seed = seed
        self.epoch = 0

    def _dir(self, ds):
        if ds not in self.dirs:
            self.dirs[ds] = frames_cache(self.root, ds)
        return self.dirs[ds]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        import cv2

        cid = self.ids[i]
        fr = LazyJpegs(self._dir(cid.split(":")[0]) / (cid.replace(":", "__") + ".npz"))
        rng = np.random.default_rng([self.seed, self.epoch, i]) if self.train else None
        idx = pick(len(fr), self.t, rng.random() if self.train else 0.5)
        if len(fr) == 0:
            x = torch.zeros(self.t, 3, self.size, self.size)
            return x, int(self.y[i]), i
        h, w = fr[int(idx[0])].shape[:2]  # all frames of a clip share one size
        S = self.size
        if self.train:
            area = h * w * rng.uniform(0.5, 1.0)
            ar = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
            cw = int(min(w, round(np.sqrt(area * ar))))
            ch = int(min(h, round(np.sqrt(area / ar))))
            x0, y0 = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
            flip = rng.random() < 0.5
            b, c, s_ = (rng.uniform(0.6, 1.4) for _ in range(3))
            hue = rng.uniform(-0.1, 0.1)
        else:
            sc = (S * 256 / 224) / min(h, w)
            nh, nw = round(h * sc), round(w * sc)
            y0, x0 = (nh - S) // 2, (nw - S) // 2
        out = []
        for j in idx:
            f = fr[j]
            if self.train:
                f = cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (S, S), interpolation=cv2.INTER_LINEAR)
                if flip:
                    f = f[:, ::-1]
                f = f.astype(np.float32) / 255.0
                f = f * b
                f = (f - f.mean()) * c + f.mean()
                g = f.mean(-1, keepdims=True)
                f = (f - g) * s_ + g
                if hue:
                    hsv = cv2.cvtColor(np.clip(f, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
                    hsv[..., 0] = (hsv[..., 0] + hue * 360) % 360
                    f = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                f = np.clip(f, 0, 1)
            else:
                f = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)[y0:y0 + S, x0:x0 + S].astype(np.float32) / 255
            out.append(torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1))
        x = (torch.stack(out) - self.mean) / self.std  # [T, 3, S, S]
        return x, int(self.y[i]), i
