"""POST HOC (after unblinding; exploratory, Family 4): image corruptions for the pixel baselines (T9).

python scripts/post_corruptions.py [--models videomae_b x3d_s mnv2_bilstm] [--specs ...] [--batch 4]

Pre-declared before any result was looked at (2026-12-27):
- Models/cells: the selected configuration of VideoMAE-B, X3D-S and MobileNetV2-BiLSTM on RWF and the 4 LODO
  protocols. SUBSET (affordability on the 6 GB laptop GPU): only the seed-0 checkpoint of each cell (k = 1), all test
  clips (RWF official test 400; LODO target sets 392/1996/1000/404). Further subset declared on 2026-12-27 after
  timing the clean pass (VideoMAE-B 4.7 clips/s on the shared laptop GPU = ~15 min per corruption setting) and before
  any corruption result: VideoMAE-B is run at severity 2 of each corruption only (+ clean); X3D-S and
  MobileNetV2-BiLSTM run the full grid.
- Corruptions, applied to every decoded cache frame (short side 256) before the model's eval resize/centre-crop:
    gauss_noise : additive N(0, sigma^2) on [0,1] pixels, sigma = 0.04 / 0.08 / 0.16 (severity 1/2/3), per frame
    gauss_blur  : cv2.GaussianBlur, sigma = 1 / 2 / 4 px
    motion_blur : horizontal line kernel, length 5 / 9 / 15 px
    jpeg        : re-encode at JPEG quality 30 / 15 / 5
    occlusion   : one black square per clip (same location in all frames), area 10 / 20 / 40 % of the frame
  RNG per clip: numpy default_rng([20261213, crc32(clip_id), crc32(spec)]).
- Spec "none" = clean frames (sanity: must reproduce the sealed seed-0 test predictions within the pixel tolerance).
Outputs results/post/corruptions/<model>__<spec>.json (+ preds parquet); one ledger entry (kind post_corruptions)
when the whole grid is done. Resumable.
"""
import argparse
import json
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

SEED = 20261213
MODELS = ["videomae_b", "x3d_s", "mnv2_bilstm"]
PROTOS = ["rwf", "lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]
SEV = {"gauss_noise": (0.04, 0.08, 0.16), "gauss_blur": (1, 2, 4), "motion_blur": (5, 9, 15), "jpeg": (30, 15, 5),
       "occlusion": (0.10, 0.20, 0.40)}
SPECS = ["none"] + [f"{k}:{i + 1}" for k in SEV for i in range(3)]
GRID = {"videomae_b": ["none"] + [f"{k}:2" for k in SEV], "x3d_s": SPECS, "mnv2_bilstm": SPECS}
OUT = ROOT / "results/post/corruptions"
OUT.mkdir(parents=True, exist_ok=True)


def corrupt(f: np.ndarray, spec: str, rng, occ=None) -> np.ndarray:
    """f: uint8 RGB HxWx3 -> uint8 RGB."""
    import cv2
    if spec == "none" or spec.startswith("trunc:"):
        return f
    kind, sev = spec.split(":")
    v = SEV[kind][int(sev) - 1]
    if kind == "gauss_noise":
        x = f.astype(np.float32) / 255 + rng.normal(0, v, f.shape).astype(np.float32)
        return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
    if kind == "gauss_blur":
        return cv2.GaussianBlur(f, (0, 0), v)
    if kind == "motion_blur":
        k = np.zeros((v, v), np.float32)
        k[v // 2, :] = 1.0 / v
        return cv2.filter2D(f, -1, k)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", f[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(v)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    if kind == "occlusion":
        y0, x0, s = occ
        g = f.copy()
        g[y0:y0 + s, x0:x0 + s] = 0
        return g
    raise ValueError(spec)


def make_dataset():
    import torch

    from vio.pixel.data import LazyJpegs, frames_cache, pick

    class CorruptFrames(torch.utils.data.Dataset):
        """vio.pixel.data.ClipFrames eval branch with a frame corruption (or truncation 'trunc:<f>': only the first
        ceil(f*n) cached frames are available) applied before the eval resize/crop. spec 'none' is identical."""

        def __init__(self, ids, t, size, mean, std, spec):
            self.ids, self.t, self.size, self.spec = list(ids), t, size, spec
            self.mean = torch.tensor(mean).view(1, 3, 1, 1)
            self.std = torch.tensor(std).view(1, 3, 1, 1)
            self.dirs = {}

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            import cv2
            cid = self.ids[i]
            ds = cid.split(":")[0]
            if ds not in self.dirs:
                self.dirs[ds] = frames_cache(ROOT, ds)
            fr = LazyJpegs(self.dirs[ds] / (cid.replace(":", "__") + ".npz"))
            n = len(fr)
            if self.spec.startswith("trunc:"):
                n = max(1, int(np.ceil(float(self.spec.split(":")[1]) * n))) if n else 0
            idx = pick(n, self.t, 0.5)
            S = self.size
            if n == 0:
                return torch.zeros(self.t, 3, S, S), i
            rng = np.random.default_rng([SEED, zlib.crc32(cid.encode()), zlib.crc32(self.spec.encode())])
            h, w = fr[int(idx[0])].shape[:2]
            occ = None
            if self.spec.startswith("occlusion:"):
                s = int(round(np.sqrt(SEV["occlusion"][int(self.spec[-1]) - 1] * h * w)))
                s = min(s, h, w)
                occ = (int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1)), s)
            sc = (S * 256 / 224) / min(h, w)
            nh, nw = round(h * sc), round(w * sc)
            y0, x0 = (nh - S) // 2, (nw - S) // 2
            out = []
            for j in idx:
                f = corrupt(fr[j], self.spec, rng, occ)
                f = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)[y0:y0 + S, x0:x0 + S].astype(np.float32) / 255
                out.append(torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1))
            return (torch.stack(out) - self.mean) / self.std, i

    return CorruptFrames


def seed0_member(cell):
    for m in cell.members:
        if 0 in m.seeds:
            return m
    raise SystemExit(f"{cell.family} {cell.protocol}: no seed-0 member")


def score(model_name, ckpt, ids, spec, batch, workers):
    import torch

    from vio.pixel.models import SPECS as PS
    from vio.pixel.models import build
    import post_geom_common as P
    sp = PS[model_name]
    P.wait_gpu()
    net = build(model_name).to("cuda")
    st = torch.load(ckpt, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v.to("cuda", dtype=net.state_dict()[k].dtype) for k, v in st.items()})
    net.eval()
    ds = make_dataset()(ids, sp["t"], sp["size"], sp["mean"], sp["std"], spec)
    ld = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    out = np.zeros(len(ids))
    with torch.no_grad():
        for x, i in ld:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out[i.numpy()] = torch.softmax(net(x.to("cuda")).float(), -1)[:, 1].cpu().numpy()
    del net
    torch.cuda.empty_cache()
    return out


def run_grid(models, specs, out_dir: Path, batch: int, workers: int, n_boot: int, kind: str):
    import post_geom_common as P
    from vio.data.protocols import protocol_test
    from vio.eval.assemble import cells
    from vio.integrity.rundirs import find_run_dir
    C = {(c.family, c.protocol): c for c in cells(families=models) if c.selected}
    pid = {p: protocol_test(p) for p in PROTOS}
    lab = {p: P.test_labels(pid[p]) for p in PROTOS}
    grp = {p: P.groups_of(pid[p]) for p in PROTOS}
    for model in models:
        for spec in specs:
            f = out_dir / f"{model}__{spec.replace(':', '_')}.json"
            if f.exists():
                continue
            st = time.time()
            res, rows = {}, []
            for p in PROTOS:
                m = seed0_member(C[(model, p)])
                s = score(model, find_run_dir(ROOT, m.run_id) / "ckpt_seed0.pt", pid[p], spec, batch, workers)
                res[p] = {**P.auroc_ci(lab[p], s, grp[p], n_boot), "k_seeds": 1, "run_id": m.run_id}
                rows.append(pd.DataFrame({"clip_id": pid[p], "seed": 0, "prob": s, "protocol": p}))
            res["P2_mean_lodo_auroc"] = float(np.mean([res[p]["auroc"] for p in PROTOS[1:]]))
            pd.concat(rows).to_parquet(f.with_suffix(".parquet"), index=False)
            P.dump(f, {"model": model, "spec": spec, "results": res, "seconds": round(time.time() - st, 1),
                       "note": f"POST HOC, exploratory (Family 4; {kind}); seed-0 checkpoint only (pre-declared subset)"})
            print(json.dumps({"model": model, "spec": spec, "rwf": round(res["rwf"]["auroc"], 4),
                              "P2": round(res["P2_mean_lodo_auroc"], 4), "seconds": round(time.time() - st, 1)}),
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--specs", nargs="*", help="default: the pre-declared GRID per model")
    ap.add_argument("--batch", type=int, default=1, help="pred batch (GPU cap 800 MB)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for m in a.models:
        run_grid([m], a.specs or GRID[m], OUT, a.batch, a.workers, a.n_boot, "image corruptions")
    need = [OUT / f"{m}__{s.replace(':', '_')}.json" for m in MODELS for s in GRID[m]]
    if all(f.exists() for f in need):
        from vio.integrity import ledger
        from vio.integrity.hashing import sha256_file
        summ = {f.stem: json.loads(f.read_text())["results"] for f in need}
        (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": "post-corruptions", "kind": "post_corruptions", "status": "ok", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": {"models": MODELS, "protocols": PROTOS, "grid": GRID,
                       "subset": "seed-0 checkpoint per cell; VideoMAE-B severity 2 only",
                       "post_hoc": True},
            "outputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(OUT.glob("*")) if p.is_file()}})


if __name__ == "__main__":
    main()
