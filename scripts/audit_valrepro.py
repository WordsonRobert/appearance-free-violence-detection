"""Validation-reproduction audit (2026-12-24; validation clips only, no test data, no test labels).

frames --out F.npz [--n 30]   : decode + eval-resize (INTER_AREA, short side 256*S/224, centre crop S=224) all frames of
                                the first N RWF val clips with the INSTALLED OpenCV; saves uint8 arrays (env comparison).
cmpframes A.npz B.npz         : per-clip max |diff| of the decoded/resized frames between two environments.
model --run RID --seed K [--model M] --out F.json : on that run's validation clips, compares
   stored        = training-time val_preds (fp32 weights at best epoch, bf16 autocast, batch cfg.batch)
   A  rescored   = fp16 checkpoint -> fp32 net, bf16 autocast, batch cfg.batch            (what --predict-sealed does,
                                                                                            except its batch size)
   A2 rescored again (determinism)            B  same, batch = sealed-time --pred-batch
   C  no autocast (fp32 compute)              D  fp16-rounding emulation: weights + U(-1/2,1/2) fp16 ulp noise, as A
   and reports the distribution (mean, p50, p90, p99, max) of |diff| for each pair.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def stats(d):
    d = np.abs(np.asarray(d))
    return {k: float(v) for k, v in zip(("mean", "p50", "p90", "p99", "max"),
                                         (d.mean(), *np.quantile(d, [0.5, 0.9, 0.99]), d.max()))}


def frames(a):
    import cv2
    import pandas as pd
    m = pd.read_csv(ROOT / "manifests/rwf2000_manifest.csv")
    ids = list(m[(m.split == "val") & m.decode_ok].clip_id)[: a.n]
    fdir = next(p.parent for p in (ROOT / "caches/frames").glob("*/meta.json")
                if json.loads(p.read_text()).get("dataset") == "rwf2000")
    S, out = 224, {}
    for cid in ids:
        z = np.load(fdir / (cid.replace(":", "__") + ".npz"))
        jpg, off = z["jpg"], z["off"]
        fr = [cv2.imdecode(jpg[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[:, :, ::-1] for i in range(len(off) - 1)]
        h, w = fr[0].shape[:2]
        sc = (S * 256 / 224) / min(h, w)
        nh, nw = round(h * sc), round(w * sc)
        y0, x0 = (nh - S) // 2, (nw - S) // 2
        out[cid.replace(":", "__")] = np.stack([cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)[y0:y0 + S, x0:x0 + S]
                                                for f in fr])
        out[cid.replace(":", "__") + "__raw"] = np.stack(fr)
    np.savez_compressed(a.out, cv2_version=np.array(cv2.__version__), **out)
    print(json.dumps({"cv2": cv2.__version__, "clips": len(ids)}))


def cmpframes(a):
    A, B = np.load(a.a), np.load(a.b)
    raw, res = [], []
    for k in A.files:
        if k == "cv2_version":
            continue
        d = int(np.abs(A[k].astype(int) - B[k].astype(int)).max())
        (raw if k.endswith("__raw") else res).append(d)
    r = {"a_cv2": str(A["cv2_version"]), "b_cv2": str(B["cv2_version"]), "clips": len(res),
         "decoded_jpeg_max_abs_diff_per_clip": raw, "resized_input_max_abs_diff_per_clip": res,
         "all_identical": max(raw + res) == 0}
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if "per_clip" not in k},), "max raw", max(raw), "max resized", max(res))


def model(a):
    import pandas as pd
    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    from vio.data.protocols import protocol_split
    from vio.integrity.rundirs import find_run_dir
    from vio.pixel.data import ClipFrames
    from vio.pixel.models import SPECS, build
    run = find_run_dir(ROOT, a.run)
    cfg = json.loads((run / "config.json").read_text())
    M = cfg["model"]
    _, _, va = protocol_split(cfg["protocol"])
    vp = pd.read_parquet(run / "val_preds.parquet")
    ref = vp[vp.seed == a.seed].set_index("clip_id").loc[va, "prob"].to_numpy()
    st = torch.load(run / f"ckpt_seed{a.seed}.pt", map_location="cpu", weights_only=True)
    sp = SPECS[M]
    ds = ClipFrames(ROOT, va, np.zeros(len(va), int), sp["t"], sp["size"], sp["mean"], sp["std"], train=False)
    torch.backends.cudnn.benchmark = False

    def score(state, batch, autocast=True):
        net = build(M).cuda()
        net.load_state_dict({k: v.to("cuda", dtype=net.state_dict()[k].dtype) for k, v in state.items()})
        net.eval()
        ld = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4)
        out = np.zeros(len(va))
        with torch.no_grad():
            for x, _, i in ld:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                    out[i.numpy()] = torch.softmax(net(x.cuda()).float(), -1)[:, 1].cpu().numpy()
        return out

    g = torch.Generator().manual_seed(0)
    noisy = {}
    for k, v in st.items():
        if v.is_floating_point():
            v16 = v.to(torch.float16)
            ulp = torch.from_numpy(np.asarray(np.spacing(np.abs(v16.numpy())), dtype=np.float32).reshape(v.shape))
            noisy[k] = v16.float() + (torch.rand(v.shape, generator=g) - 0.5) * ulp
        else:
            noisy[k] = v
    A = score(st, cfg["batch"])
    A2 = score(st, cfg["batch"])
    B = score(st, a.pred_batch)
    C = score(st, cfg["batch"], autocast=False)
    D = score(noisy, cfg["batch"])
    res = {"run": a.run, "seed": a.seed, "model": M, "n_val": len(va), "train_batch": cfg["batch"],
           "pred_batch": a.pred_batch,
           "stored_vs_A(rescore,train batch)": stats(A - ref),
           "A_vs_A2(determinism)": stats(A - A2),
           "A_vs_B(batch size)": stats(A - B),
           "A_vs_C(bf16 autocast vs fp32)": stats(A - C),
           "A_vs_D(fp16 weight-rounding emulation)": stats(A - D),
           "stored_vs_B(as --predict-sealed)": stats(B - ref)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("frames")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=30)
    p = sub.add_parser("cmpframes")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", required=True)
    p = sub.add_parser("model")
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pred-batch", type=int, default=8)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"frames": frames, "cmpframes": cmpframes, "model": model}[a.cmd](a)
