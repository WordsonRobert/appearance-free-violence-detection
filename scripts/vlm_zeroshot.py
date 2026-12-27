"""VLM zero-shot reference (SAP §2, frozen): Qwen2.5-VL-7B-Instruct, 8 frames uniform over the clip, no system
prompt, the frozen user prompt, score = P(Yes) from the softmax over the next-token logits of "Yes" and "No".

python scripts/vlm_zeroshot.py --protocol rwf --part val        (validation parts only before unblinding)
python scripts/vlm_zeroshot.py --protocol ilodo:hockey:rlvs --part eval

Frames come from the frames cache (32 frames, short side 256); the 8 are vio.pixel.data.pick(n, 8). Needs
transformers >= 4.49 (Qwen2.5-VL); run in the Colab VLM environment (env/colab-vlm-requirements.txt), GPU with
>= 20 GB (bf16). python scripts/vlm_zeroshot.py --protocol lodo:hockey --part test   (after the SAP freeze; sealed, no labels)
--part test: zero-shot, so there is no checkpoint to reproduce; scores vio.data.protocols.protocol_test(protocol),
never reads labels, writes sealed/preds/<run_id>/test_preds.parquet (write-once) plus a transport copy
runs/<run_id>/test_preds.parquet (Colab ships runs/ only; scripts/import_sealed.py moves it into sealed/ after
checking the ledger hash), ledger kind predict_sealed (source_run = run_id).
Writes runs/<run_id>/{config.json, preds.parquet} + ledger (kind vlm_zeroshot) for val/eval parts.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / "caches/weights/hf"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vio.data.protocols import ds_of, labels_for, protocol_eval, protocol_split, protocol_test  # noqa: E402
from vio.data.sealing import write_sealed_preds  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import config_hash, sha256_file  # noqa: E402

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
PROMPT = ("These are frames from a surveillance video, in time order. Is anyone in this video being physically "
          "violent toward another person (fighting, hitting, kicking, pushing or wrestling)? Answer with one word: "
          "Yes or No.")
N_FRAMES = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--part", choices=["val", "eval", "test"], required=True)
    ap.add_argument("--revision", required=True, help="pinned HF commit of the model (recorded in the config)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-gpu-gib", type=float,
                    help="cap GPU memory for weights; the rest of the layers stay on CPU and are streamed to the GPU per "
                         "forward (accelerate offload: same weights, same GPU math, slower). For 22 GB GPUs (D-045).")
    a = ap.parse_args()
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    from vio.pixel.data import frames_cache, load_jpegs, pick

    _, _, va = protocol_split(a.protocol)
    ids = {"val": lambda: va, "eval": lambda: protocol_eval(a.protocol), "test": lambda: protocol_test(a.protocol)}[a.part]()
    if a.limit:
        ids = ids[: a.limit]
    y = None if a.part == "test" else labels_for(ids)  # open labels only (raises on sealed clips); never for test
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    resolved = {"model": MODEL, "revision": a.revision, "prompt": PROMPT, "n_frames": N_FRAMES, "dtype": "bfloat16",
                "protocol": a.protocol, "part": a.part, "limit": a.limit, "transformers": transformers.__version__}
    if a.max_gpu_gib:
        resolved["max_gpu_gib"] = a.max_gpu_gib  # only when set: placement, not method (D-045)
    fm = {f"frames_{d}": sha256_file(frames_cache(ROOT, d) / "meta.json") for d in sorted({ds_of(c) for c in ids})}
    chash = config_hash(commit, resolved, fm, "colab-vlm")
    run_id = f"vlm-qwen25vl7b-{a.protocol.replace(':', '_')}-{a.part}-{chash[:12]}"
    run = ROOT / "runs" / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"config_hash": chash, "git_commit": commit, **resolved}, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    try:
        proc = AutoProcessor.from_pretrained(MODEL, revision=a.revision)
        place = ({"device_map": "auto", "max_memory": {0: f"{a.max_gpu_gib}GiB", "cpu": "48GiB"}} if a.max_gpu_gib
                 else {"device_map": "cuda"})
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, revision=a.revision,
                                                                   torch_dtype=torch.bfloat16, **place).eval()
        tok = proc.tokenizer
        yes, no = tok.encode("Yes", add_special_tokens=False), tok.encode("No", add_special_tokens=False)
        assert len(yes) == 1 and len(no) == 1, (yes, no)
        msgs = [{"role": "user", "content": [{"type": "image"}] * N_FRAMES + [{"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        probs = np.zeros(len(ids))
        for i, c in enumerate(ids):
            fr = load_jpegs(frames_cache(ROOT, ds_of(c)) / f"{c.replace(':', '__')}.npz")
            imgs = [Image.fromarray(fr[j]) for j in pick(len(fr), N_FRAMES)]
            inp = proc(text=[text], images=imgs, return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**inp).logits[0, -1].float()
            probs[i] = torch.softmax(logits[[yes[0], no[0]]], -1)[0].item()
            if (i + 1) % 50 == 0:
                print(f"[vlm] {i + 1}/{len(ids)} {(i + 1) / (time.time() - st):.2f} clips/s", flush=True)
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": run_id,
                      "kind": "predict_sealed" if a.part == "test" else "vlm_zeroshot",
                      "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
                      "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash,
                      "config": resolved, "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    secs = time.time() - st
    if a.part == "test":
        df = pd.DataFrame({"clip_id": ids, "seed": 0, "prob": probs})
        path, h = write_sealed_preds(run_id, df, ROOT)
        (run / "test_preds.parquet").write_bytes(path.read_bytes())
        result = {"n_test": len(ids), "n_members": 1, "seconds": round(secs, 1), "zero_shot": True,
                  "clips_per_s": round(len(ids) / secs, 3), "gpu": torch.cuda.get_device_name(0)}
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": run_id, "kind": "predict_sealed", "status": "ok", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source_run": run_id,
            "config_hash": chash, "config": resolved,
            "outputs": {str(path.relative_to(ROOT)): h, "runs/" + run_id + "/config.json": sha256_file(run / "config.json")},
            "result": result})
        print(json.dumps({"sealed": str(path.relative_to(ROOT)), **result}))
        return
    pd.DataFrame({"clip_id": ids, "prob": probs, "label": y}).to_parquet(run / "preds.parquet", index=False)
    result = {"auroc": round(float(auroc(y, probs)), 6), "n": len(ids), "seconds": round(secs, 1),
              "clips_per_s": round(len(ids) / secs, 3), "gpu": torch.cuda.get_device_name(0)}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": run_id, "kind": "vlm_zeroshot", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash, "config": resolved,
        "outputs": {f: sha256_file(run / f) for f in ["preds.parquet", "config.json"]}, "result": result})
    print(json.dumps(result))


if __name__ == "__main__":
    main()
