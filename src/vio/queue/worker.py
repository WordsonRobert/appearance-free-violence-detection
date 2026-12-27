"""Queue worker (runs on a Colab VM in the background, or locally).

python -m vio.queue.worker --db Q --out OUT --session S --gpu-type A100 --max-hours H

Loop: claim highest-priority job for this GPU type -> run its handler in-process with a
heartbeat thread -> on success write OUT/jobs/<job_id>/ (outputs + SHA256SUMS), tar it to
OUT/ready/<job_id>.tar (atomic rename) for the laptop poller, append an `ok` entry to the
ledger shard OUT/ledger_shard_<S>.jsonl; on exception append `failed` with the traceback tail.
Stops when the queue has no claimable job, or when the wall-clock budget is used up
(leaves the current job to finish only if it started before the soft deadline).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import tarfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from ..integrity import ledger
from ..integrity.hashing import sha256_file
from . import jobs as Q

HANDLERS: dict[str, Callable[[dict, Path], dict]] = {}


def handler(kind: str):
    def deco(fn):
        HANDLERS[kind] = fn
        return fn

    return deco


@handler("smoke")
def _smoke(spec: dict, out: Path) -> dict:
    """GPU smoke + determinism probe: tiny fixed computation, written twice, compared."""
    import numpy as np
    import torch

    from ..train.determinism import set_determinism

    def once():
        set_determinism(spec.get("seed", 0))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.randn(512, 512, device=dev)
        w = torch.randn(512, 512, device=dev)
        return (x @ w).relu().sum(dim=1).double().cpu().numpy()

    a, b = once(), once()
    np.save(out / "smoke_a.npy", a)
    np.save(out / "smoke_b.npy", b)
    return {"bitwise_equal": bool((a == b).all()), "device": torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "cpu"}


@handler("script")
def _script(spec: dict, out: Path) -> dict:
    """Run a repo CLI (e.g. scripts/train_pg.py) with ledger writes redirected to this session's shard; copy every
    new runs/<run_id>/ directory it creates into the job output, and every new sealed/preds/<run_id>/ directory (sealed
    test predictions made on the VM; no labels) into OUT/.../sealed/preds/. spec: {"script": str, "args": [str, ...]}."""
    import shutil
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    runs = repo / "runs"
    runs.mkdir(exist_ok=True)
    before = {d.name for d in runs.iterdir()}
    sealed = repo / "sealed" / "preds"
    sealed.mkdir(parents=True, exist_ok=True)
    before_s = {d.name for d in sealed.iterdir()}
    env = {**os.environ, **{k: str(v) for k, v in spec.get("env", {}).items()},  # optional per-job env (e.g. GATV_GRAD_CKPT)
           "VIO_LEDGER_REDIRECT": os.environ["VIO_SHARD"], "PYTHONPATH": str(repo / "src")}
    r = subprocess.run([sys.executable, str(repo / spec["script"]), *spec["args"]], cwd=repo, env=env, text=True,
                       capture_output=True)
    (out / "stdout.txt").write_text(r.stdout[-200000:])
    (out / "stderr.txt").write_text(r.stderr[-200000:])
    if r.returncode:
        raise RuntimeError(f"{spec['script']} exited {r.returncode}: {r.stderr[-1500:]}")
    new = sorted({d.name for d in runs.iterdir()} - before)
    for n in new:
        shutil.copytree(runs / n, out / "runs" / n)
    new_s = sorted({d.name for d in sealed.iterdir()} - before_s)
    for n in new_s:
        shutil.copytree(sealed / n, out / "sealed" / "preds" / n)
    last = [x for x in r.stdout.strip().splitlines() if x.startswith("{")]
    return {"new_runs": new, "new_sealed": new_s, "stdout_last_json": json.loads(last[-1]) if last else None}


def _gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_one(con, job: dict, out_root: Path, shard: Path, worker: str) -> bool:
    jid = job["id"]
    out = out_root / "jobs" / jid
    out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def beat():
        c = Q.connect(con_path)  # own connection per thread
        while not stop.wait(30):
            Q.heartbeat(c, jid, worker)
        c.close()

    con_path = con.execute("PRAGMA database_list").fetchone()[2]
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    start = _now()
    entry = {"job_id": jid, "kind": job["spec"].get("kind", "?"), "config_hash": job["config_hash"],
             "attempt": job["attempt"], "hardware": {"gpu": _gpu_name(), "host": socket.gethostname(),
                                                     "python": platform.python_version()},
             "start": start, "spec": job["spec"]}
    try:
        fn = HANDLERS[job["spec"]["kind"]]
        result = fn(job["spec"], out)
        files = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
        (out / "SHA256SUMS").write_text("".join(f"{h}  {r}\n" for r, h in files.items()))
        (out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
        files["result.json"] = sha256_file(out / "result.json")
        ready = out_root / "ready"
        ready.mkdir(exist_ok=True)
        tmp = ready / f"{jid}.tar.tmp"
        with tarfile.open(tmp, "w") as t:
            t.add(out, arcname=jid)
        os.replace(tmp, ready / f"{jid}.tar")
        ledger.append(shard, {**entry, "end": _now(), "status": "ok", "outputs": files, "result": result})
        Q.finish(con, jid, worker, ok=True)
        return True
    except Exception as e:  # recorded as failed; never hidden
        tb = traceback.format_exc()[-4000:]
        (out / "error.txt").write_text(tb)
        ledger.append(shard, {**entry, "end": _now(), "status": "failed", "error": f"{type(e).__name__}: {e}",
                              "traceback_tail": tb})
        Q.finish(con, jid, worker, ok=False, note=f"{type(e).__name__}: {e}"[:500])
        return False
    finally:
        stop.set()
        th.join(timeout=5)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--gpu-type", default="any")
    ap.add_argument("--max-hours", type=float, default=2.5)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shard = out / f"ledger_shard_{a.session}.jsonl"
    os.environ["VIO_SHARD"] = str(shard.resolve())
    con = Q.connect(a.db)
    worker = f"{a.session}:{os.getpid()}"
    deadline = time.time() + a.max_hours * 3600
    n_ok = n_fail = 0
    while time.time() < deadline:
        job = Q.claim(con, worker, a.gpu_type)
        if job is None:
            break
        print(f"[worker] {_now()} start {job['id']} (P{job['priority']}, attempt {job['attempt']})", flush=True)
        ok = run_one(con, job, out, shard, worker)
        n_ok += ok
        n_fail += not ok
        print(f"[worker] {_now()} {'done' if ok else 'FAILED'} {job['id']} counts={Q.counts(con)}", flush=True)
    summary = {"session": a.session, "ok": n_ok, "failed": n_fail, "queue": Q.counts(con),
               "shard": str(shard), "ended": _now(), "reason": "deadline" if time.time() >= deadline else "drained"}
    (out / "WORKER_DONE.json").write_text(json.dumps(summary))
    print("[worker] SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
