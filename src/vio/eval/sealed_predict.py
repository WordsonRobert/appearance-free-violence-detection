"""Shared plumbing for sealed test prediction (SAP §2, §12): verify the finished source run, check that its saved
checkpoints reproduce its stored validation predictions, write test predictions (no labels) via
vio.data.sealing.write_sealed_preds, and ledger the outcome (kind predict_sealed; failures too)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.sealing import write_sealed_preds
from ..integrity import ledger
from ..integrity.hashing import sha256_file
from ..integrity.ledger import read_entries
from ..integrity.rundirs import find_run_dir

VAL_TOL = 1e-3


def source_run(root: Path, rid: str, kinds: tuple[str, ...], resolved: dict, files: tuple[str, ...]):
    """Latest ok ledger entry of `rid` with kind in `kinds`; every key of `resolved` must equal the logged config;
    every file in `files` must match its logged hash. Returns (entry, run dir)."""
    ents = [e for e in read_entries(root / "ledger/ledger.jsonl") if e.get("job_id") == rid
            and e.get("status") == "ok" and e.get("kind") in kinds]
    if not ents:
        raise SystemExit(f"no ok {kinds} ledger entry for {rid}")
    ent = ents[-1]
    diff = {k: (ent["config"].get(k), v) for k, v in resolved.items() if ent["config"].get(k) != v}
    if diff:
        raise SystemExit(f"arguments do not reproduce {rid}'s config: {diff}")
    run = find_run_dir(root, rid)
    for f in files:
        if sha256_file(run / f) != ent["outputs"][f]:
            raise SystemExit(f"{f} hash mismatch for {rid}")
    return ent, run


def val_diff(run: Path, va_ids: list[str], seeds: list[int], vprob: np.ndarray, mean: bool = False):
    """Max |re-scored - stored| over the run's validation predictions (rows: seeds, cols: va_ids);
    with mean=True returns (max, mean)."""
    vp = pd.read_parquet(run / "val_preds.parquet")
    ref = np.stack([vp[vp.seed == s].set_index("clip_id").loc[va_ids, "prob"].to_numpy() for s in seeds])
    d = np.abs(np.asarray(vprob) - ref)
    return (float(d.max()), float(d.mean())) if mean else float(d.max())


def finish(root: Path, rid: str, resolved: dict, ent: dict, test_ids: list[str], seeds: list[int],
           prob: np.ndarray, vdiff: float, t0: str, extra_cols: dict | None = None, tol: float = VAL_TOL,
           extra_result: dict | None = None) -> dict:
    if vdiff > tol:
        raise SystemExit(f"checkpoints do not reproduce {rid}'s validation predictions (max abs diff {vdiff})")
    prob = np.asarray(prob)
    assert prob.shape == (len(seeds), len(test_ids)), prob.shape
    rows = [{"clip_id": test_ids[j], "seed": s, "prob": float(prob[k, j]), **{c: v[k] for c, v in (extra_cols or {}).items()}}
            for k, s in enumerate(seeds) for j in range(len(test_ids))]
    path, h = write_sealed_preds(rid, pd.DataFrame(rows), root)
    src_hashes = {f: ent["outputs"][f] for f in ent["outputs"] if f.endswith(".pt")}
    result = {"n_test": len(test_ids), "n_members": len(seeds), "val_reproduction_max_abs_diff": vdiff,
              "val_reproduction_tol": tol, **(extra_result or {})}
    ledger.append(root / "ledger/ledger.jsonl", {
        "job_id": f"pred-{rid}", "kind": "predict_sealed", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source_run": rid,
        "source_checkpoint_sha256": src_hashes, "config": resolved,
        "outputs": {str(path.relative_to(root)): h}, "result": result})
    return {"sealed": str(path.relative_to(root)), **result}


def failed(root: Path, rid: str, resolved: dict, e: BaseException):
    ledger.append(root / "ledger/ledger.jsonl", {
        "job_id": f"pred-{rid}", "kind": "predict_sealed",
        "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "source_run": rid, "config": resolved,
        "error": f"{type(e).__name__}: {str(e)[:300]}", "end": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
