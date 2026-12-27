"""Gate G-0a: CI green on the current commit AND a smoke training run is bitwise reproducible on the laptop GPU.

python scripts/gate_g0a.py

Smoke = L0GatLstm, 3-seed vmap pack, synthetic 20-clip-per-class data with a planted signal, 4 epochs, run twice in
fresh subprocesses; compares val probabilities and all best-epoch parameters bitwise (sha256 of raw bytes).
Writes results/gates/g0a.json and a ledger entry (kind gate_g0a).
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

SMOKE = r'''
import hashlib, json, sys
import numpy as np, torch
sys.path.insert(0, "src")
from vio.models.l0_gat_lstm import L0GatLstm
from vio.train.determinism import set_determinism
from vio.train.vmap_trainer import TrainCfg, train_pack
set_determinism(0)
g = torch.Generator().manual_seed(123)
n, T, N = 40, 8, 6
y = torch.arange(n) % 2
x = torch.randn(n, T, N, 10, generator=g); x[..., 6] += 1.0 * y.view(-1, 1, 1).float()
adj = torch.rand(n, T, N, N, generator=g) < 0.4
mask = torch.ones(n, T, N, dtype=torch.bool)
dev = "cuda"
r = train_pack(L0GatLstm, [0, 1, 2], tuple(t.to(dev) for t in (x, adj, mask)), y.to(dev), np.arange(28),
               np.arange(28, 40), TrainCfg(epochs=4, batch=4, lr=3e-3, pack_seed=0), device=dev, log=lambda *_: None)
h = hashlib.sha256(np.ascontiguousarray(r["val_prob"]).tobytes())
for k in sorted(r["best_params"]):
    h.update(k.encode()); h.update(r["best_params"][k].numpy().tobytes())
print(json.dumps({"digest": h.hexdigest(), "gpu": torch.cuda.get_device_name(0),
                  "val_auc": [float(v) for v in r["best_val_auc"]]}))
'''


def main():
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    runs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, "-c", SMOKE], cwd=ROOT, capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(p.stderr[-2000:])
        runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
    bitwise = runs[0]["digest"] == runs[1]["digest"]
    ci = subprocess.run(["gh", "run", "list", "--commit", commit, "--json", "status,conclusion,name", "--limit", "5"],
                        cwd=ROOT, capture_output=True, text=True)
    ci_runs = json.loads(ci.stdout or "[]")
    ci_green = bool(ci_runs) and all(r["status"] == "completed" and r["conclusion"] == "success" for r in ci_runs)
    dec = {"commit": commit, "bitwise_reproducible": bitwise, "digests": [r["digest"] for r in runs],
           "gpu": runs[0]["gpu"], "ci_runs": ci_runs, "ci_green": ci_green, "passes": bool(bitwise and ci_green)}
    out = ROOT / "results/gates"
    out.mkdir(parents=True, exist_ok=True)
    (out / "g0a.json").write_text(json.dumps(dec, indent=1))
    t = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"gate-g0a-{t}", "kind": "gate_g0a", "status": "ok",
                                                 "start": t, "end": t, "git_commit": commit,
                                                 "outputs": {"g0a.json": sha256_file(out / "g0a.json")}, "result": dec})
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()
