"""Build a Colab job queue (SQLite) of repo-CLI jobs for the worker's `script` handler.

python scripts/make_queue.py --out queue/pixel_pilot.sqlite --jobs queue/pixel_pilot.yaml

jobs yaml: list of {id, priority, script, args: [..], gpu_type (optional, default any)}.
config_hash = sha256 of the canonical job spec (the CLI records its own run config hash in the ledger).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.queue import jobs as Q  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", required=True)
    a = ap.parse_args()
    js = yaml.safe_load((ROOT / a.jobs).read_text())
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    con = Q.connect(out)
    n = 0
    for j in js:
        spec = {"kind": "script", "script": j["script"], "args": [str(x) for x in j["args"]]}
        if j.get("env"):
            spec["env"] = {str(k): str(v) for k, v in j["env"].items()}
        h = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        n += Q.add(con, j["id"], int(j.get("priority", 1)), h, spec, j.get("gpu_type", "any"))
    print(f"{n} jobs added -> {out}; counts {Q.counts(con)}")


if __name__ == "__main__":
    main()
