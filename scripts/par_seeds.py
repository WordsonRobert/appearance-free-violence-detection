"""Run one trainer for several seeds as concurrent processes on one GPU (exact: each seed is its own run).

python scripts/par_seeds.py --seeds 0,1,2 -- scripts/train_skel.py --model ctrgcn --protocol rwf --epochs 3
Each child gets `--seeds <k>` appended and writes its own run + ledger entry (env, incl. any ledger shard redirect,
is inherited). Exit code 1 if any child failed. Prints one JSON line with wall seconds and per-seed exit codes.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    argv = sys.argv[1:]
    i = argv.index("--")
    seeds = [s for s in argv[argv.index("--seeds") + 1].split(",")]
    cmd = argv[i + 1:]
    t0 = time.time()
    procs = [subprocess.Popen([sys.executable, str(ROOT / cmd[0]), *cmd[1:], "--seeds", s]) for s in seeds]
    codes = [p.wait() for p in procs]
    print(json.dumps({"par_seeds": seeds, "wall_seconds": round(time.time() - t0, 1), "exit_codes": codes}))
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    main()
