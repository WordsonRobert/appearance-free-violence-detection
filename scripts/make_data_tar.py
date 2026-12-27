"""Pack repo-relative cache paths into an uncompressed tar for `colab_session.py deploy --data`.

python scripts/make_data_tar.py --out scratch/colab_data/pilot_frames.tar --path caches/frames/<key> \
       [--clips-from-protocol rwf --limit 50]

With --clips-from-protocol, a per-clip cache directory (one <stem>.npz per clip, e.g. frames) is restricted to the
first --limit train and --limit val (and eval) clips of that protocol (as train_pixel --limit selects); meta.json is
always included. Without it the whole path is packed. Prints the tar sha256 and size. Licensed data (RWF-derived)
goes only to the user's private Colab VM (never anywhere public).
"""

import argparse
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity.hashing import sha256_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--path", action="append", required=True)
    ap.add_argument("--clips-from-protocol")
    ap.add_argument("--limit", type=int, default=50)
    a = ap.parse_args()
    keep = None
    if a.clips_from_protocol:
        from vio.data.protocols import protocol_eval, protocol_split
        _, tr, va = protocol_split(a.clips_from_protocol)
        ev = protocol_eval(a.clips_from_protocol)
        keep = {c.replace(":", "__") for c in tr[: a.limit] + va[: a.limit] + ev[: a.limit]}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(out, "w") as t:
        for p in a.path:
            d = ROOT / p
            for f in sorted(d.rglob("*")) if d.is_dir() else [d]:
                if f.is_dir() or ".tmp" in f.name:
                    continue
                if keep is not None and f.suffix == ".npz" and "__" in f.stem and f.stem not in keep:  # per-clip files
                    continue
                t.add(f, arcname=str(f.relative_to(ROOT)))
                n += 1
    print(f"{n} files, {out.stat().st_size / 2**20:.1f} MiB, sha256 {sha256_file(out)}")


if __name__ == "__main__":
    main()
