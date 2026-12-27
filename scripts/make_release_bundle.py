"""Phase 6: build the reviewer release bundles (private until the user approves publication; D-056).

python scripts/make_release_bundle.py [--retrain]

Bundles mirror repository-relative paths, so they are extracted on top of a git checkout of this repository:
  release/gat_tables_bundle.tar.gz  — everything `make results` needs beyond git: sealed test predictions
      (sealed/preds/**, covered by the committed Merkle root), validation predictions + configs of every run directory
      (runs/**/{val_preds.parquet,preds.parquet,config.json}), and the RWF-2000 test labels
      (release/labels/rwf2000_test_labels.parquet, decrypted once from sealed/rwf2000_labels.parquet.age; D-056).
  release/gat_retrain_bundle.tar.gz (--retrain) — the RWF-2000 person-graph, 3D-lift and object caches needed to retrain
      one CIGN-3D seed (scripts/train_pg.py --model cign3d --rung L8 --protocol rwf --tcfg c3 --seeds 0).
Raw videos are never included. Writes release/MANIFEST.json (sha256 of every file in each bundle and of the bundles)
and a ledger entry (kind release_bundle).
"""
import argparse
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

REL = ROOT / "release"


def write_labels() -> Path:
    from post_common import U

    lab = U.sealed_rwf_labels()  # needs the private age key (lead's laptop only)
    out = REL / "labels/rwf2000_test_labels.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    lab.rename("label").reset_index().sort_values("clip_id").to_parquet(out, index=False)
    return out


def tar(name: str, files: list[Path]) -> dict:
    out = REL / name
    hashes = {}
    with tarfile.open(out, "w:gz") as t:
        for f in sorted(set(files)):
            rel = f.relative_to(ROOT).as_posix()
            hashes[rel] = sha256_file(f)
            t.add(f, arcname=rel)
    return {"bundle": str(out.relative_to(ROOT)), "sha256": sha256_file(out), "bytes": out.stat().st_size,
            "n_files": len(hashes), "files": hashes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    REL.mkdir(exist_ok=True)
    labels = write_labels()
    files = [p for p in (ROOT / "sealed/preds").rglob("test_preds.parquet")]
    files += [p for n in ("val_preds.parquet", "preds.parquet", "config.json") for p in (ROOT / "runs").rglob(n)]
    files.append(labels)
    man = {"created": t0, "git_head": __import__("subprocess").run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                                  capture_output=True, text=True).stdout.strip(),
           "merkle_root": json.loads((ROOT / "results/sealed/merkle.json").read_text())["root"],
           "tables": tar("gat_tables_bundle.tar.gz", files)}
    if a.retrain:
        from vio.data.protocols import graph_cache, lift_cache, obj_cache

        rf = [p for d in (graph_cache("rwf2000"), lift_cache("rwf2000"), obj_cache("rwf2000")) for p in d.rglob("*")
              if p.is_file()]
        man["retrain"] = tar("gat_retrain_bundle.tar.gz", rf)
    (REL / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"release-bundle-{t0[:16]}", "kind": "release_bundle", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": {"retrain": a.retrain},
        "outputs": {"release/MANIFEST.json": sha256_file(REL / "MANIFEST.json"),
                    **{v["bundle"]: v["sha256"] for k, v in man.items() if isinstance(v, dict) and "bundle" in v}},
        "result": {k: {"bytes": v["bytes"], "n_files": v["n_files"]} for k, v in man.items()
                   if isinstance(v, dict) and "bundle" in v}})
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "files"} if isinstance(v, dict) else v
                      for k, v in man.items()}, indent=1))


if __name__ == "__main__":
    main()
