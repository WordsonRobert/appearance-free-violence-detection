"""Validation protocols shared by every model and baseline (equal treatment): same train/val clips."""

import json
from pathlib import Path

import pandas as pd

from .sealing import open_labels, read_manifest

ROOT = Path(__file__).resolve().parents[3]


def graph_cache(ds: str) -> Path:
    c = []
    for m in (ROOT / "caches/graph_pg").glob("*/meta.json"):
        j = json.loads(m.read_text())
        if j.get("dataset") == ds and (m.parent / "graphs.npz").exists():
            c.append((j["created_at"], m.parent))
    if not c:
        raise FileNotFoundError(f"no graph_pg cache for {ds}")
    return sorted(c)[-1][1]


def lift_cache(ds: str) -> Path:
    """Latest lift3d cache (version lift-v2, with sampled-frame times) for a dataset."""
    c = []
    for m in (ROOT / "caches/lift3d").glob("*/meta.json"):
        j = json.loads(m.read_text())
        if j.get("dataset") == ds and j.get("version") == "lift-v2" and (m.parent / "lift.npz").exists():
            c.append((j["created_at"], m.parent))
    if not c:
        raise FileNotFoundError(f"no lift3d (lift-v2) cache for {ds}")
    return sorted(c)[-1][1]


def load_lift(clip_ids: list[str], keys=("j3d", "traj", "rep", "ok", "tsec")):
    """Lift arrays for clips of any datasets, in the given order (same layout as load_graphs)."""
    import numpy as np

    by = {}
    for i, c in enumerate(clip_ids):
        by.setdefault(ds_of(c), []).append(i)
    out, dirs = {}, {}
    for ds, idx in by.items():
        g = lift_cache(ds)
        dirs[ds] = g
        z = np.load(g / "lift.npz")
        pos = {c: i for i, c in enumerate(z["clip_ids"])}
        sel = np.array([pos[clip_ids[i]] for i in idx])
        for k in keys:
            arr = z[k]
            if k not in out:
                out[k] = np.zeros((len(clip_ids),) + arr.shape[1:], arr.dtype)
            out[k][idx] = arr[sel]
    return out, dirs


def obj_cache(ds: str) -> Path:
    c = []
    for m in (ROOT / "caches/objfeat").glob("*/meta.json"):
        j = json.loads(m.read_text())
        if j.get("dataset") == ds and j.get("version") == "obj-v2" and (m.parent / "obj.npz").exists():
            c.append((j["created_at"], m.parent))
    if not c:
        raise FileNotFoundError(f"no objfeat cache for {ds}")
    return sorted(c)[-1][1]


def load_obj(clip_ids: list[str]):
    import numpy as np

    by, out, dirs = {}, None, {}
    for i, c in enumerate(clip_ids):
        by.setdefault(ds_of(c), []).append(i)
    for ds, idx in by.items():
        g = obj_cache(ds)
        dirs[ds] = g
        z = np.load(g / "obj.npz")
        pos = {c: i for i, c in enumerate(z["clip_ids"])}
        arr = z["obj"][np.array([pos[clip_ids[i]] for i in idx])]
        if out is None:
            out = np.zeros((len(clip_ids),) + arr.shape[1:], arr.dtype)
        out[idx] = arr
    return out, dirs


SPLITS_DIR = ROOT / "manifests/splits"
# Combined hash of the frozen partitions (manifests/splits/SPLITS.json; SAP amendment A-001). Changing a split file
# without changing this constant (and logging an amendment) fails every protocol call and CI.
FROZEN_SPLIT_SHA256 = "1c676e4656038d6fae097fbf1df31c95706ecda51fa6b439034a5843f0643ed5"
_FROZEN = {}


def frozen_split_sha256() -> str:
    """Verify the frozen split files against SPLITS.json and the constant above; return the combined hash."""
    if "sha" not in _FROZEN:
        import hashlib

        meta = json.loads((SPLITS_DIR / "SPLITS.json").read_text())
        for f, h in meta["files"].items():
            if hashlib.sha256((SPLITS_DIR / f).read_bytes()).hexdigest() != h:
                raise RuntimeError(f"frozen split file changed: {f}")
        comb = hashlib.sha256(json.dumps(meta["files"], sort_keys=True).encode()).hexdigest()
        if comb != meta["split_sha256"] or comb != FROZEN_SPLIT_SHA256:
            raise RuntimeError("frozen split hash mismatch")
        _FROZEN["sha"] = comb
    return _FROZEN["sha"]


def frozen_split(name: str) -> pd.DataFrame:
    frozen_split_sha256()
    return pd.read_csv(SPLITS_DIR / name)


def protocol_split(protocol: str):
    """Returns dataset, list of train clip ids, list of val clip ids."""
    if protocol == "rwf":
        m = read_manifest("rwf2000", ROOT)
        m = m[m.decode_ok]
        return "rwf2000", list(m[m.split == "train"].clip_id), list(m[m.split == "val"].clip_id)
    if protocol.startswith("rlvs:"):
        # inner train/val partition frozen in manifests/splits/rlvs_inner_partition.csv (SAP amendment A-001)
        r, f = protocol[5:].lstrip("r").split("f")
        r, f = int(r), int(f)
        part = frozen_split("rlvs_inner_partition.csv")
        part = part[(part.repeat == r) & (part.fold == f)]
        tr, va = list(part[part.role == "train"].clip_id), list(part[part.role == "val"].clip_id)
        g = read_manifest("rlvs", ROOT).set_index("clip_id").group_id
        assert not set(g.loc[tr]) & set(g.loc[va])
        return "rlvs", tr, va
    if protocol.startswith("lodo:"):
        tr, va = lodo_source_split(protocol[5:])
        return "multi", tr, va
    if protocol.startswith("ilodo:"):
        t, s = protocol[6:].split(":")
        tr, va = lodo_source_split(t)
        return "multi", [c for c in tr if ds_of(c) != s], [c for c in va if ds_of(c) != s]
    raise FileNotFoundError(f"unknown protocol {protocol}")


def protocol_eval(protocol: str) -> list[str]:
    """Extra evaluation set scored with the selected checkpoint (never used for training or selection).
    ilodo:<t>:<s> (SAP §7 G1 inner-LODO cell): source s's validation part of the LODO-t source split (D-024), minus
    clips cross-linked to a clip of the two training datasets. Empty for every other protocol."""
    if not protocol.startswith("ilodo:"):
        return []
    t, s = protocol[6:].split(":")
    assert t in DATASETS and s in DATASETS and s != t, protocol
    _, va = lodo_source_split(t)
    ev = [c for c in va if ds_of(c) == s]
    train_ds = {d for d in DATASETS if d not in (t, s)}
    cross = pd.read_csv(ROOT / "manifests/dedup/cross_dataset_links.csv")
    bad = set()
    for a, b in zip(cross.clip_a, cross.clip_b):
        if ds_of(a) == s and ds_of(b) in train_ds:
            bad.add(a)
        if ds_of(b) == s and ds_of(a) in train_ds:
            bad.add(b)
    return [c for c in ev if c not in bad]


DATASETS = ["rwf2000", "rlvs", "hockey", "scvd"]


def ds_of(clip_id: str) -> str:
    return clip_id.split(":", 1)[0]


def lodo_source_split(target: str) -> tuple[list[str], list[str]]:
    """D-024. Sources = the 3 other core datasets. RWF as a source: manifest train / val (official test and
    excluded_leak never used). Other sources: all decodable clips, source validation = StratifiedGroupKFold(7,
    shuffle, seed SPLIT_SEED) fold 0 over group_id (~15%). Model selection uses the pooled source validation only."""
    assert target in DATASETS, target
    tr, va = [], []
    part = frozen_split("lodo_source_partition.csv")
    for ds in DATASETS:
        if ds == target:
            continue
        if ds == "rwf2000":
            m = read_manifest(ds, ROOT)
            m = m[m.decode_ok].reset_index(drop=True)
            tr += list(m[m.split == "train"].clip_id)
            va += list(m[m.split == "val"].clip_id)
            continue
        p = part[part.dataset == ds]  # frozen (SAP amendment A-001)
        tr += list(p[p.role == "train"].clip_id)
        va += list(p[p.role == "val"].clip_id)
    return tr, va


def lodo_target_set(target: str) -> list[str]:
    """SAP §1 P2: RWF -> official test; others -> whole dataset; minus clips linked (cross-dataset duplicate
    links) to any clip of a source dataset. Labels are not read here."""
    m = read_manifest(target, ROOT)
    m = m[m.decode_ok]
    ids = list(m[m.official_split == "test"].clip_id) if target == "rwf2000" else list(m.clip_id)
    cross = pd.read_csv(ROOT / "manifests/dedup/cross_dataset_links.csv")
    bad = set()
    for a, b in zip(cross.clip_a, cross.clip_b):
        if ds_of(a) == target and ds_of(b) != target:
            bad.add(a)
        if ds_of(b) == target and ds_of(a) != target:
            bad.add(b)
    return [c for c in ids if c not in bad]


def protocol_test(protocol: str) -> list[str]:
    """Clips scored ONCE with the frozen checkpoints of a finished run; predictions go to sealed/preds/ (SAP §2,
    §12). Labels are never read here. rwf -> RWF official test (400, intact); rlvs:rRfF -> that fold's outer test
    portion (manifests/rlvs_folds.csv role=test); lodo:<t> -> the P2 target set (lodo_target_set)."""
    if protocol == "rwf":
        m = read_manifest("rwf2000", ROOT)
        m = m[m.decode_ok]
        return list(m[m.official_split == "test"].clip_id)
    if protocol.startswith("rlvs:"):
        r, f = protocol[5:].lstrip("r").split("f")
        folds = pd.read_csv(ROOT / "manifests/rlvs_folds.csv")
        te = set(folds[(folds.repeat == int(r)) & (folds.fold == int(f)) & (folds.role == "test")].clip_id)
        m = read_manifest("rlvs", ROOT)
        m = m[m.decode_ok]
        return [c for c in m.clip_id if c in te]
    if protocol.startswith("lodo:"):
        return lodo_target_set(protocol[5:])
    raise ValueError(f"no sealed test set for protocol {protocol}")


def labels_for(clip_ids: list[str]):
    """Open labels for clips of any datasets (raises on sealed clips), in the given order."""
    import numpy as np

    out = np.empty(len(clip_ids), dtype=np.int64)
    by = {}
    for i, c in enumerate(clip_ids):
        by.setdefault(ds_of(c), []).append(i)
    for ds, idx in by.items():
        out[idx] = open_labels([clip_ids[i] for i in idx], ds, ROOT).to_numpy()
    return out


def load_graphs(clip_ids: list[str], keys=("node", "edge", "nmask", "tmask")):
    """Concatenate person-graph arrays for clips of any datasets, in the given order. Returns dict + cache dirs."""
    import numpy as np

    by = {}
    for i, c in enumerate(clip_ids):
        by.setdefault(ds_of(c), []).append(i)
    out, dirs = {}, {}
    for ds, idx in by.items():
        g = graph_cache(ds)
        dirs[ds] = g
        z = np.load(g / "graphs.npz")
        pos = {c: i for i, c in enumerate(z["clip_ids"])}
        sel = np.array([pos[clip_ids[i]] for i in idx])
        for k in keys:
            arr = z[k]
            if k not in out:
                out[k] = np.zeros((len(clip_ids),) + arr.shape[1:], arr.dtype)
            out[k][idx] = arr[sel]
    return out, dirs
