"""Assemble the analysis set per (family, protocol): the SAP §3-selected configuration and its member seeds, with
validation predictions (open labels) and the paths of the sealed test predictions (no labels; read only by the
unblinding code). Selection logic is imported from scripts/plan_runs.py (single source of truth). Superseded runs
are excluded (ledger.live_entries).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def _plan():
    sys.path.insert(0, str(ROOT / "scripts"))
    import plan_runs  # noqa: PLC0415

    return plan_runs


@dataclass
class Member:
    run_id: str
    seeds: list[int]
    tcfg: str
    kind: str


@dataclass
class Cell:
    family: str
    protocol: str
    selected: str | None
    members: list[Member] = field(default_factory=list)

    @property
    def seeds(self) -> list[int]:
        return sorted({s for m in self.members for s in m.seeds})


def cells(E=None, families=None) -> list[Cell]:
    from ..integrity.ledger import live_entries

    P = _plan()
    E = E if E is not None else live_entries(ROOT / "ledger/ledger.jsonl")
    fams = families or (list(P.GNN) + ["l0-fixed"] + list(P.PIXEL) + list(P.SKEL))
    out = []
    for fam in fams:
        for proto in P.protocols_of(fam):
            sel, _ = P.tuning_state(E, fam, proto)
            c = Cell(fam, proto, sel)
            if sel is not None:
                if fam in P.GNN:
                    t = [e for e in E if e.get("kind") == "tune_pg" and e.get("status") == "ok" and P._match(e, fam, proto)][-1]
                    c.members.append(Member(t["job_id"], [0, 1, 2], sel, "tune_pg"))
                    extra = [e for e in E if e.get("kind") == "train_pg" and e.get("status") == "ok"
                             and P._match(e, fam, proto) and (e["config"].get("tcfg") or "c1") == sel]
                else:
                    extra = [e for e in E if e.get("kind") in ("train_l0", "train_pixel", "train_skel")
                             and e.get("status") == "ok" and P._match(e, fam, proto)
                             and (e["config"].get("tcfg") or "c1") == sel]
                seen = set(c.seeds)
                for e in extra:  # latest run per seed set; never duplicate a seed
                    s = [k for k in e["config"]["seeds"] if k not in seen]
                    if s and len(s) == len(e["config"]["seeds"]):
                        c.members.append(Member(e["job_id"], s, sel, e["kind"]))
                        seen |= set(s)
            out.append(c)
    return out


def val_preds(cell: Cell) -> pd.DataFrame:
    """Validation predictions (clip_id, seed, prob, label) of the cell's selected members."""
    from ..integrity.rundirs import find_run_dir

    parts = []
    for m in cell.members:
        v = pd.read_parquet(find_run_dir(ROOT, m.run_id) / "val_preds.parquet")
        if "tcfg" in v.columns:
            v = v[v.tcfg == m.tcfg]
        parts.append(v[v.seed.isin(m.seeds)][["clip_id", "seed", "prob", "label"]])
    return pd.concat(parts, ignore_index=True)


def sealed_paths(cell: Cell) -> list[Path]:
    return [ROOT / "sealed/preds" / m.run_id / "test_preds.parquet" for m in cell.members]
