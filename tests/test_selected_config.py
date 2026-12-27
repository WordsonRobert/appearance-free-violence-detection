"""Selected-configuration path of the test scores used by the confirmatory analysis (erratum D-054, amendment A-006).

1. Unit test (synthetic): post_common.test_scores keeps only the member's selected tcfg and seeds, refuses duplicates.
2. Integration test (real ledger + sealed store; skipped where they are absent, e.g. CI): for EVERY selected cell of
   EVERY family (GNN, L0, pixel, skeleton) each member's source run was trained with the cell's selected configuration
   (ledger config tcfg; tuning packs: member.tcfg == selected), the seed sets are disjoint and complete, and the scores
   returned for the cell come only from the selected configuration: exactly one row per (seed, clip) and, for
   tuning-pack files, only rows with tcfg == selected.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def test_test_scores_filters_selected_tcfg(tmp_path, monkeypatch):
    import post_common as pc
    from vio.eval.assemble import Cell, Member

    ids = [f"rwf2000:{i:016x}" for i in range(5)]
    rows = [{"clip_id": c, "seed": s, "tcfg": t, "prob": {"c1": 0.1, "c2": 0.2, "c3": 0.3, "c4": 0.4}[t]}
            for t in ("c1", "c2", "c3", "c4") for s in (0, 1, 2) for c in ids]
    d = tmp_path / "sealed/preds/pack-x"
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(d / "test_preds.parquet", index=False)
    monkeypatch.setattr(pc, "ROOT", tmp_path)
    import vio.data.protocols as P
    monkeypatch.setattr(P, "protocol_test", lambda p: ids)
    S = pc.test_scores(Cell("cign3d", "rwf", "c3", [Member("pack-x", [0, 1, 2], "c3", "tune_pg")]))
    assert S.shape == (3, 5) and np.allclose(S.to_numpy(), 0.3)  # only c3, never the 4-config average (0.25)
    S2 = pc.test_scores(Cell("cign3d", "rwf", "c3", [Member("pack-x", [1], "c3", "tune_pg")]))
    assert list(S2.index) == [1]
    pd.DataFrame(rows + rows[:1]).to_parquet(d / "test_preds.parquet", index=False)
    with pytest.raises(ValueError):
        pc.test_scores(Cell("cign3d", "rwf", "c1", [Member("pack-x", [0], "c1", "tune_pg")]))


REAL = (ROOT / "sealed/preds").exists() and (ROOT / "UNBLINDED.lock").exists()


@pytest.mark.skipif(not REAL, reason="needs the real ledger and sealed store (laptop only)")
def test_every_family_uses_its_selected_configuration():
    import post_common as pc
    from vio.data.protocols import protocol_test
    from vio.eval.assemble import cells
    from vio.integrity.ledger import live_entries

    by_id = {}
    for e in live_entries(ROOT / "ledger/ledger.jsonl"):
        if e.get("status") == "ok" and e.get("kind") in ("tune_pg", "train_pg", "train_l0", "train_pixel", "train_skel"):
            by_id[e["job_id"]] = e
    fams_checked = set()
    for c in cells():
        if not (c.selected and c.members):
            continue
        seen = []
        for m in c.members:
            e = by_id[m.run_id]
            assert m.tcfg == c.selected, (c.family, c.protocol, m.run_id)
            if e["kind"] == "tune_pg":
                assert e["result"]["tune_selected"] == c.selected and e["config"]["tcfg"] == "tune:c1-c4"
            else:
                assert (e["config"].get("tcfg") or "c1") == c.selected, (c.family, c.protocol, m.run_id)
            assert set(m.seeds) <= set(e["config"]["seeds"])
            seen += list(m.seeds)
            t = pd.read_parquet(ROOT / "sealed/preds" / m.run_id / "test_preds.parquet")
            if "tcfg" in t.columns:
                assert e["kind"] == "tune_pg", (c.family, m.run_id)  # only tuning packs carry several configs
        assert len(seen) == len(set(seen)), (c.family, c.protocol, "duplicate seeds across members")
        S = pc.test_scores(c)
        assert sorted(S.index) == sorted(seen) and list(S.columns) == protocol_test(c.protocol)
        assert not S.isna().any().any()
        fams_checked.add(c.family)
    assert {"cign3d", "pg-L4", "l0-fixed", "mnv2_bilstm", "x3d_s", "videomae_b", "stgcnpp"} <= fams_checked
