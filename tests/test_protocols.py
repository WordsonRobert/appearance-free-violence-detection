import pytest

from vio.data.protocols import DATASETS, ds_of, lodo_source_split, lodo_target_set, protocol_split


@pytest.mark.parametrize("target", DATASETS)
def test_lodo_disjoint_and_no_target(target):
    try:
        tr, va = lodo_source_split(target)
    except FileNotFoundError:
        pytest.skip("manifests not present")
    assert not set(tr) & set(va)
    assert not any(ds_of(c) == target for c in tr + va)
    assert {ds_of(c) for c in tr} == set(DATASETS) - {target}
    tgt = lodo_target_set(target)
    assert all(ds_of(c) == target for c in tgt)
    if target == "rwf2000":
        assert len(tgt) <= 400


def test_rwf_source_excludes_test():
    import pandas as pd

    tr, va = lodo_source_split("scvd")
    m = pd.read_csv("manifests/rwf2000_manifest.csv").set_index("clip_id")
    rw = [c for c in tr + va if c.startswith("rwf2000:")]
    assert set(m.loc[rw, "split"]) <= {"train", "val"}


def test_protocol_split_lodo():
    ds, tr, va = protocol_split("lodo:hockey")
    assert ds == "multi" and len(tr) > len(va) > 0


def test_inner_lodo_cells():
    from vio.data.protocols import DATASETS, ds_of, lodo_source_split, protocol_eval, protocol_split
    _, tr_full, va_full = protocol_split("lodo:hockey")
    _, tr, va = protocol_split("ilodo:hockey:rlvs")
    ev = protocol_eval("ilodo:hockey:rlvs")
    assert {ds_of(c) for c in tr} == {"rwf2000", "scvd"} and {ds_of(c) for c in va} == {"rwf2000", "scvd"}
    assert set(tr) <= set(tr_full) and set(va) <= set(va_full)
    assert ev and {ds_of(c) for c in ev} == {"rlvs"}
    assert set(ev) <= set(lodo_source_split("hockey")[1])          # rlvs's validation part only
    assert not set(ev) & set(tr) and not set(ev) & set(va)
    assert protocol_eval("rwf") == [] and protocol_eval("lodo:scvd") == []
    assert len(DATASETS) * (len(DATASETS) - 1) == 12               # 12 cells
