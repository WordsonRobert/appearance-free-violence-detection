import pytest
import numpy as np
import pandas as pd

from vio.data.splits import check_no_straddle, merge_groups, repeated_group_kfold, rwf_val_split


def _synthetic(n_groups=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        lab = int(rng.integers(0, 2))
        split = "test" if g % 5 == 0 else "train"
        for k in range(int(rng.integers(1, 5))):
            rows.append({"clip_id": f"c{g}_{k}", "source_group": f"s{g}", "label": lab, "official_split": split})
    return pd.DataFrame(rows)


def test_merge_groups_with_links():
    df = pd.DataFrame({"clip_id": ["a", "b", "c", "d"], "source_group": ["x", "x", "y", "z"]})
    g = merge_groups(df, links=[("c", "d")])
    assert g[0] == g[1] and g[2] == g[3] and g[0] != g[2]


def test_rwf_val_split_properties():
    df = _synthetic()
    df["group_id"] = merge_groups(df)
    df["split"] = rwf_val_split(df)
    assert set(df.split) == {"train", "val", "test"}
    assert (df[df.official_split == "test"].split == "test").all()
    tr = df[df.official_split == "train"]
    frac = (tr.split == "val").mean()
    assert 0.08 < frac < 0.25
    check_no_straddle(df, "split")
    assert not set(df[df.split == "train"].clip_id) & set(df[df.split == "test"].clip_id)
    # deterministic
    assert (rwf_val_split(df) == df.split).all()


def test_repeated_kfold_properties():
    df = _synthetic()
    df["group_id"] = merge_groups(df)
    folds = repeated_group_kfold(df, 5, 2)
    for (r, f), g in folds.groupby(["repeat", "fold"]):
        m = df.merge(g, on="clip_id")
        check_no_straddle(m, "role")
    # each clip is in test exactly once per repeat
    t = folds[folds.role == "test"].groupby(["repeat", "clip_id"]).size()
    assert (t == 1).all() and len(t) == 2 * len(df)


def test_rwf_split_excludes_train_members_of_test_groups():
    import pandas as pd

    from vio.data.splits import EXCLUDED_LEAK, check_no_straddle, merge_groups, rwf_val_split

    rows = []
    for i in range(140):
        rows.append({"clip_id": f"r:{i}", "label": i % 2, "official_split": "train" if i < 100 else "test",
                     "source_group": f"g{i}"})
    df = pd.DataFrame(rows)
    df["group_id"] = merge_groups(df, [("r:3", "r:120"), ("r:4", "r:5"), ("r:5", "r:130")])
    split = rwf_val_split(df)
    assert set(df.clip_id[split == EXCLUDED_LEAK]) == {"r:3", "r:4", "r:5"}
    assert (split[df.official_split == "test"] == "test").all() and (split == "test").sum() == 40
    df["split"] = split
    check_no_straddle(df, "split")
    df.loc[df.clip_id == "r:3", "split"] = "train"
    with pytest.raises(AssertionError):
        check_no_straddle(df, "split")
