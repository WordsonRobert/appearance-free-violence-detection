"""Split construction. Groups (source video / dedup component) never straddle partitions.

- `group_id`: union of source_group and dedup links (connected components), computed by
  `merge_groups`. Every split function below takes this column.
- RWF-2000: official train/test is fixed; `val` = group-aware stratified ~15% of official
  train (StratifiedGroupKFold with n_splits=round(1/0.15)=7, fold 0, fixed seed).
- RLVS (and any dataset without an official split): repeated StratifiedGroupKFold with
  fixed seeds; returns long-format (repeat, fold, clip_id, role).
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SPLIT_SEED = 20261213


def merge_groups(df: pd.DataFrame, links: list[tuple[str, str]] | None = None) -> pd.Series:
    """Connected components over clips sharing source_group or linked by dedup pairs."""
    ids = list(df["clip_id"])
    parent = {c: c for c in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for _, g in df.groupby("source_group")["clip_id"]:
        g = list(g)
        for c in g[1:]:
            union(g[0], c)
    for a, b in links or []:
        if a in parent and b in parent:
            union(a, b)
    return pd.Series([find(c) for c in ids], index=df.index, name="group_id")


EXCLUDED_LEAK = "excluded_leak"


def rwf_val_split(df: pd.DataFrame, val_frac: float = 0.15, seed: int = SPLIT_SEED) -> pd.Series:
    """Return a 'split' column: train / val / test / excluded_leak. df needs clip_id,label,official_split,group_id.

    The official test set is kept intact. Official-train clips whose dedup group also contains an official-test
    clip are set to `excluded_leak` (never trained on, never validated on), so no group straddles train and test.
    """
    split = pd.Series("test", index=df.index, name="split")
    test_groups = set(df.loc[df.official_split == "test", "group_id"])
    leak = (df.official_split == "train") & df.group_id.isin(test_groups)
    split[leak] = EXCLUDED_LEAK
    tr = df[(df.official_split == "train") & ~leak]
    n_splits = int(round(1 / val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, val_idx = next(iter(sgkf.split(tr, tr.label, tr.group_id)))
    split[tr.index] = "train"
    split[tr.index[val_idx]] = "val"
    return split


def repeated_group_kfold(df: pd.DataFrame, n_splits: int = 5, n_repeats: int = 2,
                         seed: int = SPLIT_SEED) -> pd.DataFrame:
    rows = []
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for f, (_, te) in enumerate(sgkf.split(df, df.label, df.group_id)):
            te_ids = set(df.clip_id.iloc[te])
            for c in df.clip_id:
                rows.append((r, f, c, "test" if c in te_ids else "train"))
    return pd.DataFrame(rows, columns=["repeat", "fold", "clip_id", "role"])


def check_no_straddle(df: pd.DataFrame, part_col: str, ignore: tuple = (EXCLUDED_LEAK,)) -> None:
    n = df[~df[part_col].isin(ignore)].groupby("group_id")[part_col].nunique()
    bad = n[n > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} groups straddle partitions in {part_col}")
