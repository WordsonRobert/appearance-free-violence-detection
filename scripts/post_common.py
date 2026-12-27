"""Shared post-unblinding helpers. Fixes the scoring bug found after unblinding (erratum, see docs/DECISIONS.md D-054):
scripts/unblind.py Data.scores() filtered sealed test rows by seed only; for GNN-family cells the sealed file is a whole
tuning pack (column tcfg, c1-c4 x seeds 0-2), so it averaged all four configurations instead of the selected one.
CorrectData.scores() keeps only rows with tcfg == the member's selected tcfg (when the column exists), per member.
Everything else (labels, groups, decryption path) is inherited unchanged from scripts/unblind.py."""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_unblind():
    spec = importlib.util.spec_from_file_location("unblind", ROOT / "scripts/unblind.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


U = load_unblind()


def test_scores(cell) -> pd.DataFrame:
    """clip x seed score matrix (rows seeds) of the cell's selected members on its protocol's test set."""
    from vio.data.protocols import protocol_test

    parts = []
    for m in cell.members:
        t = pd.read_parquet(ROOT / "sealed/preds" / m.run_id / "test_preds.parquet")
        if "tcfg" in t.columns:
            t = t[t.tcfg == m.tcfg]
        if "model" in t.columns:
            raise ValueError("multi-model sealed file: use a model-specific reader")
        parts.append(t[t.seed.isin(m.seeds)])
    t = pd.concat(parts, ignore_index=True)
    if t.duplicated(["clip_id", "seed"]).any():
        raise ValueError(f"{cell.family} {cell.protocol}: duplicate (clip, seed) rows after the tcfg filter")
    S = t.pivot(index="seed", columns="clip_id", values="prob")
    ids = protocol_test(cell.protocol)
    missing = set(ids) - set(S.columns)
    if missing:
        raise SystemExit(f"{cell.family} {cell.protocol}: {len(missing)} test clips without predictions")
    return S[ids]


RELEASE_LABELS = ROOT / "release/labels/rwf2000_test_labels.parquet"  # Phase 6 reviewer bundle (D-056)


class CorrectData(U.Data):
    """Reviewer mode (Phase 6): when the released RWF test-label file exists and the private age key does not, the
    RWF test labels are read from the released file instead of being decrypted; everything else is unchanged."""

    def __init__(self, dry: bool):
        from vio.data.sealing import KEY_PATH

        if not dry and not KEY_PATH.exists() and RELEASE_LABELS.exists():
            self.dry = dry
            self._rwf = pd.read_parquet(RELEASE_LABELS).set_index("clip_id")["label"].astype(int)
            self._groups = {}
        else:
            super().__init__(dry)

    def scores(self, cell):
        if self.dry:
            return super().scores(cell)
        return test_scores(cell)
