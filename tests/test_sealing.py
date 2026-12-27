import ast
from pathlib import Path

import pandas as pd
import pytest

pyrage = pytest.importorskip("pyrage")

from vio.data import sealing as S  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "vio"


def _df():
    return pd.DataFrame({
        "clip_id": [f"d:{i:016x}" for i in range(6)],
        "relpath": [f"{s}/{c}/v{i}.avi" for i, (s, c) in enumerate(
            [("train", "Fight"), ("train", "NonFight"), ("train", "Fight"),
             ("val", "Fight"), ("val", "NonFight"), ("val", "NonFight")])],
        "label": [1, 0, 1, 1, 0, 0],
        "official_split": ["train"] * 3 + ["test"] * 3,
    })


def test_seal_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "KEY_PATH", tmp_path / "key")
    df = _df()
    info = S.seal_manifest(df, "d", df.official_split == "test", repo=tmp_path)
    assert info["n_sealed"] == 3
    pub = S.read_manifest("d", tmp_path)
    assert (pub.loc[3:, "label"] == S.SEALED_LABEL).all()
    assert (pub.loc[3:, "relpath"] == S.SEALED_PATH).all()
    assert "Fight" not in "".join(pub.loc[3:].astype(str).values.ravel())
    assert list(S.open_labels(df.clip_id[:3], "d", tmp_path)) == [1, 0, 1]
    with pytest.raises(S.SealError):
        S.open_labels(df.clip_id[2:4], "d", tmp_path)
    assert S.resolve_path(df.clip_id[4], "d", tmp_path) == "val/NonFight/v4.avi"
    # decrypt check with the identity
    ident = pyrage.x25519.Identity.from_str((tmp_path / "key").read_text().strip())
    import io
    dec = pd.read_parquet(io.BytesIO(pyrage.decrypt((tmp_path / "sealed/d_labels.parquet.age").read_bytes(), [ident])))
    assert list(dec.label) == [1, 0, 0]


def test_only_allowed_modules_touch_sealed_store():
    """No module except sealing/extract/unblind may reference sealed artifacts."""
    allowed = {"data/sealing.py", "eval/unblind.py"}
    for p in SRC.rglob("*.py"):
        rel = p.relative_to(SRC).as_posix()
        if rel in allowed or rel.startswith("extract/"):
            continue
        text = p.read_text()
        for tok in ("labels.parquet.age", "_pathmap.csv", "resolve_path", "pyrage.decrypt"):
            assert tok not in text, f"{rel} references {tok}"
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("sealed/"):
                assert "preds" in node.value, f"{rel} reads {node.value}"
