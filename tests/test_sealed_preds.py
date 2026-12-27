import pandas as pd
import pytest

from vio.data.sealing import SealError, write_sealed_preds


def test_write_sealed_preds(tmp_path):
    df = pd.DataFrame({"clip_id": ["a", "b"], "seed": [0, 0], "prob": [0.1, 0.9]})
    path, h = write_sealed_preds("run1", df, tmp_path)
    assert path == tmp_path / "sealed/preds/run1/test_preds.parquet" and len(h) == 64
    with pytest.raises(SealError):  # written once
        write_sealed_preds("run1", df, tmp_path)
    with pytest.raises(SealError):  # never with labels
        write_sealed_preds("run2", df.assign(label=[0, 1]), tmp_path)
