import pandas as pd
import pytest
import yaml

from vio.eval import results as R
from vio.integrity import ledger as L
from vio.integrity.hashing import sha256_file


def _setup(tmp_path, listed=True):
    f = tmp_path / "pred.parquet"
    pd.DataFrame({"clip_id": list("abcd"), "split": ["val"] * 4, "label": [1, 0, 1, 0],
                  "prob": [0.9, 0.2, 0.4, 0.6]}).to_parquet(f)
    h = sha256_file(f)
    led = tmp_path / "l.jsonl"
    L.append(led, {"job_id": "j", "kind": "train", "status": "ok", "outputs": {"pred": h if listed else "0" * 64}})
    man = tmp_path / "m.yaml"
    man.write_text(yaml.safe_dump({"entries": [{"key": "x.y", "file": str(f), "sha256": h,
                                                "split": "val", "threshold": 0.5}]}))
    return man, led


def test_listed_file_loads_and_metrics(tmp_path):
    man, led = _setup(tmp_path)
    (e,) = R.load_entries(man, led)
    m = R.metrics_for(e)
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (1, 1, 1, 1)


def test_unlisted_file_rejected(tmp_path):
    man, led = _setup(tmp_path, listed=False)
    with pytest.raises(R.ResultsError):
        R.load_entries(man, led)


def test_tampered_file_rejected(tmp_path):
    man, led = _setup(tmp_path)
    pd.DataFrame({"x": [1]}).to_parquet(tmp_path / "pred.parquet")
    with pytest.raises(R.ResultsError):
        R.load_entries(man, led)


def test_check_tex():
    good = R.macro("rwf.l2.auroc", 0.8123, "a" * 64)
    R.check_tex(good + "\nAUROC & \\resRwfLtwoAuroc \\\\")
    with pytest.raises(R.ResultsError):
        R.check_tex(good + "\nAUROC & 0.81 \\\\")
    with pytest.raises(R.ResultsError):
        R.check_tex("\\newcommand{\\resX}{0.8}% src=abc")
