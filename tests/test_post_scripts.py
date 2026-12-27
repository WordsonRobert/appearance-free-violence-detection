"""Unit checks for the post-hoc analysis helpers (scripts/post_*.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_bh_matches_reference():
    sg = _mod("post_subgroups")
    p = np.array([0.01, 0.04, 0.03, 0.20])
    # reference BH: sorted p * m / rank, then cumulative min from the top
    q = sg.bh(p)
    assert q == pytest.approx([0.04, 0.0533333, 0.0533333, 0.20], rel=1e-4)
    assert (q >= p).all()


def test_strata_bins():
    sg = _mod("post_subgroups")
    df = pd.DataFrame({"persons_median": [0, 1, 2, 5], "height_median": [0.1, 0.2, 0.3, np.nan],
                       "kpconf_mean": [0.2, np.nan, 0.6, 0.9], "detfail": [True, False, False, False]},
                      index=["a", "b", "c", "d"])
    S, b = sg.strata(df)
    assert list(S.persons) == ["0", "1", "2", "3+"]
    assert S.loc["d", "height"] == "none" and S.loc["b", "kpconf"] == "none"
    assert list(S.detfail) == ["yes", "no", "no", "no"]
    assert len(b["height_tertiles"]) == 2


def test_test_correct_needs_two_groups():
    sg = _mod("post_subgroups")
    assert sg.test_correct(np.array([True, False, True]), np.array(["a", "a", "a"])) is None
    p = sg.test_correct(np.array([True] * 20 + [False] * 20), np.array(["a"] * 20 + ["b"] * 20))
    assert p < 1e-6


def test_privacy_probe_separable():
    pp = _mod("post_privacy")
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 30)
    X = rng.normal(size=(120, 5)) + y[:, None] * 5.0
    g = np.array([f"g{i}" for i in range(120)])
    r = pp.probe(X, y, g)
    assert r["balanced_accuracy"] > 0.95 and r["chance"] == 0.25


def test_kappa_codes_and_value():
    ek = _mod("post_error_kappa")
    cb = (ROOT / "results/post/error_taxonomy/codebook.md")
    if cb.exists():
        assert {"OCC", "CONTACT", "CLEAR", "OTHER"} <= set(ek.codes())
    assert ek.kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == pytest.approx(1.0)
    assert ek.kappa(["A"], ["A"]) is None
