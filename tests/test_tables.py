import numpy as np
import pytest

from vio.eval.results import ResultsError, check_tex
from vio.eval.tables import MacroBook, avg_ranks, check_table_tex, latex_table, nemenyi_cd


def test_macrobook_and_table_ok():
    b = MacroBook()
    ref = b("t2.cign3d.auroc", 0.93456, "a" * 64)
    assert ref.startswith("\\res") and "0.935" in b.text()
    check_tex(b.text())
    t = latex_table("Ladder L4 vs H1 (SAP §8, 95\\% CI)", "tab:x", ["Model", "AUROC"], [["CIGN-3D (L9)", ref]])
    assert ref in t


def test_bare_number_rejected():
    with pytest.raises(ResultsError):
        check_table_tex("Model & 0.93 \\\\")
    with pytest.raises(ResultsError):
        check_table_tex("n = 400 clips")
    check_table_tex("Ladder L4 & \\resTtwoAuroc \\\\")  # labels with letters+digits are fine


def test_macro_collision_and_missing():
    b = MacroBook()
    assert b("k.a", float("nan"), "a" * 64) == "--"
    b("k.a", 0.5, "a" * 64)
    assert b("k.a", 0.5, "a" * 64) == b("k.a", 0.5, "a" * 64)


def test_ranks_and_cd():
    s = np.array([[0.9, 0.8, 0.7], [0.95, 0.85, 0.6]])
    assert np.allclose(avg_ranks(s), [1, 2, 3])
    cd = nemenyi_cd(3, 4)
    assert 1.5 < cd < 1.8  # Demsar 2006: q_0.05(k=3) = 2.343 -> CD = 2.343*sqrt(12/24) = 1.657
