import numpy as np
import pytest

from vio.graphs import l0
from vio.graphs.coco_names import COCO80


def test_coco_table_matches_ultralytics_if_available():
    ul = pytest.importorskip("ultralytics.utils")
    from ultralytics.cfg import get_cfg  # noqa: F401  (import proves package works)
    import yaml
    from pathlib import Path

    p = Path(ul.__file__).parent.parent / "cfg/datasets/coco.yaml"
    names = yaml.safe_load(p.read_text())["names"]
    assert tuple(names[i] for i in range(80)) == COCO80


def test_coco_mapping_fixed():
    keep, slot = l0.class_slots_fixed(np.array([0, 1, 2, 3, 5, 7, 4, 6, 43, 56]))
    assert keep.tolist() == [True] * 6 + [False] * 4
    assert slot[:6].tolist() == [0, 1, 2, 3, 4, 5]


def test_coco_mapping_as_submitted_reproduces_bug_B1():
    # bicycle (1) has name 'bicycle' -> not in old dict ('bike') -> person slot 0;
    # knife (43), chair (56) -> person; truck (7) -> 5.
    assert l0.class_slots_as_submitted(np.array([0, 1, 43, 56, 7, 5])).tolist() == [0, 0, 0, 0, 5, 4]


def test_fixed_drops_and_normalises():
    cls = [0, 43, 0]
    xyxy = [[0, 0, 100, 200], [10, 10, 20, 20], [640, 280, 740, 480]]
    x, ei, has_person = l0.frame_graph_fixed(cls, xyxy, wh=(1280, 720))
    assert x.shape == (2, 10) and has_person
    assert np.allclose(x[0, 6:], [50 / 1280, 100 / 720, 100 / 1280, 200 / 720])
    assert (x[:, 6:] <= 1).all() and (x[:, 6:] >= 0).all()
    # centres 640 px apart / person height 200 = 3.2 heights > 1.5 -> no edge
    assert ei.shape == (2, 0)


def test_fixed_edges_scale_invariant():
    cls = [0, 0]
    a = [[0, 0, 100, 200], [150, 0, 250, 200]]  # 150 px apart, height 200 -> 0.75 h -> edge
    x1, e1, _ = l0.frame_graph_fixed(cls, a, wh=(1000, 1000))
    x2, e2, _ = l0.frame_graph_fixed(cls, np.array(a) * 4, wh=(4000, 4000))
    assert np.array_equal(e1, e2) and e1.shape[1] == 2
    assert np.allclose(x1, x2)


def test_as_submitted_edges_depend_on_resolution_bug_B3():
    cls = [0, 0]
    a = np.array([[0, 0, 100, 200], [150, 0, 250, 200]], dtype=float)
    _, e1, _ = l0.frame_graph_as_submitted(cls, a)
    _, e2, _ = l0.frame_graph_as_submitted(cls, a / 4)
    assert e1.shape[1] == 0 and e2.shape[1] == 2  # same scene, different resolution, different graph


def test_edges_no_self_loops_and_symmetric():
    rng = np.random.default_rng(0)
    xy = rng.random((7, 2)) * 300
    xyxy = np.concatenate([xy, xy + 50], axis=1)
    _, ei, _ = l0.frame_graph_as_submitted(np.zeros(7, int), xyxy)
    assert (ei[0] != ei[1]).all()
    pairs = set(map(tuple, ei.T))
    assert all((j, i) in pairs for i, j in pairs)


def test_empty_frames():
    for fn in (lambda: l0.frame_graph_fixed([], np.zeros((0, 4)), (10, 10)),
               lambda: l0.frame_graph_fixed([43], [[0, 0, 1, 1]], (10, 10)),
               lambda: l0.frame_graph_as_submitted([], np.zeros((0, 4)))):
        x, ei, hp = fn()
        assert x.shape == (1, 10) and not x.any() and ei.shape == (2, 0) and not hp
