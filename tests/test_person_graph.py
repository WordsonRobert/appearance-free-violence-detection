import numpy as np
import pandas as pd

from vio.graphs.person_graph import NODE_BLOCKS, block_slices, build_clip, rung_columns


def _clip(n_frames=40, fps=10.0, speed=20.0):
    info = {"width": 640, "height": 480, "fps": fps, "frame_idx": list(range(n_frames))}
    rows = []
    for f in range(n_frames):
        for tid, x0, v in [(1, 100.0, speed), (2, 500.0, -speed)]:
            x = x0 + v * f
            rows.append(dict(frame_idx=f, t_sec=f / fps, cls=0, conf=0.9 if tid == 1 else 0.8, x1=x - 25, y1=100.0,
                             x2=x + 25, y2=300.0, det_row=len(rows), track_id=tid))
        rows.append(dict(frame_idx=f, t_sec=f / fps, cls=0, conf=0.3, x1=0, y1=0, x2=10, y2=10, det_row=len(rows),
                         track_id=-1))
    tr = pd.DataFrame(rows)
    p = tr[tr.track_id > 0]
    kp = np.zeros((len(p), 133, 2), np.float32)
    kp[..., 0] = ((p.x1 + p.x2) / 2).to_numpy()[:, None]
    kp[..., 1] = ((p.y1 + p.y2) / 2).to_numpy()[:, None]
    pose = {"det_row": p.det_row.to_numpy(), "kpts": kp, "scores": np.ones((len(p), 133), np.float32)}
    return info, tr, pose


def test_shapes_slots_and_scale():
    info, tr, pose = _clip()
    node, edge, nm, tm, st = build_clip(info, tr, pose, t_len=32, k=6)
    assert node.shape == (32, 6, sum(NODE_BLOCKS.values())) and edge.shape == (32, 6, 6, 6)
    assert tm.all() and nm[:, :2].all() and not nm[:, 2:].any()  # untracked detection is not a node
    assert st["n_slots"] == 2
    b = block_slices(NODE_BLOCKS)["box"]
    assert np.allclose(node[:, 0, b][:, 3], 1.0)  # box height / median height
    assert np.allclose(node[:, 0, b][:, 4], 0.9)  # slot 0 = higher summed confidence track
    assert (node[:, 2:] == 0).all() and (edge[:, 2:] == 0).all()


def test_kinematics_and_closing_speed():
    info, tr, pose = _clip(speed=20.0)  # 20 px/frame * 10 fps = 200 px/s; scale 200 px -> 1 unit/s
    node, edge, nm, tm, _ = build_clip(info, tr, pose, t_len=40, k=6)
    k17 = block_slices(NODE_BLOCKS)["kin17"]
    vx = node[1:, 0, k17][:, 0]
    assert np.allclose(vx, 1.0, atol=1e-4)
    assert np.allclose(node[2:, 0, k17][:, 2], 0.0, atol=1e-3)  # constant velocity -> zero acceleration
    assert np.allclose(edge[1:10, 0, 1, 3], -2.0, atol=1e-3)  # approaching at 2 units/s before they cross (f=10)
    assert np.allclose(edge[11:, 0, 1, 3], 2.0, atol=1e-3)
    assert edge[0, 0, 1, 3] == 0.0  # no previous frame


def test_rungs_cumulative():
    prev = set()
    for r in ["L1", "L2", "L3", "L4"]:
        n, e = rung_columns(r)
        assert prev <= set(n)
        prev = set(n)
    assert len(rung_columns("L4")[0]) == sum(NODE_BLOCKS.values())


def test_empty_clip():
    info, tr, pose = _clip()
    node, edge, nm, tm, st = build_clip(info, tr.iloc[0:0], None, t_len=32, k=6)
    assert not nm.any() and tm.all() and st["scale_fallback"]


def test_short_clip_padding():
    info, tr, pose = _clip(n_frames=10)
    node, edge, nm, tm, _ = build_clip(info, tr, pose, t_len=32, k=6)
    assert tm[:10].all() and not tm[10:].any() and not nm[10:].any()
