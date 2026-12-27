"""L0 frame picking: short clips are padded to exactly t frames; long clips unchanged."""

from vio.graphs.build_l0 import pick_frames_uniform


def test_short_clip_padded_to_t():
    s = list(range(0, 50, 2))  # 25 cached frames
    f = pick_frames_uniform(s, 32)
    assert len(f) == 32 and f == sorted(f) and set(f) <= set(s) and f[0] == 0 and f[-1] == 48


def test_long_clip_unchanged():
    s = list(range(64))
    f = pick_frames_uniform(s, 32)
    assert len(f) == 32 and len(set(f)) == 32 and f[0] == 0 and f[-1] == 63
