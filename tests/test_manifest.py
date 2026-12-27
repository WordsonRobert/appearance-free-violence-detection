import re
from pathlib import Path

import numpy as np
import pytest

from vio.data.manifest import build_manifest, parse_rwf2000


def test_rwf_parser():
    assert parse_rwf2000(Path("train/Fight/abc_1.avi")) == (1, "train", "rwf:abc")
    assert parse_rwf2000(Path("val/NonFight/-x_y_12.avi")) == (0, "test", "rwf:-x_y")
    assert parse_rwf2000(Path("RWF-2000/val/Fight/q.avi")) == (1, "test", "rwf:q")
    assert parse_rwf2000(Path("train/Other/abc_1.avi")) is None
    assert parse_rwf2000(Path("readme.txt")) is None


def test_build_manifest_synthetic(tmp_path):
    cv2 = pytest.importorskip("cv2")
    for split, cls in [("train", "Fight"), ("val", "NonFight")]:
        d = tmp_path / split / cls
        d.mkdir(parents=True)
        vw = cv2.VideoWriter(str(d / "vid_0.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
        for i in range(12):
            vw.write(np.full((48, 64, 3), i * 10, np.uint8))
        vw.release()
    (tmp_path / "notes.txt").write_text("x")
    df, ignored = build_manifest(tmp_path, "rwf2000", workers=2)
    assert ignored == ["notes.txt"]
    df = df.sort_values("relpath")
    assert list(df.relpath) == ["train/Fight/vid_0.avi", "val/NonFight/vid_0.avi"]
    assert all(re.fullmatch(r"rwf2000:[0-9a-f]{16}", c) for c in df.clip_id)
    assert not any("Fight" in c for c in df.clip_id)
    assert list(df.label) == [1, 0] and list(df.official_split) == ["train", "test"]
    assert (df.n_frames == 12).all() and df.decode_ok.all()
    assert (df.width == 64).all() and (df.height == 48).all()


def test_scvd_parser():
    from vio.data.manifest import parse_scvd

    assert parse_scvd(Path("SCVD/SCVD_converted/Train/Weaponized/w1.avi")) == (1, "train", "scvd:w1")
    assert parse_scvd(Path("SCVD/SCVD_converted/Test/Normal/t_n001_converted.avi")) == (0, "test", "scvd:t_n001_converted")
    assert parse_scvd(Path("SCVD/SCVD_converted/Train/Violence/v.avi"))[0] == 1
    assert parse_scvd(Path("SCVD/SCVD_converted_sec_split/Train/Violence/v.avi")) is None


def test_rlvs_parser():
    from vio.data.manifest import parse_rlvs

    assert parse_rlvs(Path("Real Life Violence Dataset/Violence/V_1.mp4")) == (1, "none", "rlvs:V_1")
    assert parse_rlvs(Path("Real Life Violence Dataset/NonViolence/NV_1.mp4")) == (0, "none", "rlvs:NV_1")
    # nested byte-identical copy in the archive: rejected (only the canonical top-level tree is used)
    assert parse_rlvs(Path("real life violence situations/Real Life Violence Dataset/Violence/V_2.mp4")) is None
    assert parse_rlvs(Path("real life violence situations/Violence/V_1.mp4")) is None  # duplicate copy tree
    assert parse_rlvs(Path("Real Life Violence Dataset/Other/x.mp4")) is None


def test_probe_cache_roundtrip(tmp_path):
    import numpy as np

    cv2 = pytest.importorskip("cv2")
    from vio.data.manifest import build_manifest

    root = tmp_path / "Real Life Violence Dataset" / "Violence"
    root.mkdir(parents=True)
    vw = cv2.VideoWriter(str(root / "V_1.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for i in range(7):
        vw.write(np.full((24, 32, 3), i * 30, np.uint8))
    vw.release()
    pc = tmp_path / "probe.parquet"
    df1, _ = build_manifest(tmp_path, "rlvs", workers=1, probe_cache=pc)
    assert pc.exists()
    df2, _ = build_manifest(tmp_path, "rlvs", workers=1, probe_cache=pc)
    assert df1.equals(df2) and int(df1.n_frames.iloc[0]) == 7


def test_hockey_parser():
    from vio.data.manifest import parse_hockey

    assert parse_hockey(Path("data/fi100_xvid.avi")) == (1, "none", "hockey:fi100_xvid")
    assert parse_hockey(Path("data/no7_xvid.avi")) == (0, "none", "hockey:no7_xvid")
    assert parse_hockey(Path("data/readme.txt")) is None
