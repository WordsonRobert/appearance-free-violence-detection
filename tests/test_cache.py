import pytest

from vio.integrity import cache as C

MK = {"stage": "det", "extractor": "yolo11", "version": "8.3", "weights_sha256": "a" * 64,
      "config": {"conf": 0.25}, "input_hash": "b" * 64, "env_hash": "c" * 64}


def test_write_verify_and_immutability(tmp_path):
    with C.CacheWriter(tmp_path, MK) as w:
        (w.path / "x.txt").write_text("hello")
    d = C.cache_dir(tmp_path, MK)
    assert C.is_complete(d)
    assert C.verify(d)["files"]["x.txt"]
    with pytest.raises(C.CacheError):
        C.CacheWriter(tmp_path, MK)
    (d / "x.txt").write_text("tampered")
    with pytest.raises(C.CacheError):
        C.verify(d)


def test_key_changes_with_config(tmp_path):
    assert C.cache_key(MK) != C.cache_key({**MK, "config": {"conf": 0.4}})


def test_failed_write_not_promoted(tmp_path):
    with pytest.raises(RuntimeError):
        with C.CacheWriter(tmp_path, MK) as w:
            (w.path / "x").write_text("1")
            raise RuntimeError("boom")
    assert not C.is_complete(C.cache_dir(tmp_path, MK))


def test_missing_key_field():
    with pytest.raises(C.CacheError):
        C.cache_key({"stage": "det"})
