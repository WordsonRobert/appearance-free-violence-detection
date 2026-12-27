from vio.integrity.rundirs import find_run_dir


def test_find_run_dir(tmp_path):
    (tmp_path / "runs/a").mkdir(parents=True)
    (tmp_path / "runs/colab/s1/job/runs/b").mkdir(parents=True)
    assert find_run_dir(tmp_path, "a") == tmp_path / "runs/a"
    assert find_run_dir(tmp_path, "b") == tmp_path / "runs/colab/s1/job/runs/b"
