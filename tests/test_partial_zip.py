import zipfile

import pytest

from vio.data.partial_zip import extract_complete, iter_complete_entries


def _make_zip(p, n=5, method=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(p, "w", compression=method) as z:
        for i in range(n):
            z.writestr(f"train/Fight/c{i}.avi", bytes([i]) * (1000 + 37 * i))


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED])
def test_full_archive_roundtrip(tmp_path, method):
    p = tmp_path / "a.zip"
    _make_zip(p, method=method)
    names = extract_complete(p, tmp_path / "out")
    assert names == [f"train/Fight/c{i}.avi" for i in range(5)]
    for i in range(5):
        assert (tmp_path / "out" / names[i]).read_bytes() == bytes([i]) * (1000 + 37 * i)


def test_truncated_archive_yields_only_complete(tmp_path):
    p = tmp_path / "a.zip"
    _make_zip(p, method=zipfile.ZIP_STORED)
    full = p.read_bytes()
    entries = list(iter_complete_entries(p))
    cut = entries[2].data_offset + 10  # inside entry 2
    q = tmp_path / "a.zip.part"
    q.write_bytes(full[:cut])
    got = [e.name for e in iter_complete_entries(q)]
    assert got == [entries[0].name, entries[1].name]


def test_limit(tmp_path):
    p = tmp_path / "a.zip"
    _make_zip(p)
    assert len(extract_complete(p, tmp_path / "o", limit=2)) == 2
