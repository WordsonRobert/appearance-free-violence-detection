import json

import pytest

from vio.integrity import ledger as L


def _e(i, status="ok", **kw):
    return {"job_id": f"j{i}", "kind": "test", "status": status, **kw}


def test_empty_ledger_head_is_genesis(tmp_path):
    assert L.verify(tmp_path / "l.jsonl") == L.GENESIS


def test_chain_and_tamper_detection(tmp_path):
    p = tmp_path / "l.jsonl"
    for i in range(4):
        L.append(p, _e(i, outputs={"pred": f"{i:064x}"}))
    head = L.verify(p)
    assert head == L.read_entries(p)[-1]["entry_hash"]

    lines = p.read_text().splitlines()
    e = json.loads(lines[1])
    e["status"] = "failed"
    lines[1] = json.dumps(e, sort_keys=True)
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(L.LedgerError):
        L.verify(p)


def test_deletion_detected(tmp_path):
    p = tmp_path / "l.jsonl"
    for i in range(3):
        L.append(p, _e(i))
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], lines[2]]) + "\n")
    with pytest.raises(L.LedgerError):
        L.verify(p)


@pytest.mark.parametrize("bad", ["done", "excluded:", "OK"])
def test_bad_status_rejected(tmp_path, bad):
    with pytest.raises(L.LedgerError):
        L.append(tmp_path / "l.jsonl", _e(0, status=bad))


def test_excluded_status_allowed(tmp_path):
    L.append(tmp_path / "l.jsonl", _e(0, status="excluded:nan_loss"))


def test_cannot_preset_hashes(tmp_path):
    with pytest.raises(L.LedgerError):
        L.append(tmp_path / "l.jsonl", {**_e(0), "prev_hash": L.GENESIS})


def test_merge_shard_idempotent(tmp_path):
    main, shard = tmp_path / "l.jsonl", tmp_path / "s.jsonl"
    L.append(main, _e(0))
    for i in range(1, 4):
        L.append(shard, _e(i, outputs={"pred": f"{i:064x}"}))
    assert L.merge_shard(main, shard, "sess1") == 3
    assert L.merge_shard(main, shard, "sess1") == 0
    L.verify(main)
    assert len(L.read_entries(main)) == 4
    assert L.output_hash_listed(main, f"{2:064x}")
    assert not L.output_hash_listed(main, f"{9:064x}")


def test_ledger_redirect_to_shard(tmp_path, monkeypatch):
    from vio.integrity import ledger

    main = tmp_path / "ledger" / "ledger.jsonl"
    shard = tmp_path / "out" / "shard.jsonl"
    monkeypatch.setenv("VIO_LEDGER_REDIRECT", str(shard))
    ledger.append(main, {"job_id": "x", "kind": "t", "status": "ok", "start": "s", "end": "e"})
    assert not main.exists() and shard.exists()
    monkeypatch.delenv("VIO_LEDGER_REDIRECT")
    ledger.append(main, {"job_id": "y", "kind": "t", "status": "ok", "start": "s", "end": "e"})
    assert main.exists()
