from vio.integrity import ledger


def test_live_entries_respects_order(tmp_path):
    p = tmp_path / "ledger" / "ledger.jsonl"
    for jid in ("a", "b"):
        ledger.append(p, {"job_id": jid, "kind": "x", "status": "ok"})
    ledger.append(p, {"job_id": "supersede-a", "kind": "supersede", "status": "ok", "source_run": "a"})
    ledger.append(p, {"job_id": "a", "kind": "x", "status": "ok"})  # rerun reusing the id stays live
    live = [e["job_id"] for e in ledger.live_entries(p)]
    assert live == ["b", "supersede-a", "a"]
