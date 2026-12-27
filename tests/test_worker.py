import json
import tarfile

from vio.integrity import ledger
from vio.queue import jobs as Q
from vio.queue import worker as W


@W.handler("echo")
def _echo(spec, out):
    (out / "pred.txt").write_text(str(spec["v"]))
    return {"v": spec["v"]}


@W.handler("boom")
def _boom(spec, out):
    raise ValueError("planned failure")


def test_worker_end_to_end(tmp_path):
    db = tmp_path / "q.sqlite"
    con = Q.connect(db)
    Q.add(con, "j1", 0, "h1", {"kind": "echo", "v": 7})
    Q.add(con, "j2", 1, "h2", {"kind": "boom"})
    con.close()
    W.main(["--db", str(db), "--out", str(tmp_path / "out"), "--session", "s1", "--max-hours", "0.1"])
    out = tmp_path / "out"
    shard = out / "ledger_shard_s1.jsonl"
    ledger.verify(shard)
    es = ledger.read_entries(shard)
    assert [e["status"] for e in es] == ["ok", "failed"]
    assert "pred.txt" in es[0]["outputs"] and es[1]["error"].startswith("ValueError")
    with tarfile.open(out / "ready/j1.tar") as t:
        assert "j1/SHA256SUMS" in t.getnames()
    assert not (out / "ready/j2.tar").exists()
    s = json.loads((out / "WORKER_DONE.json").read_text())
    assert s["ok"] == 1 and s["failed"] == 1 and s["reason"] == "drained"
    # merging into a main ledger works
    assert ledger.merge_shard(tmp_path / "main.jsonl", shard, "s1") == 2
