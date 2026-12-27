import pytest

from vio.queue import jobs as Q


@pytest.fixture
def con(tmp_path):
    c = Q.connect(tmp_path / "q.sqlite")
    Q.add(c, "b", 1, "h", {"x": 1})
    Q.add(c, "a", 1, "h", {"x": 2}, gpu_type="A100")
    Q.add(c, "z", 0, "h", {"x": 3})
    return c


def test_priority_order_and_gpu_filter(con):
    assert Q.claim(con, "w1", "L4", now=1000)["id"] == "z"
    assert Q.claim(con, "w1", "L4", now=1000)["id"] == "b"
    assert Q.claim(con, "w1", "L4", now=1000) is None  # 'a' needs an A100
    assert Q.claim(con, "w2", "A100", now=1000)["id"] == "a"


def test_add_is_idempotent(con):
    assert not Q.add(con, "b", 5, "h", {})


def test_stale_requeue_and_max_attempts(con):
    j = Q.claim(con, "w1", "any", now=0)
    assert j["id"] == "z" and j["attempt"] == 1
    # heartbeat lost; after STALE_S another worker gets it again
    j2 = Q.claim(con, "w2", "any", now=Q.STALE_S + 1)
    assert j2["id"] == "z" and j2["attempt"] == 2
    assert not Q.heartbeat(con, "z", "w1")  # old worker lost ownership
    j3 = Q.claim(con, "w3", "any", now=2 * Q.STALE_S + 2)
    assert j3["id"] == "z" and j3["attempt"] == 3
    Q.requeue_stale(con, now=10 * Q.STALE_S)
    assert con.execute("SELECT status FROM jobs WHERE id='z'").fetchone()[0] == "failed"


def test_finish(con):
    j = Q.claim(con, "w", "any")
    Q.finish(con, j["id"], "w", ok=True)
    assert Q.counts(con) == {"done": 1, "pending": 2}
    with pytest.raises(RuntimeError):
        Q.finish(con, j["id"], "w", ok=True)
