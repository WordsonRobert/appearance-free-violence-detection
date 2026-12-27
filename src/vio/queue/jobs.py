"""Preemption-proof SQLite job queue (COMPUTE_AND_PERSISTENCE §5, v2 §A4).

jobs(id, priority, config_hash, spec, status, attempts, heartbeat, gpu_type, worker, updated, note)
status: pending -> running -> done | failed. Lower `priority` number = more urgent (P0 first).
A running job whose heartbeat is older than STALE_S is requeued (resume from its checkpoint);
after MAX_ATTEMPTS claims it is marked failed (and stays in the ledger as failed).
The DB lives on the VM's local disk during a session (D-005); the laptop uploads it at session
start and downloads it with the outputs.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

STALE_S = 300
MAX_ATTEMPTS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  priority INTEGER NOT NULL,
  config_hash TEXT NOT NULL,
  spec TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0,
  heartbeat REAL,
  gpu_type TEXT NOT NULL DEFAULT 'any',
  worker TEXT,
  updated REAL,
  note TEXT
);
CREATE INDEX IF NOT EXISTS jobs_pick ON jobs(status, priority, id);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), timeout=30, isolation_level=None)
    con.execute("PRAGMA journal_mode=DELETE")
    con.executescript(SCHEMA)
    return con


def add(con, job_id: str, priority: int, config_hash: str, spec: dict, gpu_type: str = "any") -> bool:
    cur = con.execute(
        "INSERT OR IGNORE INTO jobs(id, priority, config_hash, spec, gpu_type, updated) VALUES (?,?,?,?,?,?)",
        (job_id, priority, config_hash, json.dumps(spec, sort_keys=True), gpu_type, time.time()),
    )
    return cur.rowcount == 1


def requeue_stale(con, now: float | None = None) -> int:
    now = time.time() if now is None else now
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "UPDATE jobs SET status='failed', note='max attempts after stale heartbeat', updated=? "
            "WHERE status='running' AND heartbeat < ? AND attempts >= ?",
            (now, now - STALE_S, MAX_ATTEMPTS),
        )
        n = con.execute(
            "UPDATE jobs SET status='pending', worker=NULL, note='requeued: stale heartbeat', updated=? "
            "WHERE status='running' AND heartbeat < ?",
            (now, now - STALE_S),
        ).rowcount
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return n


def claim(con, worker: str, gpu_type: str, now: float | None = None) -> dict | None:
    """Atomically claim the most urgent pending job runnable on this GPU type."""
    now = time.time() if now is None else now
    requeue_stale(con, now)
    con.execute("BEGIN IMMEDIATE")
    try:
        row = con.execute(
            "SELECT id, priority, config_hash, spec, attempts FROM jobs "
            "WHERE status='pending' AND (gpu_type='any' OR gpu_type=?) ORDER BY priority, id LIMIT 1",
            (gpu_type,),
        ).fetchone()
        if row is None:
            con.execute("COMMIT")
            return None
        con.execute(
            "UPDATE jobs SET status='running', attempts=attempts+1, heartbeat=?, worker=?, updated=? WHERE id=?",
            (now, worker, now, row[0]),
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"id": row[0], "priority": row[1], "config_hash": row[2], "spec": json.loads(row[3]),
            "attempt": row[4] + 1}


def heartbeat(con, job_id: str, worker: str, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    return con.execute(
        "UPDATE jobs SET heartbeat=?, updated=? WHERE id=? AND worker=? AND status='running'",
        (now, now, job_id, worker),
    ).rowcount == 1


def finish(con, job_id: str, worker: str, ok: bool, note: str = "") -> None:
    st = "done" if ok else "failed"
    n = con.execute(
        "UPDATE jobs SET status=?, note=?, updated=? WHERE id=? AND worker=? AND status='running'",
        (st, note, time.time(), job_id, worker),
    ).rowcount
    if n != 1:
        raise RuntimeError(f"job {job_id} not running under worker {worker}")


def counts(con) -> dict[str, int]:
    return dict(con.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
