"""Locate a ledgered run's output directory: runs/<job_id> (laptop) or runs/colab/<session>/<queue job>/runs/<job_id>
(fetched from a Colab VM by colab_session poll). Callers must still verify output hashes against the ledger."""
from pathlib import Path


def find_run_dir(root: Path, job_id: str) -> Path:
    local = root / "runs" / job_id
    if local.is_dir():
        return local
    hits = sorted((root / "runs" / "colab").glob(f"*/*/runs/{job_id}"))
    if len(hits) > 1:
        raise SystemExit(f"ambiguous run dir for {job_id}: {hits}")
    if not hits:
        raise FileNotFoundError(f"no run dir for {job_id}")
    return hits[0]
