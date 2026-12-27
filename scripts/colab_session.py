"""Laptop-side driver for one Colab session (D-002, D-005). Subcommands:

  start  --name N --gpu A100|L4|T4|CPU [--high-mem] [--retry-min 150]
  deploy --name N --gpu G --queue queue/<file>.sqlite [--max-hours 2.5]
  poll   --name N            (download finished job tars, verify, extract, rclone to Drive)
  finish --name N            (final poll, fetch shard+queue, merge shard into ledger, stop VM, budget row)

Every start/stop is appended to docs/BUDGET.md by code. CU = measured hours x rate in
configs/colab_rates.yaml (rates labelled estimate/measured there).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

STATE = ROOT / "scratch/colab_sessions.json"


def drive_path(rel: str) -> str:
    c = yaml.safe_load((ROOT / "configs/drive.yaml").read_text())
    return f"{c['remote']}{c['root']}/{rel}"


def drive_copy(src: Path, rel: str) -> None:
    """Best effort: a failed Drive sync is reported loudly and recorded, never silently ignored."""
    r = subprocess.run(["rclone", "copy", str(src), drive_path(rel)], text=True, capture_output=True, timeout=3600)
    if r.returncode:
        msg = f"{datetime.now().isoformat(timespec='seconds')} DRIVE SYNC FAILED {src} -> {drive_path(rel)}: {r.stderr.strip()[-200:]}\n"
        print("[drive] " + msg, flush=True)
        with open(ROOT / "scratch/drive_sync_failures.log", "a") as f:
            f.write(msg)


def run(cmd: list[str], check=True, timeout=None) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r


def _state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def _save(s: dict) -> None:
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1))


def start(a):
    cmd = ["colab", "new", "-s", a.name] + ([] if a.gpu == "CPU" else ["--gpu", a.gpu]) + (["--high-mem"] if a.high_mem else [])
    t_end = time.time() + a.retry_min * 60
    attempt = 0
    while True:
        attempt += 1
        r = run(cmd, check=False, timeout=900)
        if r.returncode == 0:
            break
        print(f"[start] attempt {attempt} failed: {(r.stderr or r.stdout).strip()[-300:]}", flush=True)
        if time.time() > t_end:
            raise SystemExit("could not allocate runtime within retry window")
        time.sleep(120)
    s = _state()
    s[a.name] = {"gpu": a.gpu, "high_mem": a.high_mem, "start": time.time(),
                 "start_iso": datetime.now().isoformat(timespec="seconds")}
    _save(s)
    print(f"[start] {a.name} READY after {attempt} attempt(s)")


def deploy(a):
    commit = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.strip()
    dirty = [x for x in run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]).stdout.splitlines()
             if not x.endswith("ledger/ledger.jsonl")]  # the bundle is HEAD; a growing local ledger is irrelevant
    if dirty:
        raise SystemExit("commit first: the VM runs a pinned commit")
    bundle = ROOT / "scratch/gatv.bundle"
    if not a.skip_upload:  # --skip-upload: retry the bootstrap only (bundle/queue/data already on the VM)
        run(["git", "-C", str(ROOT), "bundle", "create", str(bundle), "HEAD", "main"])
        for src, dst in ((bundle, "/content/gatv.bundle"), (ROOT / a.queue, "/content/queue.sqlite")):
            for attempt in range(1, 6):  # slow/unstable uplink: retry small uploads
                try:
                    run(["colab", "upload", "-s", a.name, str(src), dst], timeout=900)
                    break
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    print(f"[deploy] upload {dst} attempt {attempt} failed: {str(e)[-200:]}", flush=True)
                    if attempt == 5:
                        raise
                    time.sleep(30)
        for i, d in enumerate(a.data or []):  # tarballs of repo-relative paths (e.g. caches/graph_pg/<key>)
            run(["colab", "upload", "-s", a.name, str(ROOT / d), f"/content/gatv_data_{i:02d}.tar"], timeout=7200)
    else:
        commit = run(["git", "-C", str(ROOT), "bundle", "list-heads", str(bundle), "HEAD"]).stdout.split()[0]
    drive_env = []
    if a.drive_data:  # copy repo-relative dirs from the Drive backup (already synced by drive_sync.sh): no uplink use
        spec = []
        for d in a.drive_data:
            files = [f for f in (ROOT / d).rglob("*") if f.is_file()]
            spec.append(f"{d}:{len(files)}:{sum(f.stat().st_size for f in files)}")  # bootstrap verifies count+bytes
        # drivemount needs an interactive browser approval + Enter: the operator runs `colab drivemount` first
        chk = run(["colab", "exec", "-s", a.name, "-f", str(ROOT / "colab/check_mount.py")], check=False)
        if "MOUNTED" not in chk.stdout:
            raise SystemExit("Drive not mounted on the VM: run `colab drivemount -s NAME /content/drive` first")
        c = yaml.safe_load((ROOT / "configs/drive.yaml").read_text())
        drive_env = ["--env", f"GATV_DRIVE_DATA={','.join(spec)}",
                     "--env", f"GATV_DRIVE_ROOT=/content/drive/MyDrive/{c['root']}"]
    run(["colab", "upload", "-s", a.name, str(ROOT / "colab/bootstrap.py"), "/content/bootstrap.py"])
    r = run(["colab", "exec", "-s", a.name, "-f", str(ROOT / "colab/bootstrap.py"), "--timeout", "300", *drive_env,
             "--env", "GATV_DETACH=1", "--env", f"GATV_COMMIT={commit}", "--env", f"GATV_SESSION={a.name}",
             "--env", f"GATV_GPU={a.gpu}", "--env", f"GATV_MAX_HOURS={a.max_hours}"], check=False, timeout=600)
    if "BOOTSTRAP_DETACHED" not in r.stdout:
        print(r.stdout[-4000:], r.stderr[-2000:])
        raise SystemExit("bootstrap did not start")
    # the bootstrap runs detached on the VM (Drive copy can take long): poll its log, never one blocking exec
    t0, tail = time.time(), ""
    while time.time() - t0 < 5400:
        time.sleep(60)
        try:
            q = run(["colab", "exec", "-s", a.name, "--timeout", "60", "-f", str(ROOT / "colab/bootstrap_tail.py")],
                    check=False, timeout=180)
        except subprocess.TimeoutExpired:  # a slow link must not abort deploy: the bootstrap runs detached anyway
            print(f"[deploy] {time.time() - t0:.0f}s log check timed out; retrying", flush=True)
            continue
        tail = q.stdout
        prog = [x for x in tail.splitlines() if x.startswith(("drive copy", "env hash", "GPU:"))]
        print(f"[deploy] {time.time() - t0:.0f}s {prog[-1] if prog else '(waiting)'}", flush=True)
        if "WORKER_STARTED" in tail:
            break
        if "BOOTSTRAP_EXIT" in tail or "FAILED" in tail or "mismatch" in tail:
            print(tail[-4000:])
            raise SystemExit("bootstrap failed (see output); stop the runtime if it cannot be fixed in 15 min")
    else:
        raise SystemExit("bootstrap did not finish in 90 min")
    # keep the kernel BUSY while the worker runs (an idle kernel lets Colab reclaim the VM): a detached hold cell
    hold_log = open(ROOT / f"scratch/logs/hold_{a.name}.log", "a")  # noqa: SIM115
    subprocess.Popen(["colab", "exec", "-s", a.name, "--timeout", str(int(a.max_hours * 3600 + 3600)),
                      "-f", str(ROOT / "colab/hold.py")], stdout=hold_log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    print("[deploy] hold cell started", flush=True)
    s = _state()
    s[a.name].update({"commit": commit, "queue": a.queue})
    _save(s)


def _remote_ls(name: str) -> dict:
    # Jupyter contents API (`colab ls`), not the kernel: the kernel is kept busy by the hold cell (colab/hold.py)
    def ls(path):
        r = subprocess.run(["colab", "ls", "-s", name, path], text=True, capture_output=True, timeout=300)
        out = [x for x in r.stdout.splitlines() if not x.startswith("[colab]") and x.strip()]
        msg = (r.stdout + r.stderr).lower()
        if r.returncode and ("session" in msg or ("not found" not in msg and "404" not in msg)):
            raise RuntimeError(f"remote ls failed: {r.stdout[-500:]} {r.stderr[-500:]}")  # lost runtime / other error
        if r.returncode:
            return []  # the directory does not exist yet
        return out
    out = ls("content/out")
    ready = sorted(f for f in ls("content/out/ready") if f.endswith(".tar")) if "ready/" in out else []
    return {"ready": ready, "done": "WORKER_DONE.json" in out}


def _verify_extract(tar_path: Path, dest_root: Path) -> str:
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                raise RuntimeError(f"unsafe member {m.name}")
        t.extractall(dest_root, filter="data")
    jid = tar_path.stem
    d = dest_root / jid
    for line in (d / "SHA256SUMS").read_text().splitlines():
        h, rel = line.split("  ", 1)
        if sha256_file(d / rel) != h:
            raise RuntimeError(f"{jid}/{rel}: hash mismatch after transfer")
    return jid


def poll(a):
    st = _remote_ls(a.name)
    dest = ROOT / "runs/colab" / a.name
    (ROOT / "scratch/colab_dl").mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    for f in st["ready"]:
        if (dest / Path(f).stem).exists():
            continue
        local = ROOT / "scratch/colab_dl" / f
        run(["colab", "download", "-s", a.name, f"/content/out/ready/{f}", str(local)], timeout=1800)
        jid = _verify_extract(local, dest)
        drive_copy(dest / jid, f"runs/colab/{a.name}/{jid}")
        print(f"[poll] fetched+verified+synced {jid}", flush=True)
    print(f"[poll] ready={len(st['ready'])} worker_done={st['done']}")
    return st


def finish(a):
    lost = getattr(a, "lost", False)  # runtime already gone (e.g. dropped connection): nothing to fetch or stop
    if not lost:
        poll(a)
    s = _state()[a.name]
    dest = ROOT / "runs/colab" / a.name
    for remote, local in [(f"/content/out/ledger_shard_{a.name}.jsonl", dest / "ledger_shard.jsonl"),
                          ("/content/queue.sqlite", dest / "queue_after.sqlite"),
                          (f"/content/out/worker_{a.name}.log", dest / "worker.log")] * (not lost):
        run(["colab", "download", "-s", a.name, remote, str(local)], check=False, timeout=900)
    if not lost:
        run(["colab", "stop", "-s", a.name], check=False, timeout=300)
    hours = (time.time() - s["start"]) / 3600
    rates = yaml.safe_load((ROOT / "configs/colab_rates.yaml").read_text())
    key = s["gpu"] + ("_highmem" if s.get("high_mem") and s["gpu"] == "A100" else "")
    rate = rates[key]["cu_per_hour"]
    n = 0
    shard = dest / "ledger_shard.jsonl"
    if shard.exists():
        n = ledger.merge_shard(ROOT / "ledger/ledger.jsonl", shard, a.name)
    if dest.exists():
        drive_copy(dest, f"runs/colab/{a.name}")
    row = (f"| auto | {s['start_iso'][:10]} | {a.name} | {s['gpu']}{' high-RAM' if s.get('high_mem') else ''} | "
           f"{s['start_iso'][11:16]} | {datetime.now().strftime('%H:%M')} | {hours:.2f} | "
           f"{hours * rate:.2f} ({rates[key]['source']}) | {n} ledger entries{' (runtime lost; hours to now, upper bound)' if lost else ''} | runs/colab/{a.name} |\n")
    with open(ROOT / "docs/BUDGET.md", "a") as f:
        f.write(row)
    print(f"[finish] stopped {a.name}: {hours:.2f} h, ≈{hours * rate:.2f} CU, merged {n} entries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start")
    p.add_argument("--name", required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--high-mem", action="store_true")
    p.add_argument("--retry-min", type=float, default=150)
    p = sub.add_parser("deploy")
    p.add_argument("--name", required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--queue", required=True)
    p.add_argument("--max-hours", type=float, default=2.5)
    p.add_argument("--data", nargs="*", help="tar files (repo-relative paths inside) to unpack into the VM repo")
    p.add_argument("--skip-upload", action="store_true", help="retry bootstrap only; files already on the VM")
    p.add_argument("--drive-data", nargs="*", help="repo-relative dirs to copy from the mounted Drive backup")
    for c in ("poll", "finish"):
        p = sub.add_parser(c)
        p.add_argument("--name", required=True)
        if c == "finish":
            p.add_argument("--lost", action="store_true", help="runtime already gone: log budget only")
    a = ap.parse_args()
    {"start": start, "deploy": deploy, "poll": poll, "finish": finish}[a.cmd](a)
