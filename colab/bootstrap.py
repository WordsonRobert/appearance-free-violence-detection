# Executed on the Colab VM via `colab exec -s <name> -f colab/bootstrap.py --env ...`.
# Expects (uploaded by scripts/colab_session.py deploy): /content/gatv.bundle, /content/queue.sqlite.
# Env vars: GATV_COMMIT (pinned commit), GATV_SESSION, GATV_GPU (expected: A100|L4|T4|any),
#           GATV_MAX_HOURS, GATV_ALLOW_GPU_MISMATCH (0/1).
# Leaves the worker running in the background and returns immediately.
import os
import shutil
import subprocess
import time
import sys

E = os.environ
if E.get("GATV_DETACH") == "1" and E.get("GATV_CHILD") != "1":
    # long bootstraps (Drive copies) must not depend on one `colab exec` connection: re-run detached (deploy uploads
    # this file to /content/bootstrap.py), log to /content/out/bootstrap.log
    os.makedirs("/content/out", exist_ok=True)
    if os.path.exists("/content/out/bootstrap.log"):
        os.replace("/content/out/bootstrap.log", f"/content/out/bootstrap.prev.{int(time.time())}.log")
    lg = open("/content/out/bootstrap.log", "w")  # noqa: SIM115
    c = subprocess.Popen([sys.executable, "/content/bootstrap.py"], env={**E, "GATV_CHILD": "1"},
                         stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"BOOTSTRAP_DETACHED pid={c.pid}", flush=True)
    sys.exit(0)
commit, session = E["GATV_COMMIT"], E["GATV_SESSION"]
want, max_h = E.get("GATV_GPU", "any"), E.get("GATV_MAX_HOURS", "2.5")


def sh(cmd, check=True):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    if check and r.returncode:
        raise SystemExit(f"FAILED: {cmd}")
    return r.stdout


gpu = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", check=False).strip() or "cpu"
print("GPU:", gpu, "| expected:", want, "| this session burns compute units while it is alive", flush=True)
if want != "any" and want.upper() not in gpu.upper() and E.get("GATV_ALLOW_GPU_MISMATCH") != "1":
    raise SystemExit(f"GPU mismatch: got {gpu}, expected {want}")

if os.path.exists("/content/out/worker.pid"):  # never two workers on one queue (a lost exec may have started one)
    old = open("/content/out/worker.pid").read().strip()
    if old and os.path.exists(f"/proc/{old}"):
        raise SystemExit(f"a worker is still running (pid {old}); poll it instead of bootstrapping again")
sh("rm -rf /content/repo && git clone -q /content/gatv.bundle /content/repo")
sh(f"cd /content/repo && git -c advice.detachedHead=false checkout -q {commit}")
if not os.path.exists("/content/venv/bin/python"):
    sh("pip -q install uv")
    sh("uv venv /content/venv --python 3.11 -q")
# Colab sets UV_SYSTEM_PYTHON=true, which makes `uv pip` ignore VIRTUAL_ENV: target the venv explicitly.
sh("cd /content/repo && uv pip install -q --index-strategy unsafe-best-match --python /content/venv/bin/python "
   "-r env/colab-requirements.txt")
sh("uv pip freeze --python /content/venv/bin/python | tee /content/out_env_freeze.txt | sha256sum > /content/env.sha256")
print("env hash:", open("/content/env.sha256").read().split()[0], flush=True)

# data tarballs uploaded by `colab_session.py deploy --data` (paths relative to the repo root, e.g. caches/...)
for f in sorted(os.listdir("/content")):
    if f.startswith("gatv_data_") and f.endswith(".tar"):
        sh(f"cd /content/repo && tar -xf /content/{f}")
# dirs copied from the mounted Drive backup (`deploy --drive-data`); count and bytes must match the laptop copy
for item in filter(None, E.get("GATV_DRIVE_DATA", "").split(",")):
    rel, n, nbytes = item.rsplit(":", 2)
    src, dst = f"{E['GATV_DRIVE_ROOT']}/{rel}", f"/content/repo/{rel}"
    t0 = time.time()
    todo = [(os.path.join(r, f), os.path.join(dst, os.path.relpath(os.path.join(r, f), src)))
            for r, _, fs in os.walk(src) for f in fs]
    for d in {os.path.dirname(x[1]) for x in todo}:
        os.makedirs(d, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex:  # Drive FUSE is latency-bound per file: copy in parallel
        for i, _ in enumerate(ex.map(lambda x: shutil.copy2(*x), todo), 1):
            if i % 500 == 0:
                print(f"drive copy {rel}: {i}/{len(todo)} files, {time.time() - t0:.0f}s", flush=True)
    files = [os.path.join(r, f) for r, _, fs in os.walk(dst) for f in fs]
    got = (len(files), sum(os.path.getsize(f) for f in files))
    if got != (int(n), int(nbytes)):
        raise SystemExit(f"drive copy mismatch for {rel}: got {got}, expected {(int(n), int(nbytes))}")
    print(f"drive copy {rel}: {got[0]} files {got[1] / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush=True)
os.makedirs("/content/out", exist_ok=True)
if os.path.exists("/content/out/WORKER_DONE.json"):  # left by an earlier worker in this VM: not this worker's end
    os.replace("/content/out/WORKER_DONE.json", f"/content/out/WORKER_DONE.prev.{int(time.time())}.json")
log = open(f"/content/out/worker_{session}.log", "a")
p = subprocess.Popen(
    ["/content/venv/bin/python", "-m", "vio.queue.worker", "--db", "/content/queue.sqlite", "--out", "/content/out",
     "--session", session, "--gpu-type", want, "--max-hours", max_h],
    cwd="/content/repo", env={**E, "PYTHONPATH": "/content/repo/src"}, stdout=log, stderr=subprocess.STDOUT,
    start_new_session=True,
)
open("/content/out/worker.pid", "w").write(str(p.pid))
print(f"WORKER_STARTED pid={p.pid}", flush=True)
sys.stdout.flush()
