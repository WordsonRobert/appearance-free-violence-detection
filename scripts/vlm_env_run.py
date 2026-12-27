"""Run scripts/vlm_zeroshot.py on a Colab VM inside the pinned VLM environment (env/colab-vlm-requirements.txt):
the pinned packages are pip-installed into /content/vlmenv (once) and put first on PYTHONPATH, so the training
environment of the VM is untouched. Arguments are passed through to vlm_zeroshot.py."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = Path("/content/vlmenv")
reqs = [r for r in (ROOT / "env/colab-vlm-requirements.txt").read_text().splitlines() if r and not r.startswith("#")]
if not (T / ".ok").exists():
    # the VM venv is made by uv and has no pip: install with uv when it is present, else with pip
    uv = shutil.which("uv")
    cmd = ([uv, "pip", "install", "-q", "--no-deps", "--python", sys.executable, "--target", str(T)] if uv
           else [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(T)])
    subprocess.run([*cmd, *reqs], check=True)
    (T / ".ok").write_text("\n".join(reqs))
env = {**os.environ, "PYTHONPATH": f"{T}:{os.environ.get('PYTHONPATH', '')}"}
sys.exit(subprocess.run([sys.executable, str(ROOT / "scripts/vlm_zeroshot.py"), *sys.argv[1:]], env=env).returncode)
