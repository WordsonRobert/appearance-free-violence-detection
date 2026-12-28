"""Phase 6: generate colab/reviewer.ipynb (reviewer reproduction notebook) and colab/reviewer_cells/*.py (the same
cells as plain scripts, used to test the notebook headlessly on a Colab VM).

python scripts/make_reviewer_notebook.py

Part A (CPU, < 10 min): clone the repository, fetch + verify the tables bundle, verify the hash-chained ledger and the
Merkle root of the sealed predictions, rebuild every table/figure with `make results`, and check the rebuilt tables are
byte-identical to the committed ones. Part B (GPU, T4, < 30 min): fetch the retrain bundle and retrain one CIGN-3D seed
on RWF-2000 (selected configuration c3, seed 0), then compare its validation AUROC with the logged value and report its
RWF-2000 test AUROC. Bundle locations are parameters: the Zenodo record in scripts/release_ids.py (D-058).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from release_ids import PUBLIC_URL, RELEASE_TAG, zenodo_file  # noqa: E402

CELLS = [
    ("md", "# Reviewer reproduction — appearance-free relational violence detection\n"
           "Part A rebuilds every table and figure from the released per-clip predictions on CPU (< 10 min). "
           "Part B retrains one CIGN-3D seed on a T4 GPU (< 30 min). Nothing here reads anything but released files; "
           "every check prints PASS/FAIL."),
    ("code", "params", "# --- parameters (release values; Zenodo DOI in README.md) ---\n"
     f"REPO_URL = '{PUBLIC_URL}.git'\n"
     f"REPO_REF = '{RELEASE_TAG}'\n"
     f"TABLES_BUNDLE_URL = '{zenodo_file('gat_tables_bundle.tar.gz')}'  # or '' and upload the file to /content\n"
     f"RETRAIN_BUNDLE_URL = '{zenodo_file('gat_retrain_bundle.tar.gz')}'  # Part B only\n"
     "WORK = '/content/gat'"),
    ("code", "a1_setup", "import os, subprocess, sys, hashlib, json\n"
     "def sh(c):\n    print('$', c); r = subprocess.run(c, shell=True, text=True); assert r.returncode == 0, c\n"
     "if not os.path.exists(WORK):\n    sh(f'git clone -q {REPO_URL} {WORK}')\n"
     "os.chdir(WORK)\nif os.path.isdir('.git'): sh(f'git checkout -q {REPO_REF}')\n"
     "sh('pip -q install -r env/release-requirements.txt')\n"
     "os.environ['PYTHONPATH'] = WORK + '/src'; os.environ.pop('GATV_AGE_KEY', None)"),
    ("code", "a2_bundle", "def fetch(url, name):\n"
     "    dst = f'/content/{name}'\n"
     "    if url and not os.path.exists(dst):\n        sh(f'curl -sSL -o {dst} \"{url}\"')\n"
     "    assert os.path.exists(dst), f'{name} missing: set its URL or upload it to /content'\n    return dst\n"
     "def sha256(p):\n    h = hashlib.sha256()\n    with open(p, 'rb') as f:\n"
     "        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)\n    return h.hexdigest()\n"
     "tb = fetch(TABLES_BUNDLE_URL, 'gat_tables_bundle.tar.gz')\n"
     "man = json.load(open('results/release_manifest.json')) if os.path.exists('results/release_manifest.json') else None\n"
     "if man: print('bundle sha256', 'PASS' if sha256(tb) == man['tables']['sha256'] else 'FAIL')\n"
     "sh(f'tar -xzf {tb} -C {WORK}')"),
    ("code", "a3_verify", "sh('python scripts/verify_ledger.py')\n"
     "out = subprocess.run('python scripts/merkle_sealed.py --check', shell=True, capture_output=True, text=True).stdout\n"
     "chk = json.loads([l for l in out.splitlines() if l.startswith('{')][-1])\n"
     "committed = json.load(open('results/sealed/merkle.json'))['root']\n"
     "print('Merkle root', chk['root'], 'PASS' if chk['root'] == committed and chk['problems'] == 0 else 'FAIL')"),
    ("code", "a4_rebuild", "import time; t = time.time()\n"
     "sh('python scripts/make_results.py')\n"
     "print(f'rebuild took {time.time() - t:.0f} s')\n"
     "diff = subprocess.run('git diff --stat -- results/tables/*.csv', shell=True, capture_output=True, text=True).stdout\n"
     "print('tables byte-identical to the committed ones:', 'PASS' if not diff.strip() else 'FAIL\\n' + diff)"),
    ("md", "## Part B — retrain one CIGN-3D seed (Runtime → Change runtime type → T4 GPU)"),
    ("code", "b1_retrain", "import torch; assert torch.cuda.is_available(), 'needs a GPU runtime'\n"
     "rb = fetch(RETRAIN_BUNDLE_URL, 'gat_retrain_bundle.tar.gz'); sh(f'tar -xzf {rb} -C {WORK}')\n"
     "t = time.time()\n"
     "r = subprocess.run('python scripts/train_pg.py --model cign3d --rung L8 --protocol rwf --seeds 0 --tcfg c3 '\n"
     "                   '--pack-size 1 --score-test --tag=-reviewer', shell=True, capture_output=True, text=True)\n"
     "print(r.stdout[-2000:], r.stderr[-2000:]); assert r.returncode == 0\n"
     "print(f'retrain took {time.time() - t:.0f} s')"),
    ("code", "b2_compare", "import glob, pandas as pd\n"
     "sys.path.insert(0, WORK + '/src'); sys.path.insert(0, WORK + '/scripts')\n"
     "from vio.integrity.ledger import live_entries\n"
     "from vio.eval.metrics import auroc\n"
     "E = live_entries('ledger/ledger.jsonl')\n"
     "ref = [e for e in E if e.get('kind') == 'tune_pg' and e.get('status') == 'ok' and e['config'].get('model') == 'CIGN3D'\n"
     "       and e['config'].get('protocol') == 'rwf'][-1]\n"
     "logged = ref['result']['val_auroc_per_seed'][6]  # tuning pack order c1..c4 x seeds 0-2 -> c3 seed 0 = index 6\n"
     "new = [e for e in E if e.get('kind') == 'train_pg' and 'reviewer' in e['job_id']][-1]\n"
     "print('validation AUROC: logged (c3, seed 0)', round(logged, 4), '| retrained', new['result']['val_auroc_mean'])\n"
     "t = pd.read_parquet(glob.glob(f\"runs/{new['job_id']}/test_scores.parquet\")[0])\n"
     "lab = pd.read_parquet('release/labels/rwf2000_test_labels.parquet').set_index('clip_id').label\n"
     "print('RWF-2000 test AUROC of the retrained seed:', round(auroc(lab.loc[t.clip_id].to_numpy(), t.prob.to_numpy()), 4))\n"
     "print('Note: one seed on different hardware/software; compare with the per-seed spread in T2 (seed mean ± SD).')"),
]


def main():
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                           "accelerator": "GPU", "colab": {"provenance": []}}, "cells": []}
    d = ROOT / "colab/reviewer_cells"
    d.mkdir(parents=True, exist_ok=True)
    for c in CELLS:
        if c[0] == "md":
            nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": c[1]})
        else:
            nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                "source": c[2]})
            (d / f"{c[1]}.py").write_text(c[2] + "\n")
    (ROOT / "colab/reviewer.ipynb").write_text(json.dumps(nb, indent=1))
    print("wrote colab/reviewer.ipynb and", len(list(d.glob("*.py"))), "cell scripts")


if __name__ == "__main__":
    main()
