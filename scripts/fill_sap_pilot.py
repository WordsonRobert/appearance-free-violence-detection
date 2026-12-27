"""Replace the SAP §4 **[PILOT]** markers with values computed by scripts/pilot_stats.py (never typed by hand).

python scripts/fill_sap_pilot.py

Reads results/pilot/pilot_stats.json (must be listed in the ledger with the same hash), edits docs/SAP.md in place,
and appends a ledger entry with the before/after SAP hashes.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402


def main():
    f = ROOT / "results/pilot/pilot_stats.json"
    h = sha256_file(f)
    if not ledger.output_hash_listed(ROOT / "ledger/ledger.jsonl", h):
        raise SystemExit("pilot_stats.json is not ledger-listed")
    P = json.loads(f.read_text())["pooled"]
    sap = ROOT / "docs/SAP.md"
    before = sha256_file(sap)
    s = sap.read_text()
    src = f"(source: results/pilot/pilot_stats.json, sha256 {h[:16]})"
    s = s.replace("## 4. Seeds and power **[PILOT]**", "## 4. Seeds and power")
    s = s.replace("SE_diff = √(2·SE²·(1−r)) with Hanley–McNeil SE at the pilot AUROC. Values: **[PILOT]**.",
                  "SE_diff = √(2·SE²·(1−r)) with Hanley–McNeil SE at the pilot AUROC. Values "
                  f"{src}: σ_seed = {P['sigma_seed']:.4f}, ψ = {P['psi']:.4f}, r = {P['r']:.4f}, pilot AUROC "
                  f"(CIGN-2D) = {P['pilot_auroc_B']:.4f} → GNN seeds per model = {P['seeds_per_gnn']}; paired-accuracy "
                  f"MDE = {P['mde_paired_accuracy_rwf400']:.4f}; SE(AUROC) = {P['se_auroc_hanley_mcneil']:.4f}, "
                  f"SE_diff = {P['se_diff_auroc']:.4f}, paired-AUROC MDE = {P['mde_paired_auroc_rwf400']:.4f}.")
    s = s.replace("- Non-inferiority power for H2 at Δ=0.05: **[PILOT]** (true difference 0 and −0.02).",
                  f"- Non-inferiority power for H2 at Δ=0.05 {src}: {P['ni_power_margin0.05_true0']:.3f} "
                  f"(true difference 0) and {P['ni_power_margin0.05_true-0.02']:.3f} (true difference −0.02).")
    if "**[PILOT]**" in s.split("## 4.")[1].split("## 5.")[0]:
        raise SystemExit("unfilled [PILOT] marker remains in §4")
    sap.write_text(s)
    t = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"fill-sap-pilot-{t}", "kind": "fill_sap_pilot", "status": "ok", "start": t, "end": t,
        "inputs": {"results/pilot/pilot_stats.json": h}, "outputs": {"docs/SAP.md": sha256_file(sap)},
        "result": {"sap_before": before}})
    print("SAP §4 filled", sha256_file(sap)[:16])


if __name__ == "__main__":
    main()
