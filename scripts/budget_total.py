"""Sum the CU column of docs/BUDGET.md (rows appended by scripts/colab_session.py)."""
import re
from pathlib import Path

TOTAL, RESERVE = 140.0, 0.05
cu = 0.0
for line in (Path(__file__).resolve().parents[1] / "docs/BUDGET.md").read_text().splitlines():
    if line.startswith("|") and not line.startswith("|---") and not line.startswith("| #"):
        cells = [c.strip() for c in line.strip("|").split("|")]
        m = re.match(r"([0-9.]+)", cells[7]) if len(cells) > 7 else None
        if m:
            cu += float(m.group(1))
print(f"CU used ≈ {cu:.2f} / {TOTAL:.0f} ({100 * cu / TOTAL:.1f}%); spendable before reserve: {TOTAL * (1 - RESERVE) - cu:.2f}")
if cu >= 0.8 * TOTAL:
    print("WARNING: >= 80% spent — message the user")
elif cu >= 0.5 * TOTAL:
    print("WARNING: >= 50% spent — message the user")
