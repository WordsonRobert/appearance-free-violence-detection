"""`make results` machinery.

results_manifest.yaml:
  entries:
    - key: rwf.l2.seed0            # macro namespace
      file: runs/<hash>/<seed>/predictions_val.parquet
      sha256: <hex>                # must match the file AND be listed as an output of an ok ledger entry
      split: val
      threshold: 0.5               # chosen on validation by the run (copied from its record)

Every number written into LaTeX goes through `macro()`, producing
`\\newcommand{\\resKEY}{VALUE}% src=<sha256>`; tables reference only the macros.
`check_tex` fails if a generated .tex contains a bare digit outside a macro definition.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml

from ..integrity.hashing import sha256_file
from ..integrity.ledger import output_hash_listed
from .metrics import compute_all


class ResultsError(RuntimeError):
    pass


def load_entries(manifest_path: str | Path, ledger_path: str | Path) -> list[dict]:
    m = yaml.safe_load(Path(manifest_path).read_text()) or {}
    out = []
    for e in m.get("entries", []):
        f = Path(e["file"])
        h = sha256_file(f)
        if h != e["sha256"]:
            raise ResultsError(f"{f}: sha256 mismatch with results_manifest")
        if not output_hash_listed(ledger_path, h):
            raise ResultsError(f"{f}: not an output of any ok ledger entry")
        out.append(e)
    return out


def metrics_for(entry: dict) -> dict:
    df = pd.read_parquet(entry["file"])
    df = df[df["split"] == entry["split"]]
    return compute_all(df["label"].to_numpy(), df["prob"].to_numpy(), float(entry["threshold"]))


def _macro_name(key: str) -> str:
    parts = re.split(r"[^A-Za-z0-9]+", key)
    words = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
             "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
    name = "".join(p.capitalize() for p in parts if p)
    return "res" + "".join(words.get(ch, ch) for ch in name)


def macro(key: str, value: float, src_sha: str, fmt: str = "{:.3f}") -> str:
    return f"\\newcommand{{\\{_macro_name(key)}}}{{{fmt.format(value)}}}% src={src_sha}"


_DEF = re.compile(r"^\\newcommand\{\\res[A-Za-z]+\}\{[-0-9.]+\}% src=[0-9a-f]{64}$")


def check_tex(text: str) -> None:
    for i, line in enumerate(text.splitlines(), 1):
        if line.startswith("\\newcommand{\\res"):
            if not _DEF.match(line):
                raise ResultsError(f"line {i}: malformed result macro")
            continue
        stripped = re.sub(r"\\res[A-Za-z]+", "", line)
        stripped = re.sub(r"%.*$", "", stripped)
        if re.search(r"\d", stripped):
            raise ResultsError(f"line {i}: bare number outside a \\res macro: {line!r}")
