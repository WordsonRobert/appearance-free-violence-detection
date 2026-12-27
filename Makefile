PY ?= $(HOME)/venvs/gatv/bin/python
export PYTHONPATH := src

.PHONY: test lint verify results
test:
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check src tests scripts
verify:
	$(PY) scripts/verify_ledger.py ledger/ledger.jsonl
results: verify
	$(PY) scripts/make_results.py results_manifest.yaml
