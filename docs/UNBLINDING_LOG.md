# Unblinding log (SAP §12)

- 2026-12-27T15:35:15+05:30: code freeze. Tag `pre-unblind` (annotated) -> commit b7f44a711ccf60bc232eefe0d617dfa6bb38a8ec, pushed to origin.
  Frozen paths checked by unblind.py pre-checks against the tag: scripts/, src/, configs/, manifests/,
  results/audit/h1_comparator.json, results/sealed/merkle.json. Merkle root 70db3381682cf4fa6d554c3f78c19aa7bb42ced5f4eab85874abd82ed03581c2 (390 leaves).
  G1-clean exclusion list SHA-256 a269664dd7009e3e792629fb5b43200336afec9d6908c226e00f51e48aaefe1a (A-005).
- User go-ahead given 2026-12-27 (conditional on A-005, the sensitivity, the dry run and this tag): run
  `python scripts/unblind.py --confirm 2026-12-27` exactly once.
- 2026-12-27 15:36–16:08 IST: `python scripts/unblind.py --confirm 2026-12-27` ran once (pid 77400); pre-checks
  passed (ledger 1413 entries, Merkle root 70db3381…, tag pre-unblind = b7f44a7, G1-clean sha a269664d…).
  Output results/unblinded/confirmatory.json (sha256 ca5a2a65d37c5c2a…); UNBLINDED.lock written; ledger entry
  kind unblind. Everything after this line is post hoc (SAP §12).
