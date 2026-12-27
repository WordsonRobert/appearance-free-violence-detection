# Limitations notes (accumulated before unblinding; for the paper's limitations section)

- Privacy (A-004 Q11): no gender or re-ID leakage was measured (no labels in the four datasets); the only privacy claim is
  that the violence classifier consumes no pixels (Moon et al., AAAI 2023). The scene-ID probe from features is reported.
- Variance decomposition (A-004 Q9/Q10): flagship only (seed, data order, augmentation RNG, split); the VideoMAE-B half,
  extractor stochasticity and a dedicated hardware arm were not run (budget); hardware differences are described only
  from runs that already exist on both GPUs.
- Ladder (A-002 Q1): L6 (GVHMR world-grounded 3D), R-flow and R-app were not run; G2/G3 not evaluable.
- PoseC3D not run (budget, D-033); CTR-GCN dropped (D-033).
- G1 overlap (A-005): the G1 framing gate (SAP §7) used about 15% of three LODO target sets (RLVS 286/1996, Hockey
  143/1000, SCVD 61/404 clips), with labels, scored by models trained on two sources. No training, selection,
  threshold or comparator step used them. The user saw aggregate G1 numbers during the run; no decision used them
  beyond the pre-registered gate. A pre-declared G1-clean sensitivity analysis (these clips removed) is reported next
  to the primary result.
