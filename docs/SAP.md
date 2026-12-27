# Statistical Analysis Plan — SAP v2.0 (FROZEN 2026-12-15, git tag SAP-v2.0)

Status: FROZEN by git tag `SAP-v2.0` (user approval 2026-12-15), after the Phase 3 validation-only pilots
filled the §4 pilot fields (by scripts/fill_sap_pilot.py) and decisions D-032–D-034 were written in. After freezing, changes only via dated entries in
`docs/SAP_AMENDMENTS.md` (user approval required); affected results are labelled post hoc.
Sources: INTEGRITY_AND_STATS_RULES.md §B (binding), Moonshot v2 report §C (technical detail).

## 1. Question, constraint, estimands

Thesis: violence can be detected from geometry alone (boxes, 2D/3D keypoints, tracks,
kinematics, contact), and this representation transfers across datasets better than pixel models.
Constraint: no module trained on violence labels consumes pixels or image embeddings. Pixels are
consumed only by frozen, publicly pretrained, task-agnostic perception models whose outputs lie in
the declared geometric schema (boxes, class ids, 2D/3D keypoints, SMPL pose (no β), camera
gravity/rotation, scalar metric scale, ROI flow magnitudes).

- **P1 (in-domain):** AUROC on the RWF-2000 official test set (n=400; 200/200), averaged over seeds.
- **P2 (transfer):** mean leave-one-dataset-out AUROC over the 4 core targets (RWF-test, RLVS,
  Hockey, SCVD), each target held out, model trained on the other three. For target RWF the
  evaluation set is the official RWF test; for the other targets, the whole target dataset after
  removing cross-dataset duplicates of any training clip.
- **Secondary:** balanced accuracy, accuracy at the validation-chosen threshold, precision,
  recall, specificity, F1, MCC, AUPRC, recall at ≤1 and ≤5 false alarms per camera-hour (§9),
  ECE (15-bin equal-mass) and Brier, 12-cell pairwise transfer matrix.
- Test-optimal accuracy may be shown only labelled "test-optimal (literature comparability)".

## 2. Data, splits, dedup, sealing

- Manifests: `manifests/<ds>_manifest.csv` (opaque clip ids, SHA-256, metadata). Manifest hash
  stored in every run.
- Dedup: pHash on 8 evenly spaced frames + DINOv2/CLIP clip embeddings, within and across
  datasets; flagged pairs reviewed on contact sheets; verdicts recorded per pair. Groups =
  connected components of {same source video} ∪ {confirmed duplicate}. Cross-dataset duplicates
  are removed from every test/target set. Groups never straddle partitions.
- RWF-2000: official train/test. Validation = group-aware stratified ~15% of official train
  (StratifiedGroupKFold k=7, fold 0, seed 20261213). The official 400-clip test set is kept intact; official-train
  clips whose dedup group contains an official-test clip are excluded from training and validation
  (`excluded_leak`, D-013) for every model and baseline.
- RLVS: repeated StratifiedGroupKFold, 5 folds × 2 repeats minimum (10×5 if cheap), seeds
  20261213+r. Hyper-parameter search on inner folds only.
- Hockey, SCVD: no in-domain claims; transfer targets and LODO sources. SCVD: Violence and
  Weaponized-Violence collapsed to violent (1), Normal = 0.
- Sealing: RWF test labels are encrypted (`sealed/rwf2000_labels.parquet.age`); training code
  cannot load them (enforced by `vio.data.sealing.open_labels` + CI test). Test predictions go
  only to `sealed/preds/`; their SHA-256 Merkle root is committed before unblinding.
  LODO targets: their labels are necessarily used as training labels in other LODO folds, so
  sealing is procedural: OOD-target predictions are written to `sealed/preds/` and no model
  selection, early stopping, threshold or calibration step reads target data.
  RWF labels are public online; the guarantee is procedural and timestamped.

## 3. Models compared

Flagship CIGN-3D; Ladder 2.0 rungs L0–L9 (+ R-flow, R-app references); L0-as-submitted and
L0-fixed reimplementations; CPU baselines (majority, LR, LightGBM on interaction statistics,
node-only DeepSets, scene-only probe on person-masked frames); skeleton baselines (PoseC3D,
ST-GCN++); pixel baselines (MobileNetV2-BiLSTM, X3D-S, VideoMAE-B); one VLM zero-shot
(frozen: Qwen2.5-VL-7B-Instruct, 8 frames sampled uniformly over the clip, system prompt none, user prompt
"These are frames from a surveillance video, in time order. Is anyone in this video being physically violent
toward another person (fighting, hitting, kicking, pushing or wrestling)? Answer with one word: Yes or No.";
score = softmax over the next-token logits of "Yes" and "No", P(Yes); greedy, no sampling; reference only,
it consumes pixels).
Equal treatment: same splits; same tuning budget for every trained family: exactly 4 configurations per family,
listed in `configs/tuning.yaml` before any search: c1 = the family's documented default (GNN/CIGN/DeepSets: D-021/
D-025; CPU baselines: D-022; pixel/skeleton: the original authors' recipe), c2 = learning rate ×1/3, c3 = learning
rate ×3, c4 = default learning rate with weight decay ×10 (for LR: C ×1, ×1/3, ×3, ×1/10; for LightGBM: learning
rate ×1, ×1/3, ×3 and min_child_samples ×4). Selection per protocol by mean validation AUROC over seeds 0–2 on the
protocol's own validation data only (RWF: val; RLVS: inner fold; LODO: pooled source validation, D-024); ties →
c1. The selected configuration is then run with the full seed count; its seeds 0–2 are the tuning runs themselves
(same configuration, same seeds, saved checkpoints), so only seeds ≥ 3 are trained anew (D-033).
Protocol scope (D-033, decided before freezing, from the validation-only scene probe): the geometric models
(ladder, CIGN, L0, DeepSets) and the CPU baselines run on RWF, RLVS 5×2 CV and the 4 LODO targets; the pixel and
skeleton reference baselines run on RWF and the 4 LODO targets only. Reason: the person-masked scene-only probe
reaches validation AUROC 0.96–0.99 on the RLVS folds (0.69 on RWF; results/ledger kind scene_probe), so RLVS CV
measures background recognition for appearance models and adds little. CTR-GCN is not run (budget; ST-GCN++
remains the skeleton GCN baseline). Reference trainers (pixel, skeleton) allow nondeterministic cuDNN
convolutions (D-034; documented per INTEGRITY rule 11); geometric models stay bitwise deterministic. The primary comparison (MobileNetV2-BiLSTM, X3D-S, VideoMAE-B on LODO vs
the flagship) is never cut. Same DG family (noise/strong augmentation,
MixStyle, group-DRO; TTA flagged separately) for pixel and geometric models. CIGN contact threshold: 0.1 ×
body height (D-025).

## 4. Seeds and power

- Pilot: 20 seeds of L2 and an early CIGN-2D on RWF-val and RLVS inner folds → σ_seed, ψ
  (discordant-pair rate), r (score correlation between models).
- GNN seeds per model = ceil((σ_seed / 0.005 AUROC)²), capped at 30. Pixel fine-tunes: 5 seeds
  on RWF, 3 per LODO target.
- MDE on RWF (n=400): paired accuracy δ ≈ 2.80·√(ψ/n); paired AUROC MDE from
  SE_diff = √(2·SE²·(1−r)) with Hanley–McNeil SE at the pilot AUROC. Values (source: results/pilot/pilot_stats.json, sha256 4d5a2dfcda6a749c): σ_seed = 0.0051, ψ = 0.0632, r = 0.9233, pilot AUROC (CIGN-2D) = 0.9632 → GNN seeds per model = 2; paired-accuracy MDE = 0.0352; SE(AUROC) = 0.0097, SE_diff = 0.0038, paired-AUROC MDE = 0.0106.
- Differences smaller than the MDE are reported as "not resolvable on this test set".
- Non-inferiority power for H2 at Δ=0.05 (source: results/pilot/pilot_stats.json, sha256 4d5a2dfcda6a749c): 1.000 (true difference 0) and 1.000 (true difference −0.02).

## 5. Hypotheses and multiplicity (fixed-sequence gatekeeping)

1. **H1** (P2 superiority): CIGN-3D mean LODO AUROC > best equal-budget pixel model
   (VideoMAE-B with DG parity), one-sided α = 0.025.
2. **H2** (P1 non-inferiority), only if H1 passes: CIGN-3D RWF AUROC ≥ best pixel − 0.05,
   one-sided α = 0.025 (TOST lower bound; 90% CI for equivalence statements).
3. **Family 3**, only if H1 or H2 passes: adjacent ladder contrasts (11 tests), Holm, FWER 0.05.
4. **Family 4**: all secondary metrics, subgroups, multiverse, robustness — Benjamini–Hochberg
   q = 0.10, labelled exploratory.
Every p-value is reported raw and adjusted, with its family.

## 6. Inference methods

- Paired clip-level GLMM `correct ~ model + (1|clip) + (1|seed:model)`, binomial-logit; bambi/PyMC
  with Normal(0,1.5) fixed effects and HalfNormal(1) SDs; cross-check statsmodels
  BinomialBayesMixedGLM. Contrasts as odds ratios and back-transformed accuracy points.
- AUROC: DeLong on seed-averaged scores; primary CI = hierarchical bootstrap (clips stratified by
  class and resampled by dedup group, then seeds within model), 10,000 replicates, BCa.
- Assumption-free check: 10,000 paired permutations of model assignment per clip (P1, P2).
- Hard predictions: exact McNemar.
- RLVS CV: 5×2cv paired F-test; Nadeau–Bengio corrected resampled t with factor (1/J + n_te/n_tr).
- Bayesian: baycomp correlated t-test per dataset; hierarchical correlated t-test across datasets;
  report P(A>B), P(ROPE), P(B>A). ROPE = ±0.02 AUROC, ±2 accuracy points.
- Transfer: Bayesian hierarchical model `logit AUROC ~ model + (1|target) + (1|source) + (1|seed)`,
  HalfNormal(0.5) SD priors, prior-sensitivity reported. Friedman + Nemenyi CD diagrams over the 12
  cells, descriptive only.

## 7. Gates (pre-registered; outcome → action is fixed)

- **G-0a:** CI green and smoke run bitwise reproducible on the laptop GPU; else fix before proceeding.
- **G0:** ≥90% of clips per dataset have ≥1 person detected (COCO person, conf ≥ 0.25) in ≥50% of
  sampled frames AND ≥90% of violent RWF clips have ≥2 persons in ≥50% of frames. The violent-clip
  rule is evaluated on RWF clips with open labels (train+val, n=800 violent) because test labels are
  sealed; the per-dataset rule needs no labels and uses all clips. Code: `vio.eval.coverage`. Fail → conf 0.25 / larger detector / upsampling
  (AMBER), re-measure; the change becomes a multiverse spec.
- **G1:** if posterior P(L3 LODO AUROC − pixel LODO AUROC > 0) < 0.6 AND L3 ≤ L0 + 0.03 →
  pivot to "measurement study of shortcuts and transfer" (keep all axes, drop the method claim).
  Evidence (no LODO target data; computed before unblinding): inner-LODO cells. For each LODO target t and each of
  its sources s, train on the other two sources' training parts (D-024 splits; checkpoint selection on their
  validation parts) and evaluate AUROC on s's validation part: 12 cells. "L3 LODO AUROC − pixel LODO AUROC" is the
  mean over cells of the seed-averaged difference L3 − best of (MobileNetV2-BiLSTM, X3D-S); the posterior
  probability is baycomp's hierarchical correlated t-test (cells as datasets, seeds as folds, rope = 0,
  default priors); "L3 ≤ L0 + 0.03" uses the same cells (L0-fixed). Each family runs in every cell with the
  configuration it selected for the protocol lodo:<t> (§3) and seeds 0–2 (paired by seed across families); cells
  are run with `--protocol ilodo:<t>:<s>` and scored by `scripts/gate_g1.py`.
- **G2:** if 3D reprojection error > 15% of bbox height on > 30% of tracks → MotionBERT lifts for L5/L6.
- **G3:** if L6 does not beat L4 on P2 with P(>ROPE) ≥ 0.8 → drop 3D from the flagship; report
  the negative result.
- **G4:** if CIGN-3D RWF AUROC < best pixel − 0.10 → reframe P1 as privacy–utility trade-off.

## 8. Thresholds and calibration

Thresholds chosen on validation only (rule, frozen: on the seed-averaged validation scores of the protocol —
RWF: val; LODO: pooled source validation — choose the threshold that maximises balanced accuracy among the
midpoints of consecutive distinct scores; ties → the threshold closest to 0.5). Temperature scaling fitted on source validation only. Report ECE, Brier and
reliability diagrams per target, and the in-domain → OOD calibration gap.

## 9. Conformal false-alarm control

Conformal risk control with loss 1{alarm on a negative clip} on a pooled negative calibration
bank = every open-label non-violent clip of the LODO target's three source datasets (RWF: train+val only), one
score per clip (the model's clip input = its 5-s window); counts per target are generated by
`scripts/calib_bank_plan.py` (results/calib_bank/plan.json: 1,529–2,318, below the ≥3,000 first planned; D-032).
For each α the marginal CRC threshold needs n ≥ 1/α − 1; the high-probability variant needs a bank large enough
for a zero-exceedance Clopper–Pearson bound at δ = 0.1 (n ≥ ln(δ)/ln(1−α)); an (α, variant, target) cell whose
bank is too small is reported as "not attainable", never relaxed. Targets
α ∈ {0.14%, 0.7%} (≈1 and 5 alarms per camera-hour at 720 clips/h). High-probability variant:
RCPS / Clopper–Pearson. Report realised FPR per held-out target (coverage-break analysis);
weighted CRC with an estimated density ratio, labelled heuristic.

## 10. Variance decomposition, multiverse

- Variance sources (flagship and VideoMAE-B): init seed, data order, augmentation RNG, split,
  extractor stochasticity (flip-TTA), hardware (A100/L4 vs laptop); 10 levels each, one at a time;
  crossed random-effects model.
- Multiverse grid: detector conf {0.25,0.4,0.5} × T {16,32,64} × edge rule {kNN-3, radius
  1.5×height, complete} × pose model {RTMW, ViTPose-H} × normalisation {2D-bbox, 3D-canonical} ×
  tracker {ByteTrack, BoT-SORT} = 216 specs × 3 seeds. Robustness criterion: P2 contrast positive
  in ≥80% of specs and the median spec significant.

## 11. Exclusions (identical for every model)

- Clips: excluded only for decode failure or zero decoded frames.
- Clips with no detected person: kept and scored (appearance-free models output a learned prior
  score); rate reported per dataset.
- Runs: excluded only for NaN loss; one retry with seed+1; both logged.
- No early stopping on any test or OOD target.

## 12. Unblinding

`unblind.py` runs exactly once after the user confirms (RED). It verifies the ledger chain and
the committed Merkle root of sealed predictions, decrypts the labels, computes every
confirmatory analysis above, and writes `UNBLINDED.lock`. Everything after is post hoc.

## 13. Reporting

Every headline number: mean ± SD over seeds and 95% CI, with n (clips) and k (seeds). Main table
has two blocks: "Re-run under our protocol" and "Reported by original authors (†)". All numbers in
LaTeX are generated `\res` macros with source hashes. REFORMS checklist filled as a supplement.
