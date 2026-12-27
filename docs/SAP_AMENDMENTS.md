# SAP_AMENDMENTS.md

SAP frozen at git tag `SAP-v2.0`. Amendments below are dated, approved by the user, and logged in the ledger.

## A-001 (2026-12-24): frozen source-validation partitions (scikit-learn StratifiedGroupKFold change)

Status: approved by the user on 2026-12-24 (conditional approval of "option A", conditions verified by script below).
Made BEFORE unblinding: no test label has been read; `unblind.py` has never run; test predictions in `sealed/preds/`
are label-free. Only validation clips were used in the investigation.

**Finding.** Two partitions were recomputed at run time by `StratifiedGroupKFold(shuffle=True, seed 20261213[+r])`:
the LODO source train/val partition of RLVS/Hockey/SCVD (D-024; also the G1 inner-LODO eval parts, which are the
held-out source's validation part) and the RLVS inner validation split. scikit-learn <= 1.7.2 shuffled the per-group
class counts without remapping the group index (fixed in 1.8.0; `results/audit/sgkf_1.7.2_vs_1.8.0.diff`), so the
Colab environment (1.5.2) and the laptop (1.9.1) produced different partitions. Evidence:
`results/audit/split_diff_skl191_vs_skl152.json` (all 27 protocols): every test set and LODO target set is identical
(15/15: RWF official test, 10 RLVS outer test folds, 4 LODO targets); train/val differ in 26 protocols; G1 eval parts
differ in 9 of 12 cells. pandas/numpy/scipy/OpenCV versions do not affect the split.

**Ledger audit** (`results/audit/ledger_split_audit.json`, all 952 entries, fingerprinted by the stored validation
clip set and cross-checked with n_train): 35 training runs used the 1.5.2 partition (mnv2_bilstm lodo x16 and G1 cells
x12, videomae_b lodo x7); 332 used the laptop partition; 63 RWF runs are identical under both; 7 pilots; none matched
neither.

**Amendment.**
1. The laptop partition (correct implementation, used by every other family) is canonical and frozen as committed
   files `manifests/splits/{lodo_source_partition,rlvs_inner_partition}.csv`, hashes in `manifests/splits/SPLITS.json`,
   combined split hash `1c676e4656038d6fae097fbf1df31c95706ecda51fa6b439034a5843f0643ed5`
   (`vio.data.protocols.FROZEN_SPLIT_SHA256`). `protocol_split` reads these files (no run-time randomisation);
   it reproduces the previous laptop train/val/eval lists exactly, in order, for all 27 protocols.
2. Every training ledger entry from index 952 on records `split_sha256`; CI (`tests/test_frozen_split.py`) checks it
   equals the frozen hash, and that every earlier training run is either on the canonical partition or superseded.
3. The 35 mismatched runs, their Colab job entries' results and the G1 gate entry are marked superseded in the ledger
   (`kind: supersede`, reason "split mismatch"); nothing is deleted. They are retrained on the frozen partition with
   the same configurations, seeds and budgets (equal treatment), together with the pixel RWF finals (seeds 3-4).
4. Gate G1 is recomputed exactly by its pre-registered rule (SAP §7) once the retrained mnv2 G1 cells exist. If the
   decision changes, the pre-registered branch is followed.
5. Validation reproduction at sealed-prediction time (D-040): differences for fp16-stored pixel checkpoints are
   explained by fp16 weight storage under bf16 autocast (emulation reproduces the observed distribution;
   `results/audit/valrepro_*.json`); frame decoding is identical across OpenCV 4.10/4.11; re-scoring is deterministic.

## A-002 (2026-12-26) Pre-unblinding decisions Q1-Q7 (user decisions; decided before unblinding, no test labels read)

Source: docs/PRE_UNBLINDING_QUESTIONS.md, answered by the user on 2026-12-26. No test label, test prediction or OOD
target score has been read; all numbers below are validation-only and produced by the named scripts.

**Q1 Family 3 / G2 / G3.** Family 3 = the 8 adjacent ladder contrasts over the rungs that were run:
L0-fixed→L1, L1→L2, L2→L3, L3→L4, L4→L5, L5→L7, L7→L8, L8→L9 (L9 = CIGN-3D); Holm over 8, FWER 0.05.
G2 and G3 are recorded as "not evaluable: L6 not run (D-028)". GVHMR world-grounded 3D (L6) is deferred (Colab
cost and multi-day setup for one rung). The question G3 was meant to answer ("does 3D help?") is covered by the
L4→L5 contrast (MotionBERT 3D canonical lifts), which is part of Family 3. R-flow and R-app were not run and are
reported as limitations.

**Q2 H1 comparator.** Primary: the pixel model with the best mean pooled-source validation AUROC over the 4 LODO
protocols (selected configuration per protocol, seed-averaged scores, equal-weighted mean over protocols), computed by
`scripts/h1_comparator.py` -> `results/audit/h1_comparator.json`. Status at the time of writing: incomplete
(VideoMAE-B lodo:hockey and lodo:scvd tuning still running); the script refuses to choose until every pixel model is
selected on every LODO protocol. The chosen model and its validation numbers are added to this amendment by a dated
addendum produced from that file, committed before any unblinding.
Sensitivity (pre-declared): intersection-union test, CIGN-3D must beat EACH of MobileNetV2-BiLSTM, X3D-S and
VideoMAE-B, each one-sided at alpha = 0.025 with the same statistic and bootstrap as H1, no multiplicity correction
(Holm is not used: it controls "beats at least one", not "beats all").
DG parity (`scripts/audit_dg_parity.py` -> `results/audit/dg_parity.json`): every pixel model applies MixStyle in its
forward pass and strong train augmentation (random resized crop + flip + colour jitter) unconditionally; every live
pixel run on a LODO protocol has group-DRO on (eta 0.01), none on RWF. Deviation recorded: in the G1 inner-LODO
cells (`ilodo:*`) group-DRO was off for the pixel models (train_pixel enables it only for `lodo:` protocols). It was
also off for the geometric G1 families (pg-L3 and L0 never use group-DRO), so treatment within G1 is equal, but the
pixel models had less DG in G1 than in their LODO runs. The mnv2 G1 re-runs (D-043) keep the same setting for
consistency with the existing X3D-S G1 cells. H1's LODO runs are unaffected (pixel and CIGN-3D both use group-DRO).

**Q3 H1/H2 decision statistic.** H1 statistic = equal-weighted mean over the 4 LODO targets of
AUROC(CIGN-3D) - AUROC(comparator), each on seed-averaged clip scores. The 4 targets are fixed strata: resampling is
within each target (never resample targets, never pool clips across targets). Within a target: dedup groups resampled
with replacement, stratified by class; seeds resampled independently per model (seeds are not paired across models).
10,000 replicates, RNG seed 20261213. Interval: BCa (jackknife over (target, dedup group) units); pre-declared
fallback to the percentile interval if the BCa adjustment degenerates (acceleration or bias non-finite, |a| >= 0.5,
or an adjusted level outside (1/B, 1-1/B)); implemented in `vio.stats.confirmatory.bootstrap` (field `ci_method`).
Decision: H1 passes if the lower bound of the two-sided 95% interval (= one-sided 97.5% bound) > 0. The bootstrap is
the decision rule; DeLong (per target, Stouffer-combined) and the 10,000-draw paired permutation test are reported
checks, and any disagreement is reported, not used to decide.
H2 (tested only if H1 passes): AUROC(CIGN-3D) - AUROC(best pixel on RWF) on the RWF test set, same bootstrap with one
stratum; passes if the one-sided 97.5% lower bound > -0.05. "Best pixel on RWF" is chosen by RWF validation AUROC
(selected configuration, seed-averaged), recorded by `scripts/h1_comparator.py` (field `h2_best_pixel_rwf`).

**Q4 Seeds.** All geometric families use seeds 0-2 of the selected configuration (one more than the pilot-derived
rule of 2; no selection involved). Configurations were selected on validation averaged over these same seeds, so
their validation numbers are mildly optimistic; the test set is independent and unaffected.

**Q5 Gate G4 (evaluated now, on validation).** `scripts/preview_g4_val.py` -> `results/audit/g4_val_preview.json`:
CIGN-3D RWF validation AUROC minus the best pixel model's (VideoMAE-B) = the value in that file (field
`cign3d_minus_best_pixel`), which is above -0.10, so G4 does NOT trigger: P1 is not reframed as a privacy-utility
trade-off. If the test result later shows a gap larger than 0.10 it is reported as such; the framing does not change
after the fact.

**Q6 PoseC3D.** Reported as "not run (budget, D-033)". ST-GCN++ remains the skeleton GCN baseline.

**Q7 Reduced multiverse and partial variance decomposition (exploratory, Family 4, BH q = 0.10).** Fixed now, before
any run. Flagship CIGN-3D only, its selected configuration per protocol, seeds 0-2, protocols RWF + the 4 LODO
targets, laptop GPU. Grid = detector confidence tau in {0.25, 0.40, 0.50} x edge rule in {complete, kNN-3, radius
1.5 x height} = 9 specs (the (0.25, complete) spec is the main run and is reused, so 8 new specs x 5 protocols x
3 seeds). T is dropped: pose and graph caches exist only at T = 32 (pose was extracted on the 32 sampled frames), so
T = 16/64 would need re-extraction. Derivations from existing caches, no re-extraction:
- tau: person-frames whose cached detection confidence (graph node box column `conf`) is below tau are masked out
  at load time (node mask), before the model; tracks, slot assignment and kinematic features are not recomputed.
- edge rule (applied to the per-frame pair mask of the interaction layers): complete = all present pairs (main);
  kNN-3 = each receiver keeps its 3 nearest present senders by centre distance (edge column `dist`); radius = keep
  sender j for receiver i if dist_ij < 1.5 x h_i, with h_i the receiver's box height (both in units of the clip's
  median person height).
Robustness criterion (SAP §10): the H1 contrast is positive in >= 80% of specs and the median spec is significant.
These runs produce sealed test predictions, which are included in the Merkle root before unblinding.
Variance decomposition: reported as partial, from existing data only: seed variance (geometric seeds 0-2, pixel seeds
0-4 on RWF), split variance (RLVS 5x2 outer folds) and hardware variance (G-0a bitwise determinism tests and the
laptop-vs-L4 validation reproduction audit, D-040). The full 6-source decomposition is not run.

A-002 correction (2026-12-26, same day, before any multiverse run; no test data read): the statement "the (0.25,
complete) spec is the main run and is reused" is wrong. The track cache uses ByteTrack with track_low_thresh 0.10
(second association pass), so the main run's graphs contain person-frames with detection confidence in [0.10, 0.25).
Corrected grid: all 9 specs tau {0.25, 0.40, 0.50} x edge {complete, kNN-3, radius} are run (9 x 5 protocols x 3
seeds); the main run (no confidence filter, complete edges) is reported alongside as the reference specification,
outside the 9-spec robustness count.

## A-003 (2026-12-27) Pixel validation-reproduction tolerance: explained exception (decided before unblinding; no test labels read)
Approved by the user on 2026-12-27. Cause: pixel checkpoints are stored in fp16 while training scored validation with the fp32 weights (D-040); bf16 autocast at inference; the MobileNetV2-BiLSTM amplifies the weight rounding on a few clips. Deterministic: re-scoring with batch 8 and batch 16 gave identical diffs (D-047). Change: for pixel models the per-clip limit of the sealed-prediction reproduction check becomes max |diff| <= 0.2; the mean limit stays mean |diff| <= 0.01. GNN/L0 (1e-3) and CPU (1e-6) limits are unchanged. Sealed test predictions are generated from the saved checkpoints (the release artifact), as before.
Evidence (generated by scripts/write_a003.py from runs/colab/gat-l4-n/audit-rescore-mnv2/runs/audit-rescore-a218cd1fefc6/summary.json, sha256 afeba367b5acd454...; checkpoint-rescored vs training-time validation predictions, seeds 0-2):

| run (failed check marked *) | protocol | cfg | val clips with \|diff\|>0.1 | max \|diff\| | mean \|diff\| | AUROC train-time | AUROC rescored | train - rescored |
|---|---|---|---|---|---|---|---|---|
| px-mnv2_bilstm-lodo_hockey-2f084a555550 * | lodo:hockey | c1 | 4 (4/1743 seed-clip pairs) | 0.1783 | 0.0070 | 0.9367 | 0.9367 | +0.00005 |
| px-mnv2_bilstm-lodo_hockey-c2-16322b1cfea6 | lodo:hockey | c2 | 0 (0/1743 seed-clip pairs) | 0.0384 | 0.0048 | 0.9278 | 0.9273 | +0.00049 |
| px-mnv2_bilstm-lodo_hockey-c3-bf7fcc39e95a | lodo:hockey | c3 | 0 (0/1743 seed-clip pairs) | 0.0699 | 0.0036 | 0.9238 | 0.9236 | +0.00017 |
| px-mnv2_bilstm-lodo_hockey-c4-7d3a2609b02f | lodo:hockey | c4 | 0 (0/1743 seed-clip pairs) | 0.0663 | 0.0039 | 0.9352 | 0.9349 | +0.00023 |
| px-mnv2_bilstm-lodo_rwf2000-1c15c7171be0 * | lodo:rwf2000 | c1 | 4 (4/1491 seed-clip pairs) | 0.1742 | 0.0048 | 0.9775 | 0.9772 | +0.00026 |
| px-mnv2_bilstm-lodo_rwf2000-c2-99d6dd3fbfba | lodo:rwf2000 | c2 | 0 (0/1491 seed-clip pairs) | 0.0642 | 0.0044 | 0.9690 | 0.9689 | +0.00013 |
| px-mnv2_bilstm-lodo_rwf2000-c3-3b5b8659b0fc * | lodo:rwf2000 | c3 | 1 (1/1491 seed-clip pairs) | 0.1059 | 0.0033 | 0.9753 | 0.9744 | +0.00084 |
| px-mnv2_bilstm-lodo_rwf2000-c4-0fada0b95230 * | lodo:rwf2000 | c4 | 2 (2/1491 seed-clip pairs) | 0.1172 | 0.0060 | 0.9795 | 0.9794 | +0.00012 |
| px-mnv2_bilstm-lodo_scvd-f52da29dab2c | lodo:scvd | c1 | 0 (0/1968 seed-clip pairs) | 0.0469 | 0.0036 | 0.9608 | 0.9605 | +0.00029 |
| px-mnv2_bilstm-lodo_scvd-c2-fc5204a38b0a | lodo:scvd | c2 | 0 (0/1968 seed-clip pairs) | 0.0370 | 0.0034 | 0.9582 | 0.9582 | +0.00002 |
| px-mnv2_bilstm-lodo_scvd-c3-abd83684def9 * | lodo:scvd | c3 | 1 (1/1968 seed-clip pairs) | 0.1148 | 0.0035 | 0.9523 | 0.9522 | +0.00003 |
| px-mnv2_bilstm-lodo_scvd-c4-9198045d13bb | lodo:scvd | c4 | 0 (0/1968 seed-clip pairs) | 0.0997 | 0.0045 | 0.9610 | 0.9609 | +0.00004 |

Selection robustness (pre-declared: the ORIGINAL selection, from training-time validation predictions as the SAP defines it, stands; a flip under rescored predictions is reported as a sensitivity result):

| protocol | ledger selection | selection from audit train-time preds | selection from rescored preds | mean val AUROC c1/c2/c3/c4 (train-time) | (rescored) | flip |
|---|---|---|---|---|---|---|
| lodo:hockey | c1 | c1 | c1 | 0.9367 / 0.9278 / 0.9238 / 0.9352 | 0.9367 / 0.9273 / 0.9236 / 0.9349 | none |
| lodo:rwf2000 | c4 | c4 | c4 | 0.9775 / 0.9690 / 0.9753 / 0.9795 | 0.9772 / 0.9689 / 0.9744 / 0.9794 | none |
| lodo:scvd | c4 | c4 | c4 | 0.9608 / 0.9582 / 0.9523 / 0.9610 | 0.9605 / 0.9582 / 0.9522 / 0.9609 | none |


### A-002 addendum (2026-12-27): Q2 comparator chosen (before unblinding; validation only)
Generated by scripts/write_a002_addendum.py from results/audit/h1_comparator.json (sha256 a16d0b7eb5f2d446...). Pooled-source validation AUROC of seed-averaged scores, selected configuration per protocol:

| pixel model | rwf | lodo:rwf2000 | lodo:rlvs | lodo:hockey | lodo:scvd | mean over 4 LODO |
|---|---|---|---|---|---|---|
| mnv2_bilstm | c3 0.9270 | c4 0.9855 | c4 0.9401 | c1 0.9462 | c4 0.9679 | 0.9599 |
| x3d_s | c4 0.9696 | c1 0.9970 | c3 0.9807 | c3 0.9846 | c4 0.9873 | 0.9874 |
| videomae_b | c2 0.9873 | c2 0.9994 | c2 0.9867 | c2 0.9866 | c2 0.9883 | 0.9903 |

**H1 comparator = videomae_b** (best mean LODO validation AUROC). **H2 best pixel on RWF = videomae_b** (best RWF validation AUROC). The intersection-union sensitivity (A-002 Q2) uses all three pixel models.


## A-004 (2026-12-27) Round-2 pre-unblinding decisions Q8-Q12 (user decisions; decided before unblinding, no test labels read)
Source: docs/PRE_UNBLINDING_QUESTIONS.md round 2, answered by the user on 2026-12-27.
- **Q8 (a) Family 3 estimand.** Each of the 8 adjacent ladder contrasts (A-002 Q1) = the P2 statistic: equal-weighted
  mean over the 4 LODO targets of AUROC(higher rung) - AUROC(lower rung) on seed-averaged scores; 95% CI from the same
  hierarchical bootstrap as H1; p-value = two-sided 10,000-draw paired permutation test; Holm over the 8 at FWER 0.05.
  The same contrasts on RWF (P1) are reported in Family 4 (BH q = 0.10).
- **Q9 (a) Variance decomposition.** Flagship (CIGN-3D) only: init seed, data order, augmentation RNG and split, 10
  levels each, one source at a time, RWF, laptop. The VideoMAE-B half of SAP §10 is not run (budget: ~196 laptop
  GPU-h or ~80 CU against ~10 CU left) and is reported as a limitation.
- **Q10 (a)+(b).** Extractor stochasticity (flip-TTA re-extraction) and a dedicated hardware arm are not run
  (limitation). (b) A descriptive hardware comparison only from runs that already exist on both kinds of hardware
  (laptop RTX 4050 vs Colab L4), at no new compute; descriptive, no test.
- **Q11 (a) Privacy.** Gender-proxy and re-ID probes are not run (no gender or identity labels in the four datasets);
  the scene-ID probe from features is kept. Limitations note: no gender or re-ID leakage was measured, so no privacy
  claim is made beyond "the violence classifier consumes no pixels" (Moon et al., AAAI 2023).
- **Q12 (a)+(b) Error taxonomy.** (a) For the final model (CIGN-3D, selected configuration), a seeded random sample per
  confusion cell (TP/FP/FN/TN) per protocol; a review sheet designed for two independent raters (same clips, blind to
  each other and to the model score), categories fixed on the sheet beforehand; inter-rater agreement reported as
  Cohen's kappa. (b) Automatic error strata as well: person count, person height, keypoint confidence, detector
  failure (same strata as MASTER_PLAN 5.4).
- **Reporting rule (user instruction):** scripts/unblind.py computes and writes ALL results whether H1 passes or
  fails; gatekeeping (SAP §5) decides only which are labelled confirmatory and which descriptive.

## A-005 (2026-12-27) G1 inner-LODO overlap: disclosure + pre-declared G1-clean sensitivity (user decision; before unblinding, no test labels read)
Finding (user's pre-unblinding check 1): 9 of the 12 G1 inner-LODO cells (SAP §7; `ilodo:<t>:<s>`, s in rlvs/hockey/scvd)
scored AUROC on source s's validation part with s held out of training; those clips belong to the P2 target sets of
`lodo:s`. Only scripts/gate_g1.py used them (G1 framing gate, PASS); no training, selection, threshold, comparator or
calibration step did.
1. The primary H1/P2 analysis stays exactly as frozen.
2. Pre-declared sensitivity: H1, P2 and the Family 3 contrasts are recomputed on "G1-clean" target sets = the LODO
   target sets minus the 490 clips used by gate_g1.py (286 RLVS, 143 Hockey, 61 SCVD; RWF unchanged). Exact list:
   `manifests/g1_clean_exclusions.csv` (columns target, clip_id), SHA-256
   a269664dd7009e3e792629fb5b43200336afec9d6908c226e00f51e48aaefe1a. Both models of every contrast are evaluated on
   identical reduced sets with the same bootstrap (10,000, BCa/percentile fallback, seed 20261213) and permutation
   machinery; implemented in scripts/unblind.py (output key G1_clean_sensitivity), which refuses to run if the file's
   hash differs from the one above.
3. Interpretation rule: the primary analysis decides H1/H2. If the G1-clean result disagrees on pass/fail, both are
   reported and the disagreement is discussed in the paper; no decision is switched.
4. Disclosure: docs/LIMITATIONS.md (G1 overlap note).
5. D-050 approved as described. Two implementation details that SAP §8 does not specify: (i) a second tie-break
   (among equally balanced-accuracy-optimal midpoints equally close to 0.5, the smaller threshold; the pre-D-050 code
   had the same rule), (ii) fewer than two distinct validation scores -> threshold 0.5.

## A-006 (2026-12-27) Erratum D-054 resolution: corrected file is the confirmatory result (user decision, after unblinding)
Approved by the user on 2026-12-27 after three checks: (1) the corrected computation reads only sealed predictions
that are leaves of the committed Merkle root 70db3381...81c2 (189 files, hashes match; no predict_sealed entry after
unblinding; the 54 post-hoc VD/LC runs' test scores are outside the sealed store and not read); (2)
tests/test_selected_config.py proves the selected-configuration path for every family (tuning packs filtered to the
selected tcfg; pixel/skeleton/L0 members' source runs trained with the selected tcfg); (3) audit of unblind.py: no
other averaging/selection bug found (thresholds use tcfg-filtered validation predictions; member selection never
includes the overlapping post-hoc runs or the Phase-3 pilots; no sealed file has duplicate rows).
Decision: results/unblinded/confirmatory_corrected.json (sha256 56a4eac9894033b7...) is the
confirmatory result; results/unblinded/confirmatory.json (sha256 ca5a2a65d37c5c2a...) is kept;
erratum D-054 is disclosed in the paper with both sets of numbers (docs/DESCRIPTIVE_SUMMARY.md).

