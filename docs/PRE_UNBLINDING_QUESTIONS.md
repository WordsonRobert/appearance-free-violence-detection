# Pre-unblinding questions (draft 2026-12-24, for the user; nothing here is decided)

The SAP (frozen at SAP-v2.0, amended A-001) leaves the points below open or unexecutable as written. Each needs a
user decision, logged as an amendment, BEFORE `unblind.py` runs. Validation-only facts are cited; no test data used.

## Q1 Family 3 and gates G2/G3 need rungs that were never run
SAP §5 Family 3 = 11 adjacent ladder contrasts over L0-L9 + R-flow + R-app (Moonshot v2 §B2). Run: L0-fixed, L1,
L2, L3, L4, L5, L7, L8, L9 = CIGN-3D (+ CIGN-2D, DeepSets). Not run: L6 (GVHMR world-grounded 3D; deferred D-028),
R-flow, R-app. G2 (reprojection error -> L6 lifter) and G3 (L6 vs L4) cannot be evaluated as written.
Options: (a) run L6 / R-flow / R-app (cost to be measured; GVHMR needs Colab), (b) amend Family 3 to the rungs that
exist (L5->L7 replaces L5->L6->L7; R contrasts dropped) and record G2/G3 as "not evaluable: L6 not run".

## Q2 H1 comparator ("best equal-budget pixel model (VideoMAE-B with DG parity)")
Options: (a) VideoMAE-B fixed, as named; (b) the pixel model with the best mean pooled-source validation AUROC over
the 4 LODO protocols (chosen before unblinding); (c) all three pixel models with Holm inside H1. Recommended: (b),
reported with (c) as sensitivity. Note: (b) is computable now from validation only.

## Q3 Decision statistic for H1 / H2
H1: one-sided alpha 0.025 on the mean over the 4 LODO targets of AUROC(CIGN-3D) - AUROC(comparator), seed-averaged
scores per clip; primary = hierarchical bootstrap (clips by class within dedup groups, then seeds) 10,000 BCa,
pass if the lower 97.5% one-sided bound > 0; DeLong (per target, Stouffer-combined) and 10,000 paired permutations
as checks. H2: CIGN-3D RWF AUROC - best pixel RWF AUROC, pass if the one-sided 97.5% lower bound > -0.05.

## Q4 Seed count for geometric families
SAP §4 gives GNN seeds per model = 2 (pilot), but every geometric tuning pack has seeds 0-2 for the selected
configuration. Options: use seeds 0-2 (all available, no selection involved; recommended) or seeds 0-1 only.

## Q5 Gate G4 timing
G4 ("CIGN-3D RWF AUROC < best pixel - 0.10 -> reframe P1") does not say validation or test. A validation-only preview
(scripts/preview_g4_val.py -> results/audit/g4_val_preview.json) shows the difference is above -0.10 on validation.
Option: evaluate G4 on validation now (pre-registered gate, no test data) - recommended.

## Q6 PoseC3D
Cut per D-033 cut order (budget). Report as "not run".

## Q7 Multiverse (216 specs x 3 seeds) and variance decomposition (SAP §10)
Not run; far beyond budget. Options: report as not run / run a reduced, pre-declared subset (Family 4, exploratory).

## Round 2 (2026-12-27, raised while building scripts/unblind.py; no test labels read)

## Q8 Family 3 estimand and p-value (gap in SAP §5 / A-002 Q1)
A-002 fixes the 8 adjacent contrasts and Holm over 8, but not the estimand or the p-value that Holm uses.
Proposed (implemented in unblind.py, flagged until approved; amendment A-004): each contrast = the P2 statistic
(equal-weighted mean over the 4 LODO targets of AUROC(higher rung) - AUROC(lower rung), seed-averaged scores),
same hierarchical bootstrap for the 95% CI; p-value = two-sided 10,000-draw paired permutation test (same machinery as
the H1 check); Holm over 8 at FWER 0.05. The same contrasts on RWF (P1) are reported in Family 4 (BH).
Alternatives: (b) P1 (RWF) as the Family 3 estimand; (c) both, Holm over 16.

## Q9 Variance decomposition, VideoMAE half (SAP §10)
60 single-seed VideoMAE-B runs ~ 196 laptop GPU-hours or ~80 CU (balance ~15 CU). Options: (a) descope to the
flagship (A-005: init seed, data order, augmentation RNG, split; 10 levels each, RWF, laptop, ~3 h); (b) add budget.

## Q10 Variance decomposition, extractor stochasticity and hardware sources
Flip-TTA re-extraction and an A100/L4-vs-laptop hardware arm are not budgeted. Options: (a) descope (reported as
limitations); (b) hardware arm only from runs that already exist on both (descriptive).

## Q11 Privacy probes: gender proxy and re-ID
None of the four datasets has gender or identity labels. Options: (a) descope, keep the scene-ID probe; (b) use an
external labelled set (needs a source the user approves, licence check).

## Q12 Error taxonomy
Categorising errors needs a human look at the clips. Options: (a) Claude prepares a seeded review sheet (random
sample per cell, clip ids + scores), the user/annotator fills categories; (b) descope to automatic error strata
(person count, detector failure, keypoint confidence) only.
