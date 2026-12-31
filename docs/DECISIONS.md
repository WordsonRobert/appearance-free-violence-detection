# DECISIONS.md — AMBER/RED decision log (append-only)

Format: date · decision · options considered · evidence · why · reversible?

---

## D-001 · 2026-12-13 · RWF-2000 source = Kaggle mirror `vulamnguyen/rwf2000` (user-authorized)
- Class: RED item resolved by the user. CLAUDE.md §2.9 forbids unofficial mirrors without the
  user's explicit OK; on 2026-12-13 the user stated he is downloading RWF-2000 from
  https://www.kaggle.com/datasets/vulamnguyen/rwf2000 and instructed us to use it.
- Options: (a) official agreement route (signed sheet -> authors' link); (b) Kaggle mirror.
- Evidence: user message 2026-12-13.
- Why: user decision; unblocks the critical path.
- Safeguards: (1) verify structure/counts against the official description (2,000 clips;
  train 800 Fight/800 NonFight; val 200/200 = official test); (2) SHA-256 every file into the
  manifest; (3) record the mirror in DATA_PROVENANCE.md; (4) RWF-derived artifacts remain
  private (licence terms unchanged by the mirror); (5) recommend the user still submits the
  official agreement so the licence status is clean for publication (draft in docs/drafts/).
- Reversible: yes (swap in official copy; manifest hashes show whether files are identical).

## D-002 · 2026-12-13 · Colab is driven by `google-colab-cli` (v0.8.0), not an MCP server
- Class: AMBER (tooling for an already-authorized capability).
- Evidence: `claude mcp list` shows no Colab MCP server; `colab` CLI is installed, authenticated
  (`colab sessions` OK) and passed a 1-line CPU smoke test (MEASURED_THROUGHPUT §0.1b).
- Why: it offers exactly the runtime/API mode COMPUTE_AND_PERSISTENCE §5 prefers
  (new / exec / stop / sessions / log), runs unattended.
- Rule kept: we do NOT use `colab ssh` (avoid anything resembling SSH tunnelling, §5 last line);
  shell work goes through `colab exec` with `!`/`%%bash`.
- Reversible: yes.

## D-003 · 2026-12-13 · Compute reserve = 5% (user override of the 15% default)
- Class: user instruction (2026-12-13 message). Budget ~140 CU -> reserve 7 CU, spendable 133 CU.
  Warnings at 50% (70 CU) and 80% (112 CU) of total.

## D-004 · 2026-12-13 · Python env placement
- Class: AMBER. Project drive is exFAT (no symlinks). venv goes on the internal disk
  (`~/venvs/gatv`), uv package cache goes on the external drive -- REVISED: uv cache on the internal disk (same ext4 as the venv -> hardlinks, no duplication; restarts resume)
  so the internal disk (only ~19 GB free) is not doubled up.
- Reversible: yes.

## D-005 · 2026-12-14 · Colab -> Drive transfer: laptop poller (no Drive credentials on VMs)
- Class: AMBER (user delegated the choice, 2026-12-14).
- Method: the VM worker writes each finished job to /content/out/<job>/ with a DONE marker and
  SHA-256 list; the laptop poller `colab download`s it within minutes, verifies hashes, then
  rclone-syncs to gdrive:GAT_violence1/. Max exposure: outputs of jobs finished since the last poll.
- Why: keeps OAuth tokens off rented VMs; laptop already holds the only Drive credential.
- Repo on VM: `git bundle` of a pinned commit uploaded with `colab upload` (no GitHub token on VM).
- Reversible: yes.

## D-006 · 2026-12-14 · RWF-2000 licence status: no signed agreement (risk logged, work continues)
- Fact: user downloaded the Kaggle mirror without signing the official agreement (user, 2026-12-14),
  and instructed that this must not stop the work.
- Consequence: treat RWF videos and every RWF-derived artifact as strictly private (never on any
  public place; Drive + private GitHub only, and never videos/caches in git). The licence question
  must be settled by the user before publication or any release; tracked as a non-blocking item.
- Reversible: n/a (provenance fact).

## D-007 · 2026-12-14 · Colab GPU rates and GPU choice policy
- Rates in use (until measured from the account's usage view):
  A100 high-RAM ≈ 12 CU/h (user-reported 2026-12-14, used as the binding conservative figure);
  L4 ≈ 1.7–1.9 CU/h and T4 ≈ 1.15–1.2 CU/h (third-party blogs, unverified; flaviocopes.com/google-colab,
  mccormickml.com 2024-04-23 updated 2026-03-10). All marked ESTIMATE in BUDGET.md.
- Policy: per job class, run a short timed pilot on L4 and (if available) A100 and pick the lower
  CU per completed job. Default to L4 for GNN packs, skeleton baselines, MotionBERT; A100 only where
  memory or measured throughput makes it cheaper per job (VideoMAE-B / VLM / GVHMR likely).
- A100 waiting list: retry allocation for up to 2–3 h (user permission) before falling back.
- Spendable 133 CU (5% reserve) ≈ 11 A100-h, or ≈ 70 L4-h at the estimated rate.

## D-008 · 2026-12-14 · Drive backup remote: `gdrive_gat:` (drive.file scope) — pending user sign-in
- Evidence: `rclone config show gdrive` -> scope = drive.readonly; uploads fail with insufficientPermissions.
- Decision: do not touch the user's existing remote. Use a new remote `gdrive_gat:` with scope `drive.file`
  (least privilege: rclone only sees files it created). Creation needs the user's browser sign-in (RED, queued).
- Meanwhile: sync failures are logged (scratch/drive_sync_failures.log) and replayed once the remote exists.
- Reversible: yes.

## D-009 · 2026-12-14 · SCVD version = `SCVD_converted` (481 original videos)
- Source: Kaggle toluwaniaremu/smartcity-cctv-violence-detection-dataset-scvd (dataset author's upload).
- The archive holds two versions: `SCVD_converted` (Train 399 / Test 82 videos; Normal/Violence/Weaponized)
  and `SCVD_converted_sec_split` (3,151 segments cut from the same videos). Using both double-counts footage.
- Decision: primary = `SCVD_converted` (closest to the paper's ~500-video table). Labels: Violence and
  Weaponized -> 1, Normal -> 0 (plan). The author's Train/Test folders are recorded as `official_split`
  but SCVD is used only as a transfer target / LODO source, so the whole dataset is used.
  Source groups: one group per video (no shared-source naming observed); pHash/embedding dedup still applies.
- Alternative kept for the multiverse/robustness: the sec_split version (labelled exploratory).
- Reversible: yes.

## D-010 · 2026-12-14 · L0 reimplementation details (both variants)
- Detector modernised for BOTH L0 variants (YOLO11, size from the pilot) instead of YOLOv8n, so the
  as-submitted vs fixed contrast isolates the code defects B1-B6 (docs/OLD_REPO_AUDIT.md), not detector age.
- as-submitted: conf >= 0.25 (old ultralytics default), 5 frames at int(i*n/5) mapped to the nearest cached
  sampled frame (cache holds <= 64 uniformly sampled frames), all classes kept (unknown -> person), raw pixels,
  100-px edges, original GAT-LSTM, batch 1, Adam 1e-4, warm-up 5 epochs from 2e-5, wd 1e-4, clip 1.0, 30 epochs.
- fixed: same model; T = 32 uniform frames, explicit COCO mapping, coords / (W,H), edges at 1.5 median person
  heights, batched training (batch 32), same optimiser.
- Both: node cap N_MAX = 32 per frame (top-confidence; truncations counted and reported); checkpoint selection on
  validation AUROC only (the original selected on its reported split, B7, which is not reproduced).
- Class: AMBER (implementation choices inside the plan). Reversible: yes.

## D-011 · 2026-12-14 · Detector = YOLO11x @ imgsz 640 (conf floor 0.10 cached; analyses at >= 0.25)
- Evidence (50-clip RWF pilot, label-free; docs/MEASURED_THROUGHPUT.md + ledger): clips with >=1 person in >=50%
  of frames at conf 0.25: s@640 0.82, m@640 0.84, x@640 0.84, m@1280 0.76, x@1280 0.80. Throughput (laptop):
  s 134, m 93, x@640 48, m@1280 26, x@1280 12.7 frames/s. x@1280 OOMs at batch 32 (ledgered failure), ok at batch 8.
- Why: plan says "x if affordable" (≈2 h for all core datasets on the laptop, free); upsampling, a pre-registered
  G0 fallback, lowers coverage on this data, so it is not used. G0 is decided on full data (SAP §7).
- Class: AMBER. Reversible: yes (det cache is content-addressed; other sizes stay as multiverse options).

## D-012 · 2026-12-14 · onnxruntime-gpu pinned to 1.22.0 (CUDA 12 / cuDNN 9)
- onnxruntime-gpu 1.32.0 is built for CUDA 13 and silently fell back to CPU (missing libcublasLt.so.13); the env is
  CUDA 12.4 (torch cu124). 1.22.0 loads the CUDA EP with `ort.preload_dlls()`. Pose numerics are checked by
  tests/test_pose.py against rtmlib's reference. Class: GREEN (tooling). Reversible: yes.

## D-013 · 2026-12-14 · Dedup stage 1 (pHash) verdicts; RWF train-side leak exclusion
- pHash (8 frames, Hamming median-of-min <= 10) over RWF (2000) + SCVD (481): 1669 candidate pairs.
- Reviewed on contact sheets (4 frames per clip) by Claude Code: ALL 84 partition-straddling pairs, ALL 52 within-RWF
  pairs not already sharing a source group, and a seeded random 24 of 420 new within-SCVD pairs. 160/160 matches
  (Wilson 95% precision [0.977, 1.0]); subtypes: same footage / same incident, or same fixed camera at another time.
  Remaining 1509 pairs (1113 already same source group; 396 SCVD) auto-accepted at d <= 10 on that evidence.
  Records: manifests/dedup/{verdicts,links,cross_dataset_links}.csv (ledgered).
- Finding: 10 official RWF-2000 test clips share source footage with official train clips (11 pairs), and RWF and SCVD
  share 70 same-source pairs (3 involve RWF test clips).
- Options for the official-split leak: (a) drop the leaking test clips (breaks comparability with the literature's
  400-clip test); (b) keep the official 400-clip test intact and exclude the train-side members of every group that
  contains a test clip (`excluded_leak`; never trained or validated on); (c) ignore. Chosen: (b), since it keeps P1
  defined on the official test set while satisfying "groups never straddle partitions". Applied equally to every model
  and baseline. Cross-dataset links: target clips linked to any training-source clip are removed from that target set
  (SAP §2 rule). DINOv2 stage 2 may add links; splits are rebuilt once after it, before any training.
- Class: AMBER (data-hygiene rule application before SAP freeze); flagged for user confirmation at SAP review.
  Reversible: yes (manifests are rebuilt by code from links).

## D-014 · 2026-12-14 · Dedup stage 2 (DINOv2-S, cos >= 0.90): review result
- RWF+SCVD: 3008 pairs >= 0.90, 555 not already linked. Reviewed (compact sheets, 2 frames/clip): all 158 new pairs
  involving RWF (partition-straddling, cross-dataset and within-RWF) and a seeded 24 of 397 new SCVD pairs:
  182/182 matches (mostly the same fixed camera at another moment, or re-encoded/watermarked copies of the same
  footage). Remaining unreviewed pairs >= 0.90 auto-accepted on that evidence. Over-linking is conservative here
  (it can only move clips out of train/val or merge bootstrap clusters; it cannot create leakage).
- Class: AMBER (data hygiene). Reversible: yes.

## D-015 · 2026-12-14 · G0 preview on full RWF fails; re-measurement design fixed BEFORE seeing its result
- Full RWF det cache (YOLO11x@640, conf 0.25): clips with >=1 person in >=50% of frames = 0.866 (< 0.90);
  open-label violent clips with >=2 persons in >=50% of frames = 0.6975 (< 0.90). (Exploratory until all datasets
  are in; the formal G0 entry is written by scripts/gate_g0.py.)
- Pre-registered fallbacks (SAP §7): conf 0.25 (already used), larger detector (x is already the largest YOLO11),
  upsampling. Re-measurement of upsampling: YOLO11x @1280 (batch 8) on all 443 RWF clips failing either rule at 640
  plus a seeded random 100 passing clips (to estimate losses). Upsampling is adopted only if it raises BOTH rates
  on the full set (estimated as: 640 result with the 543 re-measured clips replaced by their 1280 result) to >= 0.90.
  Otherwise G0 is recorded as FAILED after all fallbacks; the decision on how to proceed is RED (needs the user),
  while extraction work that is needed in every branch continues.

## D-016 · 2026-12-14 · Uniform link rule incl. RLVS; RLVS folds
- RLVS added to both stages. Reviewed: all 14 RLVS<->RWF pairs (matches: two incidents), seeded 24 of the new
  within-RLVS pHash pairs (24/24 matches) and 24 of the within-RLVS DINOv2 pairs (19/24; the 5 non-matches are
  different hockey/AFL broadcasts that look alike). Overall reviewed: 399/404 matches.
- Rule (uniform for all datasets): link = reviewed match, or unreviewed with pHash <= 10 or DINOv2 cos >= 0.90;
  reviewed non-matches are never linked. Under this rule the largest RLVS group has 67 clips (1258 groups); false
  links only coarsen CV groups / bootstrap clusters (conservative; no leakage). Precision per stage and dataset
  is reported as a finding.
- RLVS folds: repeated StratifiedGroupKFold 5 folds x 10 repeats (seeds 20261213+r) in manifests/rlvs_folds.csv;
  repeats 0-1 are the pre-registered minimum; whether 10x5 is used is a budget decision before SAP freeze.
- Class: AMBER. Reversible: yes.

## D-017 · 2026-12-14 · G0 FAILED after all pre-registered fallbacks -> RED (user decision pending)
- Formal gate (scripts/gate_g0.py, results/gates/g0.json, ledgered): >=1 person in >=50% of frames: RLVS 0.962
  (pass), RWF 0.866 [0.850, 0.880] (fail), SCVD 0.636 [0.592, 0.678] (fail); RWF open violent >=2 persons 0.698
  [0.665, 0.728] (fail). Fallbacks: conf 0.25 (used), largest detector (x, used), upsampling re-measured per D-015:
  RWF >=1 0.866 -> 0.846, >=2 0.698 -> 0.703 -> not adopted.
- The SAP defines no pivot beyond the fallbacks, so continuing is outside the decision window (tie-break 4 -> RED).
  Recommended to the user: proceed, report G0 failure as a pre-registered finding about coverage limits of
  appearance-free detection, keep all clips scored (empty graphs included, SAP §11), and add person-coverage
  subgroup analyses. Not recommended: changing the gate definition after seeing the result.
- Meanwhile only branch-independent work continues (tracking, pose, L0 reimplementation on validation).

## D-018 · 2026-12-14 · USER DECISION on G0 (resolves D-017)
- User (Wordson), 2026-12-14: "yes proceed past G0 and report it as a finding".
- Consequence: G0 failure is reported as a pre-registered finding; all clips kept and scored (incl. empty graphs);
  person-coverage subgroup analyses added (Phase 5.4). Gate definition unchanged.

## D-019 · 2026-12-14 · Drive backup remote `gdrive_gat:` (resolves BLOCKED item 0)
- rclone's shared OAuth client hit Google's rate limit (403 rate_limit_exceeded). The user created their own Google
  Cloud OAuth client (Desktop app, Drive API, scope drive.file) and authorized it; credentials are in a git-ignored
  local file. The app is in "Testing" mode (publishing failed), so the refresh token expires after ~7 days:
  re-authorize with `rclone config reconnect gdrive_gat:` (a browser sign-in by the user).
- Sync: scripts/drive_sync.sh, `rclone copy` (never deletes on Drive) of ledger/ manifests/ sealed/ runs/ caches/,
  then a one-way size check. The age key is never uploaded. RWF-derived caches go only to the user's private Drive
  (no redistribution). Class: RED resolved by user. Reversible: yes.

## D-020 · 2026-12-14 · USER DECISIONS: Hockey source; RWF leak exclusion
- User: "ok hockey" -> Hockey Fight from the third-party Kaggle re-upload yassershrief/hockey-fight-vidoes
  (original: Bermejo Nievas et al. 2011). Verified by file counts/hashes on arrival; dedup audit applies.
- User confirmed the RWF train-side leak exclusion policy (D-013) for the SAP ("the sap freeze thingy is fine").
  The SAP itself is still frozen only after the Phase 3 pilots; tag SAP-v2.0 then.

## D-021 · 2026-12-14 · Ladder L1-L4 implementation (AMBER, logged)
- One cache (caches/graph_pg, pg-v1) holds all feature blocks; rungs are cumulative column selections
  (vio.graphs.person_graph.RUNG_BLOCKS): L1 box+geo edges; L2 +17 body kpts; L3 +kinematics (vel/acc/jerk,
  closing speed, relative velocity); L4 +116 whole-body kpts and their velocities. T=32 uniform frames, K=6 track
  slots (top summed confidence), clip-level scale = median person height, origin = median person centre.
- One architecture for all rungs (PersonGraphNet: temporal identity blocks + 2 edge-aware GATv2 layers + attention
  pooling; 134k params at L4) so that a rung changes inputs only. Fixed hyper-parameters, chosen before any result
  and not tuned (lr 1e-3, warm-up 3 epochs from 1e-4, 40 epochs, batch 32, L2 1e-4, clip 1.0, dropout 0.2);
  standardisation statistics from training clips only. The ladder is implemented as cumulative feature
  blocks under a fixed architecture; "per-person ST encoder" (v2 B2, L2) is the shared temporal block.
- Validation-time eval chunking added to the vmap trainer (OOM fix; numerics unchanged).

## D-022 · 2026-12-14 · CPU baselines (MASTER_PLAN 2.4), fixed before results (AMBER)
- scripts/train_cpu_baselines.py: majority (train prevalence), logistic regression (C=1, standardised) and LightGBM
  (300 trees, lr 0.05, 15 leaves, bagging/feature fraction 0.8; 20 seeds) on 42 handcrafted clip-level interaction
  statistics (vio.baselines.interaction_stats) from the same person-graph cache; same protocols as the GNNs
  (vio.data.protocols). No tuning. First result (RWF val): LR 0.885, LightGBM mean 0.892 AUROC -> a strong
  appearance-free baseline that every GNN rung must be compared against.

## D-023 · 2026-12-14 · Hockey dedup: review-only linking (AMBER; before any Hockey result)
- Hockey (1000 clips, NHL broadcasts) added to both dedup stages. Reviewed: the best-scoring Hockey match of each of
  the 28 RLVS clips with any RLVS x Hockey pair (cos 0.90-0.94): 0/28 matches (different games/arenas);
  a seeded 24 within-Hockey DINOv2 pairs: 5/24 matches (same game); a seeded 12 within-Hockey pHash pairs: 5/12.
- Both thresholds are unspecific on single-sport broadcast footage (wide rink views), so the D-016 auto-link rule is
  NOT applied to pairs involving Hockey: they link only if reviewed as a match (dedup_verdicts
  --review-only-datasets hockey). Result: +10 within-Hockey links; no RLVS x Hockey links; RWF/SCVD/RLVS manifests and
  RLVS folds verified byte-identical after the rebuild. Hockey: 1000 clips, 990 groups.
- Limitation (to report): unreviewed same-game Hockey clips are not grouped, so Hockey-target cluster-bootstrap CIs
  may be somewhat narrow. Hockey makes no in-domain claim (whole dataset = one LODO unit).
- Note: two manifest rebuilds without --links were run by mistake and are in the ledger; superseded by the
  following rebuild with links (identical to the committed manifests for RWF/SCVD/RLVS).

## D-024 · 2026-12-14 · LODO source split (pre-declared before any LODO result; AMBER)
- Sources = the 3 other core datasets. RWF as a source: manifest train/val only (official test and excluded_leak
  never used as training data). Other sources: StratifiedGroupKFold(7, shuffle, seed 20261213) fold 0 over group_id
  -> ~15% source validation. Checkpoint selection, thresholds and temperature use the pooled source validation only.
- Target set (SAP §1): RWF -> official test minus clips linked to a source clip (392); RLVS 1996; Hockey 1000;
  SCVD 404 (cross-dataset duplicates of source clips removed). Implemented in vio.data.protocols (+tests).

## D-025 · 2026-12-14 · CIGN-2D early flagship for the Phase 3 pilot (AMBER)
- vio.models.cign2d.CIGN2D = PersonGraphNet blocks on all L4 node features + L3 edges, plus 2D contact/physics
  edges (min extremity-to-body distance / height, contact flag < 0.1 height [value to be frozen in SAP], limb closing,
  relative extremity speed), pair-attention readout, pose-noise jitter (2-10% box height) + keypoint dropout
  (10-40%), MixStyle (p 0.5, Beta(0.1,0.1)); online group-DRO over source datasets (eta 0.01) in LODO runs.
  Same fixed optimiser settings as the ladder (D-021). 151k parameters.
- Deferred to the 3D flagship: MotionBERT features, 3D canonical joints, person-object edges, track-swap
  augmentation, Mamba/Transformer temporal stage. Equal-treatment note: the DG tools used here (noise aug,
  MixStyle, group-DRO) are also given to the pixel baselines when they are trained (SAP §6).

## D-026 · 2026-12-14 · SAP [TO FREEZE] items drafted (AMBER; pre-freeze, before any test inference)
- Equal tuning budget: 4 configurations per trained family (configs/tuning.yaml: default, lr x1/3, lr x3,
  weight decay x10; analogues for LR/LightGBM), selection per protocol by mean val AUROC over seeds 0-2 on that
  protocol's validation data only, ties -> default. Implemented as one vmap pack of 12 models (4 configs x 3 seeds,
  same initialisation per seed) via per-model lr/wd multipliers (tested equal to separate runs).
- G1 evidence: inner-LODO cells (train on 2 sources, evaluate on the 3rd source's validation part; 12 cells) -> no
  LODO target data before unblinding; posterior = baycomp hierarchical correlated t-test.
- Threshold rule: maximise balanced accuracy on seed-averaged validation scores; ties -> closest to 0.5.
- VLM prompt frozen (Qwen2.5-VL-7B-Instruct, 8 frames, P(Yes) from Yes/No logits).

## D-027 · 2026-12-14 · Pixel baselines (AMBER; before any pixel result)
- MobileNetV2-BiLSTM (torchvision IMAGENET1K_V1 weights), X3D-S (pytorchvideo hub at commit 2ac6ed3; tag 0.1.5
  does not exist upstream), VideoMAE-B Kinetics-400 fine-tuned (HF MCG-NJU/videomae-base-finetuned-kinetics at
  revision 488eb9a). Family defaults and DG parity as documented in scripts/train_pixel.py. Frames cache: 32 frames,
  short side 256, JPEG q90 (scripts/extract_frames.py).

## D-028 · 2026-12-14 · 3D lifting for L5/L7/L8 = MotionBERT-lite (AMBER)
- MotionBERT DSTformer MB_ft_h36m_global_lite (repo 705d3a9, HF weights revision 370a919, sha256 9811155...),
  flip-TTA as in the authors' infer_wild.py, per person-graph slot over the same T=32 frames. Canonical joints =
  root-relative / lifted head-to-ankle height; root trajectory; kinematics per second; L8 adds the frozen 512-d
  representation (mean over joints). Contact edges (L7) reuse the CIGN-2D contact definition (D-025).
- GVHMR world-grounded L6 is deferred: it needs camera intrinsics and full-frame inference (Colab), and gate G2
  can route L6 to MotionBERT anyway. Decision on L6 follows the G2 measurement, not this entry.
- lift-v1 (no sampled-frame times) for RWF was superseded by lift-v2 before any use; the loader only accepts v2.

## D-029 · 2026-12-14 · Skeleton baselines ST-GCN++ and CTR-GCN (AMBER; before any skeleton result)
- Backbones vendored from pyskl f2bf3a6 (Apache-2.0) with a 3-function mmcv shim, instead of installing
  mmcv-full 1.x against torch 2.x (MASTER_PLAN fallback spirit: avoid a dependency fight). Defaults = pyskl NTU-120
  2D 'j' configs (SGD 0.1 Nesterov, wd 5e-4, cosine, 80 epochs, batch 128, GCNHead). Inputs: top-2 person-graph
  slots, the same T=32 frames as every graph model (pyskl samples 100 from longer sequences; our pose exists only
  on the sampled frames), pyskl PreNormalize2D 'fix' with each clip's own image size. DG parity: MixStyle always,
  group-DRO in LODO (as pixel baselines). Tuning: 'pixel' block of configs/tuning.yaml.
- PoseC3D (heatmap volumes, SlowOnly) needs mmcv ops and is the heaviest skeleton model; it is attempted on
  Colab later, with the same inputs; if it cannot be installed within ~45 min it is reported as not run.

## D-030 · 2026-12-14 · CIGN-3D flagship implementation (AMBER; before any CIGN-3D result)
- src/vio/models/cign3d.py, input = rung L8 (2D 746 + j3d/traj3d/kin3d 108 + frozen MotionBERT 512), L3 edges +
  contact (D-025) + facing edges (3D shoulder/hip frame vs horizontal direction to the other person). 3 EdgeGATv2
  layers (v2 §B1); pair temporal stage = top-3 ordered pairs by mean contact closeness -> 2-layer pre-LN
  Transformer over time (the Transformer branch of the §B1 "Mamba or Transformer" ablation; Mamba is not run);
  pair-attention + node-attention + mean readout. DG suite: 2D noise/keypoint dropout, 3D jitter/joint dropout,
  random yaw, track swaps (p 0.5), MixStyle, group-DRO (eta 0.01) in LODO. Same optimiser/epochs/tuning grid as
  every GNN (D-021, D-026). Person-object edges are not included: the detector cache keeps persons only (Phase 1);
  this is reported as a deviation from §B1.
- Temperature calibration is fitted on validation predictions by the evaluation code (SAP), not in the model.
- Correction (same day, before any result): the detector cache stores all 80 COCO classes at conf >= 0.10
  (src/vio/extract/detect.py), so person-object edges ARE feasible. They are to be added to CIGN-3D before its
  first run (objects bat/knife/bottle/chair as in §B1); until then the statement above about persons-only is void.

## D-031 · 2026-12-14 · Person-object features (AMBER; before any result that uses them)
- src/vio/graphs/object_feats.py: per person slot and frame, the nearest wrist-to-box distance (/ person box
  height, clamped 3) for bat/knife/bottle/chair at detector conf >= 0.3, plus its per-second change; enters ladder
  rung L7 (and L8, CIGN-3D) as 8 node columns (person-object edges aggregated per person).
- obj-v1 cache for RWF was superseded before use: its ledgered summary statistic counted absent (zero-filled)
  slots as distance 0 and is therefore wrong (the features themselves were masked). obj-v2 stores the slot mask and
  computes the summary over present slots; the loader only accepts obj-v2.

## D-032 · 2026-12-14 · Calibration bank = all open source negatives (AMBER; pre-freeze SAP §9 edit)
- scripts/calib_bank_plan.py counts open non-violent clips per source (results/calib_bank/plan.json): banks per
  LODO target 1,781 (RWF), 1,529 (RLVS), 2,064 (Hockey), 2,318 (SCVD), all below the ≥3,000 first written.
  Overlapping windows would add correlated copies, not information. SAP §9 now uses every open source negative and
  reports attainability per (alpha, variant, target) instead of a fixed minimum. Option for the user (not taken):
  add official UCF-Crime / UBI-Fights normal segments (large downloads; needs his OK for scope and bandwidth).

## D-033 · 2026-12-15 · Baseline scope, placement, tuning-run reuse (user decision, pre-freeze)
- User chose option A with modifications (results/budget/options.json was the basis): pixel and skeleton baselines
  on RWF + 4 LODO only (RLVS CV only for geometric and CPU models; reason: scene-only probe 0.96–0.99 on RLVS);
  CTR-GCN dropped; ST-GCN++ kept. Never cut: MobileNetV2-BiLSTM / X3D-S / VideoMAE-B on LODO vs the flagship.
- Placement: VideoMAE-B and MobileNetV2-BiLSTM on Colab L4; X3D-S, ST-GCN++, all geometric models (incl. CIGN-3D,
  whose smoke now runs on the laptop) on the laptop.
- Final runs reuse seeds 0–2 of the selected tuning configuration (approved); plan_runs.py final stage implements it.
- Caps: 130 CU total on Colab incl. spent; 120 laptop GPU-hours from 2026-12-15 01:30 incl. GNN tuning and finals.
  Cut order if over: PoseC3D, then a smaller VLM run, then stretch items; never seeds below the SAP rule.
- Efficiency work before re-budgeting: decoded-frame cache (form decided by profiling), ST-GCN++ concurrency,
  ~1 CU skeleton timing session on L4/T4.
- Correction (measurement hygiene): the laptop rates logged 2026-12-14 23:08–23:15 (queueB) were taken while the
  hockey scene embedding shared the GPU; they are superseded by clean re-runs with the same tags (same ledger, later
  entries); colab_budget.py uses the latest entry.

## D-034 · 2026-12-15 · Efficiency fixes measured (D-033 item 3)
- 3a decoded-frame cache: NOT built. Profiling (cProfile, 40 RWF clips) puts JPEG decode at ~5 of 65 ms/clip
  (MobileNetV2 input; the rest is numpy photometric augmentation, resize, file read), and the loader is not the
  bottleneck: X3D-S model-only train step 43.7 clips/s vs measured training 44 clips/s (laptop, clean GPU);
  MobileNetV2-BiLSTM model-only 23 clips/s. Kept: decode only the sampled frames (identical inputs, tested).
- 3b ST-GCN++ concurrency on the laptop: infeasible at fp32 (peak 4.7 GB of 6 GB per process). Root cause of the
  slowness found instead: cudnn.deterministic=True (left on by set_determinism) costs 4.5x (2241 vs 502 ms/step).
  Reference trainers (train_skel, train_pixel) now allow nondeterministic cuDNN convolutions, documented per
  INTEGRITY rule 11 (same-GPU repeats report max |delta| instead of bitwise equality); recorded as
  cudnn_deterministic=false in each run config. GNN/CIGN trainers stay fully deterministic. ST-GCN++ rate
  0.0157 -> 0.0039 s/clip-epoch.
- 3c Colab skeleton timing session: not needed (ST-GCN++ fits the laptop cap; CTR-GCN dropped).
- Budget after re-measurement: results/budget/d033.json (scripts/budget_d033.py).

## D-035 (2026-12-15) Colab CU cap raised to 160 — RED, user decision
- Trigger: measured L4 rate 2.73 CU/h (colab usage, live assignment) vs the 1.94 blog estimate; the D-033 plan
  regenerated to 155.4 CU incl. spent, over the 130 cap, with the over-run inside the never-cut primary comparison.
- User decision (verbatim): "raise the cap to 160, ill buy credits".
- Laptop cap (120 GPU-h) and all other D-033 terms unchanged. Colab work resumes once credits are bought
  (balance at decision time: 6.21 CU).

## D-036 (2026-12-15) Colab account: WordsonRobert only — user decision
- The Colab CLI had been logged into a second account (neurohtz); Drive mount there cannot read the backup on the
  WordsonRobert Drive (error 400). User: "i want only wordsonrobert acount to do this". User removed the CLI login and
  re-authorized as WordsonRobert (balance 144.28 CU at switch). CU already spent on the old account stays counted
  in docs/BUDGET.md against the D-035 160 CU cap.

## D-037 (2026-12-15) Laptop runs two GPU lanes concurrently — GREEN
- Lane A (heavy): X3D-S G1 cells, then X3D-S / ST-GCN++ tuning. Lane B (light): GNN (train_pg) and L0 tuning packs.
  Measured headroom: X3D-S lane 3.8 GB + a GNN pack ~1.9 GB = 5.76 / 6.1 GB, stable; RAM ~5 GB free.
- Results are unaffected (GNN/L0 trainers are deterministic; pixel/skeleton runs already allow nondeterministic
  cuDNN, D-034). Wall-clock `seconds` of runs made while both lanes ran are NOT throughput measurements; budget
  rates stay from the clean pilots.
- Both lanes run setsid + systemd-inhibit (sleep/lid), logs scratch/logs/lane{A,B}.log.
- 2026-12-15 18:40 REVERSED (same day): GNN tuning packs need more VRAM than single runs (L3/L4 packs up to
  ~4.8 GB peak); two lane-B packs OOMed next to X3D-S (ledgered failed, infrastructure; rerun in sequence) and a
  third was stopped before start. The laptop is back to ONE sequential queue (scratch/seq2.sh): remaining X3D-S G1
  cells -> GNN/L0 tuning -> X3D-S/ST-GCN++ tuning. The GPU is saturated by any single job here, so no laptop
  concurrency; the parallel resource is Colab.

## D-038 (2026-12-17) Pack size 2 for L8 / CIGN-3D tuning packs — GREEN
- CIGN-3D lodo tuning packs with the default --pack-size 4 OOM on the 6 GB laptop GPU even alone (3 ledgered
  failed, infrastructure). Measured: --pack-size 2 peaks at 3.78 GB (memtest run tagged -memtest, 1 epoch).
- plan_runs.py now passes --pack-size 2 for cign3d and pg-L8. Same grid, epochs, seeds and selection rule (SAP §3);
  pack size only changes how members are batched and the per-pack RNG seed (recorded in each run config).
- Measurement runs tagged -memtest are excluded from tuning selection (plan_runs._match), like -smoke/-pilot.
- Laptop restarts are now scripted: scripts/laptop_resume.sh regenerates the outstanding queue from the ledger.

## D-039 (2026-12-22) Chunked 3D input build (host-RAM OOM) — GREEN
- CIGN-3D L8 tuning for lodo:hockey / lodo:scvd was OOM-killed by the kernel (14 GB RAM; ~11 GB anon RSS) while
  assembling inputs; 4 attempts ledgered failed (infrastructure). lodo:rwf2000 (smaller train set) completed.
- train_pg now builds the 3D node/edge arrays per chunk of clips (lift_blocks.build_3d_inputs). Every step is per
  clip, so values are bit-identical: verified on 200 real lodo:hockey clips (np.array_equal node and edge) and by
  tests/test_build3d.py. No change to features, model, grid, seeds or selection.
- Laptop queue run() now reports a non-zero exit (FAILED rc=...), so silent kills are visible in the log.

## D-040 (2026-12-24, GREEN) Sealed test prediction: reproduction check per family
Before writing any test prediction, `--predict-sealed` re-scores the source run's validation clips from its saved
checkpoint and compares with the run's hashed `val_preds.parquet`. vmap GNN/L0 families (fp32 params): max |diff|
<= 1e-3 (observed ~2e-7 / 0). Pixel baselines store fp16 checkpoints while training scored validation with fp32
weights; first measurement (px-x3d_s-rwf-c4 seed 3): mean 0.0027, max 0.051, val AUROC 0.9566 stored vs 0.9564
re-scored, re-scoring twice identical. Pixel/skeleton criterion: mean |diff| <= 0.01 and max <= 0.1. The check
only guards against a wrong checkpoint/pipeline; it reads no test data. Test predictions use the same fp16 weights.

## D-041 (2026-12-24) Split audit and SAP amendment A-001 (user-approved option A)
Audit scripts: scripts/audit_splits.py, scripts/audit_valrepro.py, scripts/audit_predrepro.py; evidence in
results/audit/. Root cause: scikit-learn <= 1.7.2 StratifiedGroupKFold(shuffle=True) bug (fixed 1.8.0). Test/target
sets unaffected. 35 runs on the 1.5.2 partition superseded and retrained on the frozen partition (manifests/splits/).
Analysis scripts read `ledger.live_entries` (superseded entries excluded, never deleted). See docs/SAP_AMENDMENTS.md A-001.

## D-042 (2026-12-24, GREEN scheduling) VideoMAE LODO tuning moved to the laptop
To save Colab credits the 16 VideoMAE-B LODO tuning jobs (frozen split, same configs/seeds/epochs) run on the laptop
RTX 4050 with activation checkpointing (GATV_GRAD_CKPT=1: memory only, same math, recorded as grad_ckpt in the run
config; measured laptop pilot 7.6 clips/s vs 21.7 on L4). Their queue entries on gat-l4-h are held ("moved to
laptop"). mnv2_bilstm does not fit the laptop GPU (ledgered OOM pilots) and stays on Colab. Hardware is recorded per run.

## D-043 (2026-12-26) mnv2 G1 cells re-run after runtime loss (user decision, option b)
- gat-l4-i was reclaimed by Colab ~06:00 after its 12 mnv2 G1 runs were fetched (artifacts + SHA256SUMS verified)
  but before its ledger shard could be fetched; those 12 runs have no ledger entries. User chose to re-run the 12
  cells (same configurations, selected by plan_runs from ledger-listed tuning runs) rather than recover entries post
  hoc. The fetched artifacts in runs/colab/gat-l4-i/*-g1 are kept, unused, and never enter any analysis.

## D-044 (2026-12-26) VLM jobs on gat-l4-m failed at environment setup; re-queued as *-r2
All 10 VLM jobs of queue/c26_k.yaml failed within seconds on gat-l4-m (12:30 UTC): the VM venv is created by uv and
has no pip, so scripts/vlm_env_run.py (`python -m pip install --target ...`) exited 1 before vlm_zeroshot.py ran.
No model was loaded and no predictions were made. Fix: vlm_env_run.py installs with `uv pip install --target` when
uv is present (pip otherwise); verified on the VM (transformers 4.49.0, accelerate 1.2.1, tokenizers 0.21.0, Qwen2.5-VL
class importable). The same 10 job specs were re-queued under new ids `<id>-r2` (queue/c26_k_vlm_r2.yaml); the
failed jobs stay in the queue/ledger as failed. The VM copy of vlm_env_run.py was patched in place (deploy commit +
this file); vlm_zeroshot.py itself is unchanged.

## D-045 (2026-12-26) VLM CUDA OOM on 22 GB L4 for some clips -> CPU offload of part of the weights (same math)
Three *-r2 VLM jobs (lodo:hockey val, lodo:rlvs test, lodo:rwf2000 val) failed with CUDA OOM ("Tried to allocate
2.39 GiB", 21.3 GiB in use): Qwen2.5-VL-7B bf16 weights (~16.6 GB) + the vision encoder's full-attention activations
for the largest clips (8 frames of 455x256 / 454x256) exceed the L4's 22 GB. Frames are small (short side 256 px), so
this is a memory limit, not a resolution problem. Fix: vlm_zeroshot.py `--max-gpu-gib X` loads the model with
accelerate device_map="auto", max_memory {GPU: X GiB, cpu: 48 GiB}: layers that do not fit stay in CPU RAM and are
moved to the GPU for each forward (execution device = GPU), so weights, inputs, prompt and arithmetic are unchanged;
only placement/speed change. The flag is recorded in the run config (max_gpu_gib) when set. The 3 failed jobs were
re-queued as *-r3 with --max-gpu-gib 15 (queue/c26_k_vlm_r3.yaml); any other VLM job that OOMs gets the same
treatment. Completed VLM runs (no flag) are not re-run.

## D-046 (2026-12-26) Pixel sealed predictions on Colab; worker ships sealed/preds; per-job env
The 31 pending pixel prediction jobs (17 mnv2_bilstm, 14 videomae_b; listed by scripts/plan_predict.py) run on Colab
(mnv2 does not fit the laptop GPU; laptop GPU busy with the multiverse). Checkpoints come from the Drive backup
(--drive-data, same repo-relative paths, 7.6 GB). Two infrastructure changes, no change to any prediction code:
(1) the queue worker now also ships every new sealed/preds/<run_id>/ directory of a job (it shipped only new runs/
dirs, so train_pixel's sealed files would have stayed on the VM); scripts/import_sealed.py takes them from
runs/colab/<session>/<job>/sealed/preds/... after checking the sha256 against the ledger entry. (2) queue jobs may
carry an `env` map (make_queue.py -> spec.env -> worker): the 12 laptop-trained VideoMAE runs were trained with
GATV_GRAD_CKPT=1, which is recorded in their config, so their prediction jobs set it (memory only, same math).
Queue: queue/c27_resume.yaml (31 predictions P1, 6 VLM -r4 P2, VideoMAE lodo:scvd c2-c4 P3).

## D-047 (2026-12-27) gat-l4-n retries: 5 mnv2 predictions at the training eval batch; VLM offload cap 10 GiB
(1) 5 of 17 mnv2_bilstm sealed-prediction jobs failed the D-040 validation-reproduction check (max |diff| 0.106-0.178
> 0.1; the 12 others passed with max 0.038-0.093, mean 0.0036-0.0065). Source of the noise (D-040): fp16 checkpoints +
bf16 autocast; the prediction jobs also used batch 8 while training scored validation with batch 16 (cfg batch), and
batch shape changes bf16 GEMM rounding. The 5 jobs are re-run once with --pred-batch 16 (the training's own eval batch),
under the unchanged D-040 tolerances. If any still fails, it stays failed and the tolerance question goes to the user
(no tolerance change without approval). Affected: lodo:hockey c1 (selected), lodo:rwf2000 c1, c3, c4 (c4 selected),
lodo:scvd c3. (2) VLM: with --max-gpu-gib 15 only ~1.6 GB of weights were offloaded; the vision encoder's activations
(~4.5 GB) + its 2.39 GiB attention spike still OOM'd on 4 jobs (lodo:hockey val, lodo:rlvs test, lodo:rwf2000 val,
lodo:scvd val). Re-queued as *-r5 with --max-gpu-gib 10 (same math, D-045). Queue file: queue/c27_retry.yaml.

## D-048 (2026-12-27) VideoMAE lodo:scvd c4 (and later c3) moved from Colab to the laptop
The laptop GPU became free after the multiverse (45/45 runs + 45 sealed predictions). To shorten the Colab session,
the pending queue job videomae_b-lodo_scvd-c4 on gat-l4-n was marked `skipped` (note "moved to laptop (D-048)") and the
same command runs on the laptop with GATV_GRAD_CKPT=1 (memory only; as for every laptop VideoMAE run, D-042).
Same hyperparameters, seeds, epochs and data; only the hardware differs (recorded in the run's hardware field).

## D-049 (2026-12-27) VLM lodo:rlvs test: offload cap 6 GiB
vlm-lodo_rlvs-test-r5 (--max-gpu-gib 10) OOM'd on a clip needing a 3.61 GiB attention allocation (17.45 GiB in use).
Re-queued once as vlm-lodo_rlvs-test-r6 with --max-gpu-gib 6 (same math, D-045; slower, ~2.5-3 h for 1996 clips).
Budget check before queuing: ~28 CU left, ~18 CU needed for the remaining gat-l4-n work (reserve 5.7 CU kept).
Addendum 09:30: videomae_b-lodo_scvd-c3 also marked skipped on gat-l4-n (the worker's 10 h claim limit would end before it starts; saves ~4 CU); it runs on the laptop right after c4 (scratch/vmae_laptop5.sh). Colab balance 18.95 CU (block 83% spent).

## D-050 (2026-12-27) Threshold code aligned with the frozen SAP §8 (code bug fix; before unblinding)
`vio.stats.calibration.balanced_accuracy_threshold` used the validation scores themselves (+0.5) as candidates;
SAP §8 (frozen) says "midpoints of consecutive distinct scores; ties -> the threshold closest to 0.5". Same partition
of the validation clips, but test clips between two validation scores were classified differently, and the tie rule
differed. Fixed to the SAP rule (midpoints; ties -> closest to 0.5, then smaller; < 2 distinct scores -> 0.5), tests
updated/added. The function had no consumer before scripts/unblind.py (2026-12-27); no reported number used the old
version. Found while building the post-unblinding calibration analysis; no test labels read.

## D-051 (2026-12-27, post hoc) Trainer options for variance decomposition and learning curves; parallel workers
Post-unblinding (all outputs exploratory / Family 4). `train_pg.py`: `--vd-source {init,order,dropout,split}
--vd-level L` (A-004 Q9: one model per run, every source at 0 except the varied one; split = RWF train/val re-drawn by
StratifiedGroupKFold(7) with seed 20261213+1000+L), `--train-frac F` (learning curves: whole dedup groups, seeded
20261213), `--score-test` (scores the protocol's test clips with the final checkpoint into test_scores.parquet; labels
are not read by the trainer). vmap_trainer: optional extra init_seeds / order_seeds (default = seeds). Config keys are
added only when set; the main specification is unchanged (cign3d repro check after the change: max diff 1.2e-7).
Queue: scratch/vd_lc.sh (40 VD runs on RWF with CIGN-3D c3 + 15 learning-curve runs, fractions 0.1/0.25/0.5 x RWF +
4 LODO). Three parallel worker agents build new post-hoc analysis scripts (interpretability; noise/corruptions/early
detection; privacy/subgroups/error sheet/T1-T6); they create new files only and do not commit; the lead commits.

## D-052 (2026-12-27, post hoc) Conformal: zero-exceedance threshold candidate
`vio.stats.conformal._candidate_thresholds` offered only the distinct bank scores and +inf, so a threshold with zero
exceedances on the bank was always +inf (never alarm) and the RCPS variant at alpha = 1/720 came out "not attainable"
even with banks above the SAP §9 feasibility size (n >= ln(0.1)/ln(1-1/720) = 1657). Added the smallest float above the
largest bank score as a candidate (alarm only above every bank score). CRC results for alpha where k >= 1 is allowed
are unchanged. Found when the first post-hoc conformal table was produced; the table is regenerated with the fix.

## D-053 (2026-12-27, post hoc) Interpretability suite provenance
scripts/post_interpretability.py (T8/F9) ran once (1,622 s; ledger kind post_interpretability). After the run the worker
added a RAM guard (wait for >= 4 GB available; fp16->float cast on the GPU instead of in host RAM) — no effect on the
computed numbers, but the committed script differs from the executed one. To keep code and ledger exactly aligned it is
re-run once with the committed version when the laptop GPU is free (queued); the re-run's entry is the reference. The
explainer mask-penalty sweep (synthetic planted-signal task only) is kept as scripts/post_interp_tune_masks.py.
Deviations from the plan: captum not installed (saliency/IG are minimal own implementations); PyG explainers need sparse
graphs, so GNNExplainer/PGExplainer are node-mask variants for the dense models; PGExplainer trained on the validation
clips (its validation numbers are in-sample); the planted check uses a separate synthetic PersonGraphNet.

## D-054 (2026-12-27, after unblinding) ERRATUM: unblind.py averaged the four tuning configurations of GNN cells
Found by a worker agent at ~19:30 IST and confirmed by the lead: scripts/unblind.py `Data.scores()` filtered sealed test
rows by seed only. For every GNN-family cell (cign3d, cign2d, pg-L1..L8, deepsets; 150 cells) the sealed file is the
tuning pack (column tcfg, c1-c4 x seeds 0-2), so test scores were the average over all four configurations instead of
the selected one (SAP §3). Validation scores and thresholds (assemble.val_preds) did filter by tcfg — which is why the
validation dry runs did not show it — and pixel, skeleton and L0 cells (one configuration per run) are byte-identical
under both versions (checked). Example (CIGN-3D, AUROC): RWF test 0.9413 selected vs 0.9350 averaged; lodo:scvd 0.7410 vs
0.7551. Affected: H1, H2, P2, Family 3, G1-clean block, GNN per-cell metrics in results/unblinded/confirmatory.json, and
post-hoc analyses that used the same scorer (calibration, conformal target scores, subgroups, error sheet, multiverse
main-spec reference). Not affected: noise curves, corruptions, early detection, interpretability, privacy features
(they re-score checkpoints of the selected members), the multiverse specs themselves (single-config runs).
Actions: (1) confirmatory.json and UNBLINDED.lock are kept unchanged (unblind.py ran once; never re-run).
(2) scripts/post_common.py (CorrectData: tcfg-filtered scores) and scripts/confirmatory_corrected.py (the identical
analysis steps/functions of unblind.py with the corrected scorer) -> results/unblinded/confirmatory_corrected.json
(ledger kind confirmatory_corrected). (3) Affected post-hoc analyses regenerated with the corrected scorer.
(4) Which file is reported as the confirmatory result requires the user's decision (proposed amendment A-006); both are
reported, with this erratum.

## D-055 (2026-12-27, post hoc) Learning-curve runs: CUDA OOM at test scoring -> inference chunk 16
LODO learning-curve runs with --score-test died with CUDA OOM while scoring the large target test sets (predict_pack
default chunk 512; RLVS 1,996 / Hockey 1,000 clips) — training had finished; all failures are ledgered. With
--score-test the test scoring now uses chunk 16 (inference batching only; training and every other code path
unchanged). Missing learning-curve specs are re-run by scratch/lc_rerun.sh (ledger-driven list).

## D-056 (2026-12-27) USER DECISION: RWF-2000 treated as openly available for the artifact (supersedes the D-006 caution)
The user instructed: treat RWF-2000 as open source and cite its Kaggle page (vulamnguyen/rwf2000, D-001); proceed with
Phase 6. Phase 6 is therefore built so that RWF-derived artifacts (per-clip predictions, labels, checkpoints, pose/graph
caches) can be included in the release bundle. Raw videos are not part of the bundle (the reviewer obtains each dataset
from its source). Making anything public remains a separate step that the user triggers explicitly (DECISION_POLICY RED).

## D-057 (2026-12-28) USER DECISION: error-taxonomy result = the two rater sheets
results/post/error_taxonomy/sheet_rater1.csv and sheet_rater2.csv (200 items, both complete; Cohen's kappa in
kappa.json) are the error-taxonomy result. The user confirmed both sheets were filled in by two human raters from the
author's institution (IISER Kolkata), each working independently from the codebook (codebook.md).
Note: the 200-item sample contains 2 clips drawn twice (RWF test clips appear in both the rwf and lodo:rwf2000 test sets;
E0010/E0018, E0074/E0149); reported as a sampling note.

## D-058 (2026-12-28) USER DECISIONS: licenses, public repository, public images
The user let Claude choose the licenses: code MIT, results/derived data CC BY 4.0. Public release = a NEW repository
built from the clean staged tree (scripts/prepare_public_release.py; fresh history, no internal files), placed at
~/GIT_REPOS/appearance-free-violence-detection for the user to push (GitHub: WordsonRobert/appearance-free-violence-detection)
and archive on Zenodo; the Docker images are made public. All experiments are complete before release.
Addendum: per the user, the public repository lives at <local path> (exFAT; core.fileMode=false); the earlier copy in ~/GIT_REPOS is redundant (user may delete it).
Addendum 2 (2026-12-28): the user created the Zenodo data deposit (draft, 5 files uploaded, md5 verified against the
staged files) and reserved DOI 10.5281/zenodo.25705660 (record 25705660). Identifiers live in scripts/release_ids.py;
the reviewer notebook now points at the public repo (ref v1.0.0) and the Zenodo file URLs; README/CITATION.cff carry the
DOI; the root .zenodo.json of the public repo (software record) links to the data DOI (isSupplementedBy). Only the
code-snapshot tarball in the deposit is rebuilt and replaced before the user publishes; the other 4 files are unchanged.

## D-059 (2026-12-28, after release v1.0.0) Corrections from the pre-paper review (user decisions)
- F8 / T7 privacy frontier: scripts/post_privacy.py read P2 from the original unblinded file (pre-erratum D-054;
  CIGN-3D 0.877). It now reads results/unblinded/confirmatory_corrected.json (A-006) and was rerun in full
  (ledger kind post_privacy). Probe numbers are unchanged except pg-L4 (balanced accuracy 0.6375 -> 0.63625; AUROC
  differs in the 5th decimal): its penultimate features were computed on CPU in the first run and on CUDA now (same
  weights, params_sha256 unchanged; ~1e-7 float differences flip one of 1600 out-of-fold predictions).
- T6: make_results read the extractor cost under a wrong key (empty column); fixed, extractor rows now shown. T6 is
  titled "Compute cost"; no end-to-end efficiency advantage is claimed (the classifiers need detection, tracking and
  pose extraction first). README no longer lists efficiency as an evaluation axis; MODEL_CARD states the limitation.
- Error taxonomy: the user confirmed sheet_rater1/2 were filled in by two human raters from IISER Kolkata (D-057).
- Public-facing documents: stale status wording replaced (DATA_PROVENANCE regenerated from configs/datasets.yaml with
  the Kaggle sources incl. Hockey per D-020 and RWF-2000 per D-056; DATASHEET distribution; env/README; REFORMS;
  ARTIFACT_VERIFICATION). PUBLIC_RELEASE_CHECKLIST.md and SESSION_README.md are internal and excluded from the public tree.
Addendum (2026-12-28): Zenodo new version v1.0.1 staged in release/public_staging/zenodo/ (Drive:
release/public_staging/zenodo_v1.0.1/). Code snapshot = `git archive v1.0.1` of the public repo (commit 45f24918ee2c),
md5 853e747d3401c3dfddd199dfeefb3d3f, verified file-by-file against the tag; bundles and release_manifest.json are
unchanged from v1.0.0 (same md5); .zenodo.json carries version v1.0.1. The concept DOI 10.5281/zenodo.25705659 is shared.
Addendum (2026-12-28): Zenodo v1.0.1 published by the user: DOI 10.5281/zenodo.25715950 (concept DOI
10.5281/zenodo.25705659; v1.0.0 = 10.5281/zenodo.25705660). All 5 published files match the staged files (Zenodo API md5;
docs/ARTIFACT_VERIFICATION.md). The exact published set is kept in release/zenodo_published/v1.0.1/ (Drive backup).
scripts/release_ids.py now points to record 25715950; README/CITATION.cff cite it plus the concept DOI. The reviewer
notebook still clones tag v1.0.1 (identical code and results; only these citation lines differ on main).

## D-060 (2026-12-31, after release v1.0.1) Exploratory analyses for the revised paper; two corrected readings
- `scripts/post_explore.py` (ledger kind post_explore; `results/post/explore/exploratory.json`) adds analyses defined after
  unblinding and labelled exploratory: the transfer gap on clips with and without detected people, SCVD subsets (armed,
  unarmed, 3-6 s, same person count), video against image pretraining, late fusion, ladder contrasts under transfer,
  perturbed perception, and label prediction from container metadata. It reads released predictions only; no video model
  was trained. The script stops unless it reproduces the confirmatory H1 estimate.
- Two runs are in the ledger. In the first, the metadata classifier was fitted without class balancing. On Hockey Fight,
  where the metadata are almost constant, it returned the training-fold prevalence, which is anti-correlated with the
  test fold, and the pooled AUROC fell below 0.5. The second run uses class-balanced fitting and is the one reported. Only the four
  `meta_*` entries differ between the runs.
- Corrected reading, keypoint `dropout` (results/post/noise_curves): the setting writes zeros into coordinates and scores,
  which places the joint at the image corner. It is not evidence about absent joints. MODEL_CARD now says so and reports
  jitter and the detector threshold instead. The numbers are unchanged.
- Corrected reading, attention (results/post/interpretability): removing the person-frames with the highest attention lowers
  the CIGN-3D score more slowly than removing random ones (deletion), whereas inserting them first raises it faster
  than random (insertion). Attention is therefore not presented as an explanation of the decision.
- Public documents: title of the revised paper; "sealed evaluation under a frozen analysis plan" replaces
  "pre-registered", because the plan was frozen in version control and not deposited in a public registry. README and
  CITATION.cff cite the concept DOI, which resolves to the latest Zenodo version. `paper/` regenerates the figures, tables and numbers.
