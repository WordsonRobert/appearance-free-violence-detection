"""Plain labels for the supplementary tables written by make_supp_tables.py (cells unchanged).  python relabel_tables.py <dir>"""
import sys
from pathlib import Path

ALL = {"L0-fixed": "L0", "GAT attention": "Graph attention", "keypoint dropout": "joints moved to image corner",
       " (exploratory)": "", "every appearance-free model": "every geometric model"}
ONE = {
    "sup_T2": {"The pixel models lead on every metric; among appearance-free models CIGN-3D and the ladder rungs from L2 upward are close to one another.":
               "VideoMAE-B has the highest AUROC, balanced accuracy, F1, MCC and AUPRC; CIGN-3D and the ladder rungs from L2 upward are close to one another.",
               "Accuracy reported by the original authors, on their own protocols and not re-run here:": "Accuracy reported by the original authors under their own protocols:"},
    "sup_T3": {"Every appearance-free model is weakest on SCVD.": "All neural geometric models are weakest on SCVD.",
               "Last three rows: plain mean of the four AUROCs, no CI. The single-source transfer matrix (train on one dataset, test on another) was planned but not run.":
               "Last three rows: plain mean of the four AUROCs, without CI."},
    "sup_T4": {"Descriptive: the plan tested these steps only if the primary or the in-domain comparison succeeded, and neither did. ": "",
               " Rung L6 (world-grounded 3D) and the optical-flow and appearance reference rungs were not run.": ""},
    "sup_T5": {"CIGN-3D beats only MobileNetV2-BiLSTM.": "CIGN-3D exceeds only MobileNetV2-BiLSTM."},
    "sup_T6": {"dominates the cost of every geometric model, so no efficiency claim is made.": "dominates the cost of every geometric model."},
    "sup_T8": {"Gains over random are small, so no interpretability claim is made.":
               "For CIGN-3D only integrated gradients improves on a random ranking in deletion; graph attention is worse than random."},
    "sup_T9": {"Dropping 10\\% of keypoints costs CIGN-3D more than any single image corruption costs VideoMAE-B (Table~\\ref{stab:t9b}).":
               "Raising the detector threshold lowers transfer mainly on Hockey and SCVD.",
               "dropout removes each keypoint with probability $p$": "the second perturbation sets the coordinates and the score of each keypoint, with probability $p$, to zero, which places the joint at the corner of the image and not at a plausible position"},
    "sup_erratum": {"Effect of the corrected unblinding script": "Effect of the corrected scoring script"},
}
for f in sorted(Path(sys.argv[1]).glob("sup_*.tex")):
    s = f.read_text()
    for a, b in ONE.get(f.stem, {}).items():
        if a not in s:
            assert b in s, (f.stem, a)
        s = s.replace(a, b)
    for a, b in ALL.items():
        s = s.replace(a, b)
    f.write_text(s)
