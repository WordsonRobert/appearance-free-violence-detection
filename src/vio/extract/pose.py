"""Stage `pose2d`: RTMW whole-body (133 COCO-WholeBody keypoints) on cached person boxes.

Reference implementation: rtmlib.RTMPose (preprocess = bbox_xyxy2cs(padding=1.25) ->
top_down_affine -> (img - mean) / std on the BGR frame; postprocess = get_simcc_maximum /
simcc_split_ratio 2.0 -> rescale). This module re-uses those exact functions but batches crops
(if the ONNX input has a dynamic batch dim; otherwise it loops). `tests/test_pose.py` checks
equality with rtmlib.RTMPose on real frames.

Box selection (declared, identical for all datasets): class person (COCO 0), conf >= 0.25 (the
lowest multiverse level), top MAX_PERSONS by confidence per frame.
"""

from __future__ import annotations

import numpy as np

MAX_PERSONS = 8
PERSON_CONF = 0.25
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


class BatchedRTMPose:
    def __init__(self, onnx_path: str, input_size=(192, 256), device: str = "cuda"):
        import onnxruntime as ort

        if device == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # load the CUDA 12 / cuDNN 9 libs shipped with torch's nvidia-* wheels
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=prov)
        self.inp = self.sess.get_inputs()[0]
        self.outs = [o.name for o in self.sess.get_outputs()]
        self.input_size = tuple(input_size)  # (w, h)
        b = self.inp.shape[0]
        self.dynamic_batch = not isinstance(b, int)

    def _prep(self, frame: np.ndarray, box):
        from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, top_down_affine

        center, scale = bbox_xyxy2cs(np.asarray(box, dtype=np.float32), padding=1.25)
        img, scale = top_down_affine(self.input_size, scale, center, frame)
        img = (img - MEAN) / STD
        return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32), center, scale

    def __call__(self, crops_src: list[tuple[np.ndarray, np.ndarray]], batch: int = 64):
        """crops_src: list of (frame, xyxy box). Returns kpts [M, K, 2] (pixels), scores [M, K]."""
        from rtmlib.tools.pose_estimation.post_processings import get_simcc_maximum

        if not crops_src:
            return np.zeros((0, 133, 2), np.float32), np.zeros((0, 133), np.float32)
        prepped = [self._prep(f, b) for f, b in crops_src]
        kp_all, sc_all = [], []
        step = batch if self.dynamic_batch else 1
        for s in range(0, len(prepped), step):
            chunk = prepped[s : s + step]
            x = np.stack([c[0] for c in chunk])
            simcc_x, simcc_y = self.sess.run(self.outs, {self.inp.name: x})
            locs, scores = get_simcc_maximum(simcc_x, simcc_y)
            kp = locs / 2.0
            for k, (_, center, scale) in enumerate(chunk):
                kp_all.append(kp[k] / np.array(self.input_size) * scale + center - scale / 2)
                sc_all.append(scores[k])
        return np.stack(kp_all).astype(np.float32), np.stack(sc_all).astype(np.float32)


def select_person_boxes(det_frame, conf: float = PERSON_CONF, max_persons: int = MAX_PERSONS):
    """det_frame: DataFrame rows of one frame (cls, conf, x1..y2). Returns the kept rows."""
    p = det_frame[(det_frame.cls == 0) & (det_frame.conf >= conf)]
    return p.sort_values("conf", ascending=False, kind="mergesort").head(max_persons)
