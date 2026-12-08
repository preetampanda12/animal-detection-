"""Python mirror of the app's detection pipeline (packages/core preprocess.ts +
postprocess.ts), so offline evaluation measures what the app actually runs:
letterbox with grey (114) padding -> ONNX Runtime -> best mapped class per
anchor -> confidence filter -> class-aware NMS on *project* classes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from common.classes import COCO_TO_PROJECT, PROJECT_CLASSES

PAD_VALUE = 114


@dataclass
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int


@dataclass
class Detection:
    xyxy: tuple[float, float, float, float]
    cls: str
    score: float
    source_label: str


def letterbox(img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    sw, sh = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - sw) // 2, (size - sh) // 2
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[pad_y : pad_y + sh, pad_x : pad_x + sw] = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
    return canvas, Letterbox(scale, pad_x, pad_y)


def nms(dets: list[Detection], iou_thr: float) -> list[Detection]:
    """Greedy class-aware NMS (same rule as packages/core `nms`), vectorised per class."""
    kept: list[Detection] = []
    for cls in {d.cls for d in dets}:
        group = sorted((d for d in dets if d.cls == cls), key=lambda d: -d.score)
        b = np.array([d.xyxy for d in group], dtype=float)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        alive = np.ones(len(group), dtype=bool)
        for i in range(len(group)):
            if not alive[i]:
                continue
            kept.append(group[i])
            rest = np.where(alive[i + 1 :])[0] + i + 1
            if len(rest) == 0:
                break
            ix1 = np.maximum(b[i, 0], b[rest, 0])
            iy1 = np.maximum(b[i, 1], b[rest, 1])
            ix2 = np.minimum(b[i, 2], b[rest, 2])
            iy2 = np.minimum(b[i, 3], b[rest, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            union = area[i] + area[rest] - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
            alive[rest[iou > iou_thr]] = False
    return sorted(kept, key=lambda d: -d.score)


class OnnxYolo:
    def __init__(self, onnx_path: Path):
        meta_path = onnx_path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.size = int(self.meta["inputSize"])
        names: list[str] = self.meta["classes"]
        mapping = COCO_TO_PROJECT if self.meta["classSet"] == "coco80" else {c: c for c in PROJECT_CLASSES}
        self.names = names
        self.remap = [mapping.get(n) for n in names]
        self.keep_idx = np.array([i for i, m in enumerate(self.remap) if m is not None])
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, img_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45, max_det: int = 300) -> list[Detection]:
        canvas, lb = letterbox(img_bgr, self.size)
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.session.run(None, {self.input_name: x})[0][0]  # (4+nc, anchors)
        boxes, scores_all = out[:4], out[4:]
        scores_kept = scores_all[self.keep_idx]  # only classes we map
        best_k = scores_kept.argmax(axis=0)
        best_s = scores_kept[best_k, np.arange(scores_kept.shape[1])]
        sel = np.where(best_s >= conf)[0]
        if len(sel) > 3000:  # cap NMS work at very low thresholds (mAP evaluation)
            sel = sel[np.argsort(-best_s[sel])[:3000]]
        dets: list[Detection] = []
        h, w = img_bgr.shape[:2]
        for a in sel:
            cx, cy, bw, bh = boxes[:, a]
            x1 = (cx - bw / 2 - lb.pad_x) / lb.scale
            y1 = (cy - bh / 2 - lb.pad_y) / lb.scale
            x2 = (cx + bw / 2 - lb.pad_x) / lb.scale
            y2 = (cy + bh / 2 - lb.pad_y) / lb.scale
            model_cls = int(self.keep_idx[best_k[a]])
            dets.append(
                Detection(
                    (float(max(0, x1)), float(max(0, y1)), float(min(w, x2)), float(min(h, y2))),
                    self.remap[model_cls],
                    float(best_s[a]),
                    self.names[model_cls],
                )
            )
        return nms(dets, iou)[:max_det]
