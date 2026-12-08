"""The Python mirror of the app pipeline must match Ultralytics' own ONNX
inference on a sample image (same boxes after COCO -> project remapping)."""

import sys
from pathlib import Path

import cv2
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))
MODEL = REPO / "ml" / "artifacts" / "models" / "yolo11n-coco-640.onnx"

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run ml/export/export_baseline.py first")


def test_matches_ultralytics_on_bus():
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS

    from common.classes import COCO_TO_PROJECT
    from common.yolo_onnx import OnnxYolo
    from eval.metrics import iou_matrix

    img_path = ASSETS / "bus.jpg"
    ours = OnnxYolo(MODEL).predict(cv2.imread(str(img_path)), conf=0.25, iou=0.45)
    ref = YOLO(str(MODEL), task="detect").predict(str(img_path), imgsz=640, conf=0.25, verbose=False)[0]
    ref_boxes = [
        (b, COCO_TO_PROJECT[ref.names[int(c)]])
        for b, c in zip(ref.boxes.xyxy.tolist(), ref.boxes.cls.tolist())
        if ref.names[int(c)] in COCO_TO_PROJECT
    ]
    assert len(ours) == len(ref_boxes)
    import numpy as np

    for box, cls in ref_boxes:
        same = [d for d in ours if d.cls == cls]
        best = iou_matrix(np.array([box]), np.array([d.xyxy for d in same])).max()
        assert best > 0.95
