"""Export the M1 baseline (pretrained COCO YOLO) to ONNX and verify the export.

What this does, step by step:
1. Loads the pretrained PyTorch weights named in the config (downloaded once by
   Ultralytics into ml/artifacts/weights/).
2. Exports to ONNX: a portable model file that ONNX Runtime can run in the
   browser (web), on Android, and on Phase-2 edge boards.
3. Verifies the export: runs the PyTorch model and the ONNX model on the same
   sample images and checks they find the same boxes. Exporting can silently
   break a model (unsupported ops, wrong pre-processing), so we never trust an
   export without this check.
4. Writes `<name>.json` metadata next to the .onnx (class names, input size,
   checksum, licence) which the app reads at startup.

Usage (from repo root):
    ml/.venv/Scripts/python ml/export/export_baseline.py --config ml/configs/baseline_yolo11n_coco.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO_ROOT / "ml" / "artifacts"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare_predictions(pt_model, onnx_model, images: list[Path], imgsz: int, conf: float = 0.25) -> dict:
    """Match each PyTorch box to the best same-class ONNX box; report agreement."""
    total, matched, worst_iou = 0, 0, 1.0
    for img in images:
        p = pt_model.predict(str(img), imgsz=imgsz, conf=conf, verbose=False)[0]
        o = onnx_model.predict(str(img), imgsz=imgsz, conf=conf, verbose=False)[0]
        pb, pc = p.boxes.xyxy.tolist(), p.boxes.cls.tolist()
        ob, oc = o.boxes.xyxy.tolist(), o.boxes.cls.tolist()
        for box, cls in zip(pb, pc):
            total += 1
            best = max((box_iou(box, b) for b, c in zip(ob, oc) if c == cls), default=0.0)
            if best >= 0.9:
                matched += 1
            worst_iou = min(worst_iou, best)
    return {"pytorch_boxes": total, "matched_iou_0_9": matched, "worst_iou": round(worst_iou, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "models")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    exp = cfg["export"]
    imgsz = int(cfg["imgsz"])

    from ultralytics import YOLO, __version__ as ul_version
    from ultralytics.utils import ASSETS

    weights_dir = ARTIFACTS / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights = weights_dir / cfg["model"]
    if not weights.exists():
        # Ultralytics downloads known weight names into the current directory.
        tmp = YOLO(cfg["model"])  # triggers download
        downloaded = Path(cfg["model"])
        if downloaded.exists():
            shutil.move(str(downloaded), weights)
        else:
            shutil.copy(tmp.ckpt_path, weights)

    model = YOLO(str(weights))
    onnx_path = Path(
        model.export(
            format=exp["format"],
            imgsz=imgsz,
            opset=exp["opset"],
            dynamic=exp["dynamic"],
            simplify=exp["simplify"],
            half=exp["half"],
            nms=exp["nms"],
        )
    )

    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{Path(cfg['model']).stem}-coco-{imgsz}"
    final = args.out / f"{name}.onnx"
    shutil.move(str(onnx_path), final)

    # --- Verify the export (same boxes as PyTorch on sample images) ---
    samples = sorted(ASSETS.glob("*.jpg"))
    onnx_model = YOLO(str(final), task="detect")
    check = compare_predictions(model, onnx_model, samples, imgsz)
    ok = check["pytorch_boxes"] > 0 and check["matched_iou_0_9"] == check["pytorch_boxes"]
    print(f"Export check on {len(samples)} sample images: {check} -> {'OK' if ok else 'MISMATCH'}")

    # --- Inspect input/output shapes with onnxruntime directly ---
    import onnxruntime as ort

    sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]

    names = model.names  # {index: name}
    meta = {
        "name": name,
        "file": final.name,
        "task": "detect",
        "classes": [names[i] for i in range(len(names))],
        "classSet": "coco80",
        "inputSize": imgsz,
        "input": {"name": inp.name, "shape": inp.shape},
        "output": {"name": out.name, "shape": out.shape},
        "opset": exp["opset"],
        "precision": "fp16" if exp["half"] else "fp32",
        "sha256": sha256(final),
        "bytes": final.stat().st_size,
        "source": f"Ultralytics {cfg['model']} pretrained on COCO (no fine-tuning)",
        "license": "AGPL-3.0 (Ultralytics). Research/demo use only until licensing is decided - docs/decisions.md D-003",
        "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ultralytics": ul_version,
        "config": str(args.config.resolve().relative_to(REPO_ROOT)).replace("\\", "/"),
        "exportCheck": {**check, "ok": ok},
    }
    (args.out / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {final} ({meta['bytes'] / 1e6:.1f} MB) and {name}.json")
    print(f"Input {inp.name} {inp.shape} -> output {out.name} {out.shape}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
