"""Evaluate an exported ONNX detector on one or more YOLO-format dataset splits.

Runs the same pipeline as the app (ml/common/yolo_onnx.py), maps dataset labels
and model classes to common *evaluation classes* (from each dataset config), and
writes metrics.json + report.md + error-analysis images.

Usage (from repo root):
    ml/.venv/Scripts/python ml/eval/eval_detector.py \
        --model ml/artifacts/models/yolo11n-coco-640.onnx \
        --dataset ml/configs/datasets/a.yaml ml/configs/datasets/b.yaml --split test

Rules (brief §6): thresholds are chosen on *validation*, never on test; every
use of the locked test set is logged in docs/experiments.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))

from common.yolo_onnx import OnnxYolo  # noqa: E402
from eval.metrics import (  # noqa: E402
    Box,
    ImageRecord,
    evaluate_class,
    gt_recall_by_bucket,
    iou_matrix,
    match_image,
    operating_point,
    relabel,
    wilson_interval,
)

# Typical heights (m) per evaluation class for the distance proxy (same priors as packages/core).
CLASS_HEIGHT_M = {
    "cattle": 1.4, "cow": 1.4, "buffalo": 1.45, "dog": 0.6, "goat": 0.75, "sheep": 0.8, "pig": 0.75,
    "horse_donkey": 1.45, "deer_nilgai": 1.4, "elephant": 2.8, "camel": 2.0, "person": 1.65,
    "two_wheeler": 1.4, "auto_rickshaw": 1.75, "car": 1.5, "bus_truck": 3.2, "tractor": 2.4, "animal": 1.0,
}
DISTANCE_BUCKETS = [(0, 25), (25, 50), (50, 75), (75, 100), (100, math.inf)]
DARK_MEAN_LUMA = 60  # heuristic "dark image" tag; NOT a verified night label


def load_split(
    root: Path, split: str, names: list[str], gt_map: dict[str, str], ignore: set[str], prefix: str
) -> list[ImageRecord]:
    """Read a YOLO-format split. Labels in `gt_map` become GT boxes (renamed to
    evaluation classes); labels in `ignore` become ignore regions (predictions on
    them are neither TP nor FP); all other labels are dropped."""
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    if not img_dir.exists():
        raise SystemExit(f"Missing {img_dir}. Download the dataset first (see ml/data/).")
    records = []
    for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        rec = ImageRecord(f"{prefix}/{img_path.name}", w, h)
        rec.path = img_path  # type: ignore[attr-defined]
        rec.ignore = []  # type: ignore[attr-defined]
        luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        rec.tags.add("dark" if luma < DARK_MEAN_LUMA else "bright")
        lbl = lbl_dir / (img_path.stem + ".txt")
        if lbl.exists():
            for line in lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                k = int(parts[0])
                vals = list(map(float, parts[1:]))
                if len(vals) == 4:
                    cx, cy, bw, bh = vals
                    x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
                else:  # polygon "x1 y1 x2 y2 ..." -> its bounding box (same as Ultralytics)
                    xs, ys = vals[0::2], vals[1::2]
                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                box = (x1 * w, y1 * h, x2 * w, y2 * h)
                name = names[k] if 0 <= k < len(names) else str(k)
                if name in gt_map:
                    rec.gt.append(Box(box, gt_map[name]))
                elif name in ignore:
                    rec.ignore.append(box)  # type: ignore[attr-defined]
        records.append(rec)
    return records


def drop_preds_on_ignored(rec: ImageRecord, iou_thr: float = 0.5) -> None:
    ign = getattr(rec, "ignore", [])
    if not ign or not rec.pred:
        return
    ious = iou_matrix(np.array([p.xyxy for p in rec.pred]), np.array(ign))
    rec.pred = [p for p, row in zip(rec.pred, ious) if row.max() < iou_thr]


OWN_VEHICLE_MIN_FRACTION = 0.6  # same as packages/core zones.ts


def on_own_vehicle(xyxy, img_h: int, dashboard_y: float) -> bool:
    """Mirror of packages/core `isOnOwnVehicle`: box mostly below the dashboard line."""
    if dashboard_y >= 1:
        return False
    line = dashboard_y * img_h
    h = xyxy[3] - xyxy[1]
    if h <= 0:
        return xyxy[1] >= line
    return max(0.0, xyxy[3] - max(xyxy[1], line)) / h >= OWN_VEHICLE_MIN_FRACTION


def distance_proxy_bucket(hfov_deg: float, assumed_aspect: float):
    """Distance PROXY from apparent box height, for a typical phone frame.

    Uses box height as a fraction of image height, which survives Roboflow's
    "stretch to 640x640" (stretching changes width; height fractions stay), and
    assumes the original photo had `assumed_aspect` (16:9) and `hfov_deg` FOV:
        d ≈ (aspect / 2 / tan(hfov/2)) · H_class / (h_box / H_image)
    """
    f_over_h = assumed_aspect / 2 / math.tan(math.radians(hfov_deg / 2))

    def bucket(rec: ImageRecord, box: Box) -> str:
        frac = max(box.xyxy[3] - box.xyxy[1], 1.0) / rec.height
        d = f_over_h * CLASS_HEIGHT_M.get(getattr(box, "orig_gt", box.cls), 1.4) / frac
        for lo, hi in DISTANCE_BUCKETS:
            if lo <= d < hi:
                return f"{lo}-{hi if hi != math.inf else '+'} m"
        return "unknown"

    return bucket


def fmt(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * x:.1f}"


def ci(c) -> str:
    return f"{fmt(c[0])}–{fmt(c[1])}"


def mean(vals) -> float:
    vals = [v for v in vals if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def save_error_examples(records, out_dir: Path, conf: float, limit: int = 25):
    """Draw the biggest missed animals (FN) and the most confident wrong animal
    boxes (FP). `records` must be class-agnostic (animals relabelled 'animal')."""
    fns, fps = [], []
    for r in records:
        g = [b for b in r.gt if b.cls == "animal"]
        p = [b for b in r.pred if b.cls == "animal" and b.score >= conf]
        tp, _, used = match_image(g, p, 0.5)
        fns += [(r, b, (b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1])) for b, hit in zip(g, used) if not hit]
        fps += [(r, b, b.score) for b, ok in zip(p, tp) if not ok]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, items in (("FN", sorted(fns, key=lambda t: -t[2])[:limit]), ("FP", sorted(fps, key=lambda t: -t[2])[:limit])):
        for i, (r, b, key) in enumerate(items):
            img = cv2.imread(str(r.path))
            for g in r.gt:  # green = labelled
                x1, y1, x2, y2 = map(int, g.xyxy)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 1)
            for q in r.pred:  # orange = model output at the app threshold
                if q.score >= conf:
                    x1, y1, x2, y2 = map(int, q.xyxy)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 165, 255), 1)
                    cv2.putText(img, f"{getattr(q, 'orig', q.cls)} {q.score:.2f}", (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
            x1, y1, x2, y2 = map(int, b.xyxy)  # red = this error
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            name = f"{kind}_{i:02d}_{Path(r.image_id).stem[:40]}.jpg"
            cv2.imwrite(str(out_dir / name), img)
            rows.append({"kind": kind, "file": name, "image": r.image_id, "score_or_area": round(float(key), 3), "tags": sorted(r.tags)})
    (out_dir / "index.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return len(fns), len(fps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, nargs="+", required=True, help="dataset config YAMLs (ml/configs/datasets/)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf-map", type=float, default=0.001, help="low threshold used for AP/mAP")
    ap.add_argument("--conf-op", type=float, default=0.25, help="operating threshold (what the app uses)")
    ap.add_argument("--iou-nms", type=float, default=0.45)
    ap.add_argument("--hfov", type=float, default=70.0, help="assumed camera FOV for the distance proxy")
    ap.add_argument("--aspect", type=float, default=16 / 9, help="assumed original image aspect for the distance proxy")
    ap.add_argument("--dashboard-y", type=float, default=1.0, help="app's dashboard line (1 = off); predictions mostly below it are dropped")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N images per dataset (debug)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252

    configs =[yaml.safe_load(d.read_text(encoding="utf-8")) for d in args.dataset]
    model = OnnxYolo(args.model)
    animal_classes: set[str] = set()
    model_can_predict: set[str] = set()
    records: list[ImageRecord] = []
    t_total = 0.0
    for ds in configs:
        root = (REPO / ds["root"]).resolve()
        data_yaml = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
        raw = data_yaml["names"]
        names = raw if isinstance(raw, list) else [raw[i] for i in sorted(raw)]
        unknown = (set(ds["gt_map"]) | set(ds.get("ignore", []))) - set(names)
        if unknown:
            raise SystemExit(f"{ds['name']}: config names not in data.yaml: {sorted(unknown)}")
        pred_map: dict[str, str] = ds["pred_map"]
        animal_classes |= set(ds["animal_classes"])
        # Evaluation classes the MODEL can actually output (e.g. COCO has no auto-rickshaw).
        model_can_predict |= {pred_map[c] for c in model.remap if c is not None and c in pred_map}
        recs = load_split(root, args.split, names, ds["gt_map"], set(ds.get("ignore", [])), ds["name"])
        if args.limit:
            recs = recs[: args.limit]
        for i, r in enumerate(recs):
            img = cv2.imread(str(r.path))
            t0 = time.perf_counter()
            dets = model.predict(img, conf=args.conf_map, iou=args.iou_nms)
            t_total += time.perf_counter() - t0
            r.pred = []
            for d in dets:
                if d.cls in pred_map:
                    b = Box(d.xyxy, pred_map[d.cls], d.score)
                    b.orig = d.cls  # type: ignore[attr-defined]
                    r.pred.append(b)
            drop_preds_on_ignored(r)
            r.pred = [b for b in r.pred if not on_own_vehicle(b.xyxy, r.height, args.dashboard_y)]
            if (i + 1) % 100 == 0:
                print(f"  {ds['name']}: {i + 1}/{len(recs)} images")
        records += recs

    eval_classes = sorted({b.cls for r in records for b in r.gt})

    # Class-agnostic copy FIRST (keeps e.g. 'sheep' predictions on goats: the app
    # would still alert), then restrict per-class predictions to labelled classes.
    agnostic = relabel(records, {c: "animal" for c in animal_classes})
    for a, r in zip(agnostic, records):
        a.path = r.path  # type: ignore[attr-defined]
        for qa, q in zip(a.pred, r.pred):
            qa.orig = getattr(q, "orig", q.cls)  # type: ignore[attr-defined]
        for ga, g in zip(a.gt, r.gt):
            ga.orig_gt = g.cls  # type: ignore[attr-defined]
    for r in records:
        r.pred = [b for b in r.pred if b.cls in eval_classes]

    per_class = {}
    for c in eval_classes:
        m = evaluate_class(records, c)
        op = operating_point(records, c, args.conf_op)
        m.update({f"op_{k}": v for k, v in op.items()})
        m["op_recall_ci95"] = wilson_interval(op["tp"], op["tp"] + op["fn"])
        m["model_can_predict"] = c in model_can_predict
        per_class[c] = m
    all_cls = [c for c in eval_classes if per_class[c]["n_gt"] > 0]
    supported = [c for c in all_cls if per_class[c]["model_can_predict"]]

    any_animal = evaluate_class(agnostic, "animal")
    op = operating_point(agnostic, "animal", args.conf_op)
    any_animal.update({f"op_{k}": v for k, v in op.items()})
    any_animal["op_recall_ci95"] = wilson_interval(op["tp"], op["tp"] + op["fn"])
    by_distance = gt_recall_by_bucket(agnostic, {"animal"}, args.conf_op, distance_proxy_bucket(args.hfov, args.aspect))
    by_light = gt_recall_by_bucket(agnostic, {"animal"}, args.conf_op, lambda r, b: "dark" if "dark" in r.tags else "bright")
    by_source = gt_recall_by_bucket(agnostic, {"animal"}, args.conf_op, lambda r, b: r.image_id.split("/")[0])
    by_species = gt_recall_by_bucket(agnostic, {"animal"}, args.conf_op, lambda r, b: getattr(b, "orig_gt", "?"))

    run_id = f"{args.model.stem}__{'+'.join(ds['name'] for ds in configs)}__{args.split}" + (f"__dash{args.dashboard_y:g}" if args.dashboard_y < 1 else "")
    out = args.out or (REPO / "ml" / "artifacts" / "eval" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    n_fn, n_fp = save_error_examples(agnostic, out / "errors", args.conf_op)

    model_abs = args.model.resolve()
    result = {
        "run_id": run_id,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": str(model_abs.relative_to(REPO)).replace("\\", "/") if model_abs.is_relative_to(REPO) else str(model_abs),
        "model_sha256": model.meta.get("sha256"),
        "datasets": [{k: d.get(k) for k in ("name", "source", "version", "license")} for d in configs],
        "split": args.split,
        "images": len(records),
        "conf_map": args.conf_map,
        "conf_op": args.conf_op,
        "iou_nms": args.iou_nms,
        "dashboard_y": args.dashboard_y,
        "cpu_ms_per_image": 1000 * t_total / max(len(records), 1),
        "mAP50_all_classes": mean([per_class[c]["ap50"] for c in all_cls]),
        "mAP50_95_all_classes": mean([per_class[c]["ap50_95"] for c in all_cls]),
        "mAP50_model_supported_classes": mean([per_class[c]["ap50"] for c in supported]),
        "mAP50_95_model_supported_classes": mean([per_class[c]["ap50_95"] for c in supported]),
        "per_class": per_class,
        "any_animal": any_animal,
        "animal_recall_by_distance_proxy": by_distance,
        "animal_recall_by_brightness": by_light,
        "animal_recall_by_source": by_source,
        "animal_recall_by_species": by_species,
        "animal_errors_at_op": {"missed": n_fn, "false_boxes": n_fp},
        "notes": [
            f"distance buckets are a PROXY from box height (assumes {args.hfov:.0f} deg FOV and {args.aspect:.2f} aspect originals); not measured distances",
            f"'dark' = mean luma < {DARK_MEAN_LUMA}; a heuristic, not a verified night label",
            "classes the model cannot predict count as AP 0 in *_all_classes",
            "95% CI = Wilson interval; wide intervals mean too few examples to trust the number",
        ],
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        f"# Evaluation: {run_id}",
        "",
        f"- Model: `{result['model']}`",
        "- Data: " + "; ".join(f"{d['name']} (v{d.get('version')}, {d.get('license')})" for d in configs) + f"; split `{args.split}`, {len(records)} images",
        f"- mAP computed at conf ≥ {args.conf_map}; precision/recall at the app's operating threshold conf ≥ {args.conf_op}, IoU 0.5",
        f"- Dashboard line (app filter): {'off' if args.dashboard_y >= 1 else args.dashboard_y}",
        f"- CPU time (onnxruntime on this PC, incl. pre/post): {result['cpu_ms_per_image']:.0f} ms/image",
        "",
        "| | mAP50 | mAP50-95 |",
        "|---|---|---|",
        f"| All labelled classes ({len(all_cls)}) | {fmt(result['mAP50_all_classes'])} | {fmt(result['mAP50_95_all_classes'])} |",
        f"| Only classes the model can predict ({len(supported)}) | {fmt(result['mAP50_model_supported_classes'])} | {fmt(result['mAP50_95_model_supported_classes'])} |",
        "",
        "## Per class",
        "",
        "| Class | GT boxes | Model has class? | AP50 | AP50-95 | Precision @op | Recall @op (95% CI) |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in all_cls:
        m = per_class[c]
        lines.append(
            f"| {c}{' (animal)' if c in animal_classes else ''} | {m['n_gt']} | {'yes' if m['model_can_predict'] else '**no**'} | "
            f"{fmt(m['ap50'])} | {fmt(m['ap50_95'])} | {fmt(m['op_precision'])} | {fmt(m['op_recall'])} ({ci(m['op_recall_ci95'])}) |"
        )
    lines += [
        "",
        "## Any animal (species ignored — what matters for an alert)",
        "",
        f"- Labelled animals: {any_animal['n_gt']}; AP50 {fmt(any_animal['ap50'])}; precision @op {fmt(any_animal['op_precision'])}; "
        f"**recall @op {fmt(any_animal['op_recall'])} (95% CI {ci(any_animal['op_recall_ci95'])})**; "
        f"missed {any_animal['op_fn']}, false boxes {any_animal['op_fp']}",
    ]
    order = {f"{lo}-{hi if hi != math.inf else '+'} m": i for i, (lo, hi) in enumerate(DISTANCE_BUCKETS)}
    for title, table, key_order in (
        ("Distance proxy", by_distance, lambda k: order.get(k, 99)),
        ("Species (label)", by_species, lambda k: k),
        ("Image brightness", by_light, lambda k: k),
        ("Source dataset", by_source, lambda k: k),
    ):
        lines += ["", f"| {title} | Animals | Found | Recall (95% CI) |", "|---|---|---|---|"]
        for key in sorted(table, key=key_order):
            st = table[key]
            lines.append(f"| {key} | {st['n']} | {st['found']} | {fmt(st['recall'])} ({ci(wilson_interval(st['found'], st['n']))}) |")
    lines += ["", "## Notes", ""] + [f"- {n}" for n in result["notes"]]
    lines += ["", f"Error examples: `errors/` (largest missed animals and most confident false animal boxes; {n_fn} missed, {n_fp} false at op)."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
