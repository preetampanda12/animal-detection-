# M1 baseline evaluation (2026-12-08)

**Model:** `yolo11n-coco-640.onnx` — pretrained COCO YOLO11n, no fine-tuning, exported FP32 (see D-004).
**Data:** test splits of two CC BY 4.0 Indian-road datasets from Roboflow Universe — Indian Roads Detection v4 (228 images) + indian road obstacles v6 (47 images) = **275 images**. See [data_sources.md](data_sources.md).
**Pipeline:** the app's own pre/post-processing, mirrored in Python (`ml/common/yolo_onnx.py`).
**Reproduce:**

```powershell
ml/.venv/Scripts/python ml/eval/eval_detector.py --model ml/artifacts/models/yolo11n-coco-640.onnx --dataset ml/configs/datasets/indian_roads_detection_v4.yaml ml/configs/datasets/indian_road_obstacles_v6.yaml --split test
```

Full output (metrics.json, report.md, error images): `ml/artifacts/eval/yolo11n-coco-640__indian_roads_detection_v4+indian_road_obstacles_v6__test/` (git-ignored).

## Metric code check

Our metric code was cross-checked against Ultralytics' own `val` on the same 228 images for classes that map 1:1. Results were identical for cattle (AP50 60.9 / AP50-95 28.1), dog (57.1 / 35.7) and person (14.6 / 3.3). Car differed by 0.6 AP50 (63.1 vs 63.7), from tiny pre/post-processing differences.

## Headline numbers

| | mAP50 | mAP50-95 |
|---|---|---|
| All 9 labelled classes | 32.1 | 16.9 |
| The 6 classes COCO can predict | 48.2 | 25.3 |

**Any animal** (species ignored — the app alerts on any animal): 39 labelled animals, AP50 72.0, precision 58.8 %, **recall 76.9 % (95 % CI 61.7–87.4 %)** at the app's threshold (conf ≥ 0.25). Missed 9, false animal boxes 21.

| Class | GT boxes | COCO has class? | AP50 | AP50-95 | Precision @0.25 | Recall @0.25 (95 % CI) |
|---|---|---|---|---|---|---|
| cattle | 27 | yes (as cow) | 67.6 | 39.9 | 82.6 | 70.4 (51.5–84.1) |
| dog | 10 | yes | 55.2 | 39.7 | 31.6 | 60.0 (31.3–83.2) |
| camel | 2 | **no** | 0 | 0 | — | 0 (found as another animal: 2/2 in "any animal") |
| car | 217 | yes | 61.9 | 31.9 | 37.7 | 78.8 (72.9–83.7) |
| bus_truck | 123 | yes | 41.3 | 22.6 | 32.6 | 73.2 (64.7–80.2) |
| two_wheeler | 254 | yes | 46.1 | 13.2 | 57.1 | 53.5 (47.4–59.6) |
| person | 199 | yes | 17.0 | 4.6 | 20.8 | 43.7 (37.0–50.7) |
| auto_rickshaw | 117 | **no** | 0 | 0 | — | 0 |
| tractor | 1 | **no** | 0 | 0 | — | 0 |

## What could NOT be measured (honest list)

- **Night recall:** not measured. No test image is dark (mean brightness < 60); the dataset has a few dusk/glare frames but no real night set.
- **Recall at 50–100 m:** not measured. A box-height distance proxy put 37 of 39 animals under 25 m, but visual inspection shows several highway animals that are clearly farther; the proxy is unreliable on these stretched, mixed-camera images. A tape-measured distance test set is needed (brief §6.4).
- **Rain/fog, occluded subsets:** no tags in the data.
- **Buffalo / goat / pig / nilgai:** zero or too few labelled examples in the test splits.

## Error analysis (worst cases, `errors/` folder)

| Pattern | Seen in | Effect | Fix |
|---|---|---|---|
| **Dashboard object (a Ganesh idol) detected as "dog"** | 6 of the top 12 false animal boxes | In the live app this sits bottom-centre, inside the driving corridor → **repeated false alerts** | (1) ignore detections below a calibrated hood/dashboard line (M1 quick fix); (2) M4 tracker: an object that does not move in the image while the car moves is part of the car; (3) hard negatives in fine-tuning |
| Small, far animals on highways (≈ 30–50 px tall in a 640 px image) missed | 5 of the 9 misses | Exactly the 50–100 m problem | Two-scale detection with a full-resolution far crop (brief §7), small-object training, higher input resolution |
| Overlapping animals (cow behind cow, seen through a side window) | 2 misses + 2 false boxes | Box merged across two animals | More crowded-herd training data |
| Labelling gaps (unlabelled cows, a "Types of cows" poster image in the test set) | several "false" boxes | Precision looks worse than it is | Label audit before M2 (brief §5) |
| Camel / auto-rickshaw / tractor classes absent in COCO | all of those | Camels were still found as another animal (still alerts); autos are never found | Fine-tuning on our 16 classes (M3) |

## Caveats

- **Tiny animal sample:** 39 animals → recall CI is about ±13 points. Treat animal numbers as a rough baseline, not a KPI.
- Roboflow splits are random per image, not per video → fine for a pretrained baseline (it never saw these images), but **not** usable as our locked test set once we train on the same datasets. M2 builds a proper video-level split.
- Images were stretched to 640×640 by the dataset author, which distorts shapes and may hurt the baseline slightly compared with real 16:9 frames.
- `person` AP is low partly because riders are labelled as separate persons while the model often merges rider + motorcycle.

## Follow-up: dashboard line (own-vehicle filter), 2026-12-08

**Change:** detections whose box is ≥ 60 % below a "dashboard line" are treated as part of our car and never alert (`isOnOwnVehicle` in `packages/core/src/zones.ts`; mirrored by `--dashboard-y` in the evaluator).

**Chosen on validation** (561 images, 37 animals), any-animal at conf ≥ 0.25:

| Dashboard line | Recall | False animal boxes | Precision |
|---|---|---|---|
| off (1.0) | 62.2 % | 20 | 53.5 % |
| 0.90 | 62.2 % | 18 | 56.1 % |
| 0.85 | 62.2 % | 16 | 59.0 % |
| 0.80 | 62.2 % | 15 | 60.5 % |
| 0.75 | 62.2 % | 10 | 69.7 % |
| 0.70 | 62.2 % | 8 | 74.2 % |
| 0.65 | 56.8 % | 8 | 72.4 % |

Recall starts dropping at 0.65, so 0.80 was picked as a default with a safety margin.

**Checked once on test** with 0.80: false animal boxes 21 → 16, but recall **76.9 % → 71.8 %**. The two lost animals were real cows standing on the road in a photo taken with the camera tilted up and **no dashboard in view**, so the road itself filled the bottom 20 % of the frame.

**Decision (D-011):** a fixed default is unsafe because the right line depends on the car and the mount. The default is **off**. The driver sets it on the home screen, the line is drawn on the live view, and the app warns when it is not set. The mount-independent fix is the M4 tracker: an object that stays fixed in the image while the car moves is part of the car. This test-set check changed a safety default (not a metric-tuning choice), and it is logged in `experiments.md`.
