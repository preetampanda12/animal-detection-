# Experiment log

One row per run. Change **one thing at a time**. "not measured" means not measured — never estimate.

| Run id | Date | Change vs previous | Dataset version | mAP50 | mAP50-95 | Night animal recall | Animal recall 50–100 m | Browser FPS (device) | Conclusion |
|---|---|---|---|---|---|---|---|---|---|
| baseline_yolo11n_coco_640 | 2026-12-08 | pretrained COCO, no fine-tuning (config `ml/configs/baseline_yolo11n_coco.yaml`) | Roboflow test splits: indian_roads_detection v4 + indian_road_obstacles v6 (275 images, 39 animals) | 32.1 (all 9 classes) / 48.2 (6 COCO-supported) | 16.9 / 25.3 | not measured (no night images) | not measured (no distance labels) | ~11 FPS, WebGPU, dev laptop (Ryzen AI 5 340 / Radeon 840M), 1280×720 video. Phone: not measured | Any-animal recall 76.9 % (95 % CI 61.7–87.4) at conf 0.25. Misses = small far animals; top false animals = dashboard idol as "dog". Details: [baseline_eval.md](baseline_eval.md) |
| baseline_yolo11n_coco_640 + dashboard line 0.80 | 2026-12-08 | only change: drop detections ≥ 60 % below a dashboard line (value chosen on **valid**) | same test splits | 31.5 / 47.2 | 16.9 / 25.4 | not measured | not measured | unchanged | Test: false animal boxes 21 → 16 but any-animal recall 76.9 → 71.8 % (2 road cows hidden, no dashboard in view). **Rejected as a fixed default**; dashboard line is now per-mount, off by default (D-011) |

## Test set usage log

The **locked** test set (video-level split, M2) does not exist yet. Uses of interim public test splits:

| Date | Model | Data | Why | Result |
|---|---|---|---|---|
| 2026-12-08 | yolo11n-coco-640 | Roboflow test splits (above) | M1 baseline | [baseline_eval.md](baseline_eval.md) |
| 2026-12-08 | yolo11n-coco-640 + dashboard line 0.80 | same | check a validation-chosen safety default | default rejected (D-011) |
