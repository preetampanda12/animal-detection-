# Experiment log

One row per run. Change **one thing at a time**. "not measured" means not measured — never estimate.

| Run id | Date | Change vs previous | Dataset version | mAP50 | mAP50-95 | Night animal recall | Animal recall 50–100 m | Browser FPS (device) | Conclusion |
|---|---|---|---|---|---|---|---|---|---|
| baseline_yolo11n_coco_640 | 2026-12-08 | pretrained COCO, no fine-tuning (config `ml/configs/baseline_yolo11n_coco.yaml`) | none yet | not measured | not measured | not measured | not measured | ~11 FPS, WebGPU, dev laptop (Ryzen AI 5 340 / Radeon 840M), 1280×720 video. Phone: not measured | Export verified; metrics wait for a labeled Indian-road test set |

## Locked test set usage log

| Date | Model | Why | Result file |
|---|---|---|---|
| — | — | test set not created yet | — |
