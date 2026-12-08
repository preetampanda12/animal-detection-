# M1 — Baseline web demo: status

Last updated 2026-12-08 (baseline evaluation added).

## Done

| Item | Where | Verified how |
|---|---|---|
| pnpm monorepo (`packages/core`, `apps/app`, `ml`, `docs`) | repo root | install + typecheck |
| Pure-TS core: class map, letterbox, YOLO decode + NMS, distance (size + ground plane, with range), speed-based warning distance, GPS speed smoothing, corridor zones, M1 alert policy, voice message builder (hi / or / en), platform adapter interfaces | `packages/core` | 36 unit tests (Vitest), `tsc` with **no DOM types** (proves no platform dependency) |
| Baseline export: YOLO11n COCO → ONNX (opset 17, FP32, 640) + metadata JSON + automatic PyTorch-vs-ONNX check | `ml/export/export_baseline.py`, `ml/configs/baseline_yolo11n_coco.yaml` | 8/8 boxes matched at IoU ≥ 0.9 |
| Web inference in a Web Worker (ONNX Runtime Web, WebGPU → WASM fallback) | `apps/app/worker/detector.worker.ts` | in Chrome: bus.jpg detections equal the Python reference (±2 px, ±0.01) on both WebGPU and WASM |
| Expo web app: home (language, rough calibration, wet road), drive screen for **live camera** and **uploaded video**, boxes + distance range + corridor overlay, HUD (speed, warning distance, FPS, latency), caution tone, danger voice, wake lock, background warning, disclaimer | `apps/app/src` | uploaded-video path run end-to-end in Chrome on the dev laptop |
| Docs | `docs/` | — |

## Measured (only these numbers are real)

| What | Value | Conditions |
|---|---|---|
| ONNX model size | 10.7 MB | FP32 |
| Model load + warm-up | ~3.0 s + ~2.6 s | Chrome, WebGPU, dev laptop |
| Inference (model only) | ~65–110 ms / frame | Chrome WebGPU, Radeon 840M laptop iGPU |
| Inference (model only) | ~560–650 ms / frame | Chrome WASM, single thread (not cross-origin isolated) |
| End-to-end loop | ~11 FPS | 1280×720 video, WebGPU, dev laptop |
| Decode + NMS in TS | ~1–3 ms | in worker |

### Baseline accuracy (details: [baseline_eval.md](baseline_eval.md))

275 test images from two CC BY 4.0 Indian-road datasets, 39 labelled animals:

| What | Value |
|---|---|
| mAP50 / mAP50-95, 6 classes COCO can predict | 48.2 / 25.3 |
| mAP50 / mAP50-95, all 9 labelled classes | 32.1 / 16.9 |
| **Any-animal recall** at the app threshold (conf ≥ 0.25) | **76.9 %** (95 % CI 61.7–87.4 %) |
| Any-animal precision at conf ≥ 0.25 | 58.8 % (partly label gaps) |
| Night recall, recall at 50–100 m | not measured (no night images, no distance labels) |

## Not measured yet (blocks M1 sign-off)

1. **Night recall and recall at 50–100 m** — needs our own dashcam footage with measured distances (M2).
2. **FPS on a mid-range Android phone.** Needs the app served over HTTPS to the phone.
3. **Live camera path** on a phone (camera resolution granted, GPS speed, voice availability per language).
4. **Distance error** vs tape-measured distances (M4 calibration, but a first check is cheap).

## Known limitations (honest list)

- Baseline is a general COCO model: no buffalo / goat / pig / nilgai / camel / auto-rickshaw / tractor classes; weak on small far animals and at night.
- No tracker yet → a roadside animal walking toward the road is **not** escalated until M4.
- WASM fallback is ~1.6 FPS: phones without WebGPU will be unusable until we (a) serve with COOP/COEP headers for multi-threading and (b) try smaller inputs (320/416) and INT8 — M3/M4 work.
- `public/ort` currently ships all ONNX Runtime variants (~90 MB). Trim to the ones we use before adding offline caching (M4).
- Browser detection stops when the app is in the background (web limitation; fixed by the React Native app in M6).
- Hindi/Odia message text needs native-speaker review; Odia TTS is missing on many phones (the app says so on screen).

## Next steps to close M1

1. ~~Baseline accuracy on public Indian-road test sets~~ — done, see [baseline_eval.md](baseline_eval.md).
2. ~~Dashboard-object false alerts~~ — dashboard line added (per-mount setting, off by default, drawn on the live view; D-011). The robust fix comes with the M4 tracker.
3. Serve the web app over HTTPS (tunnel or a staging host) and measure FPS + live camera on your Android phone.

## ML concepts used in M1 (plain words)

- **Object detection model:** a neural network that looks at an image and outputs boxes, each with a class ("cow") and a confidence (0–1). YOLO ("You Only Look Once") does this in one pass, which makes it fast enough for video.
- **Pre-trained / COCO:** COCO is a public dataset of everyday photos with 80 object classes. A model "pre-trained on COCO" already knows cows, dogs, cars… but has seen few Indian highways, buffaloes or night scenes. That is why it is only our **baseline**: the score every later model must beat.
- **Fine-tuning (M3):** continuing training of the pre-trained model on our own labeled images, so it learns our classes and conditions while keeping what it already knows.
- **ONNX:** a standard file format for trained models. Train in Python once, run the same file in the browser, on Android and on edge boards.
- **Confidence threshold & NMS:** the model proposes thousands of boxes; we keep those above a confidence threshold, then Non-Maximum Suppression removes duplicate boxes on the same object.
- **IoU (Intersection over Union):** how much two boxes overlap (0 = not at all, 1 = identical). Used by NMS and by evaluation to decide if a predicted box "hits" a labeled box.
- **mAP (coming next):** a single accuracy number averaging precision over all recall levels and classes. mAP50 counts a hit at IoU ≥ 0.5; mAP50-95 averages stricter thresholds too. For safety we also watch **recall** (what fraction of real animals we found), because missing a cow is worse than a false box.
- **WebGPU vs WASM:** WebGPU runs the model on the phone's graphics chip (fast); WASM runs it on the CPU (slow, but works everywhere).
