# Decisions log

Format: decision · options considered · reason. Newest at the bottom.

## D-001 · Monorepo: pnpm workspaces, Expo (SDK 58) app with web target first

- **Options:** (a) Expo Router app targeting web first (brief default); (b) separate Vite/Next.js web app sharing `packages/core`.
- **Decision:** (a), for now.
- **Reason:** One codebase for web (M1–M5) and Android (M6). The one known Expo-web problem — Metro cannot bundle Web Workers — is solved by bundling the inference worker separately with esbuild into `apps/app/public/workers/` (`apps/app/scripts/prepare-web.mjs`). Measured on 2026-12-08: worker + ONNX Runtime Web + WebGPU run fine under Expo web. We switch to (b) only if a real blocker appears (e.g. PWA/service-worker or COOP/COEP headers on the hosting we pick), and we will discuss it first.

## D-002 · Pre/post-processing (letterbox, YOLO decode, NMS) lives in `packages/core`

- **Options:** export the model with built-in NMS (`nms=True`) vs decode + NMS in our own TypeScript.
- **Decision:** our own TypeScript in `packages/core`, model exported without NMS.
- **Reason:** identical behaviour on web, React Native and Phase-2 hardware; unit-tested; lets us do class-aware NMS on *our* classes (bus + truck → `bus_truck` suppress each other) and merge two-scale (near + far crop) detections later. Cost: ~1–3 ms per frame in the worker (measured).

## D-003 · Ultralytics YOLO licence (AGPL-3.0)

- **Options:** (a) use YOLO11 now, decide before release; (b) Apache-2.0 detector from day one (RF-DETR, YOLOX, D-FINE…); (c) buy Ultralytics Enterprise licence.
- **Decision (user, 2026-12-08):** (a).
- **Consequence:** fine for research, internal demos and pitching. **Before any public web launch or Play Store release** we must either buy the Enterprise licence or switch to an Apache-2.0 model. AGPL also covers serving the model over a network (a public PWA counts). Every model's metadata JSON carries a `license` field so this cannot be forgotten.

## D-004 · Baseline model export: YOLO11n, ONNX opset 17, FP32, fixed 1×3×640×640

- **Reason:** smallest YOLO11 (2.6 M parameters, 10.7 MB file) for the first browser test; opset 17 is supported by ONNX Runtime Web; a fixed input shape is simpler and faster in the browser than a dynamic one. FP16 / INT8 variants and 320/416/480 inputs are M3 benchmarks (brief §7).
- **Export check:** PyTorch vs ONNX on the Ultralytics sample images: 8/8 boxes matched at IoU ≥ 0.9 (worst 0.94). In Chrome (WebGPU and WASM) the bus.jpg detections match the Python reference within ~2 px and 0.01 confidence.

## D-005 · M1 voice uses device TTS; pre-recorded clips come next

- **Reason:** no clips are recorded yet. The message builder already produces clip ids (`obj.cow`, `dist.60`, `act.slow_down`, …) so switching to clips is an adapter change. If the phone has no voice for the chosen language, we fall back Odia → Hindi → English and **tell the user on screen** (never read Odia text with a Hindi voice). The Hindi/Odia texts need a native-speaker review before recording.

## D-006 · COCO → project class mapping for the baseline

- COCO `cow`→cow, `sheep`→sheep, `horse`→horse_donkey, `dog`, `elephant`, `person`, `bicycle`/`motorcycle`→two_wheeler, `car`, `bus`/`truck`→bus_truck. Everything else dropped.
- The baseline **cannot** output buffalo, goat, pig, nilgai, camel, auto-rickshaw, tractor. Buffaloes will mostly appear as "cow", goats as "sheep" or be missed. This is the main thing fine-tuning (M3) must fix.

## D-007 · Monocular distance = size-based + ground-plane, fused in log space

- **Reason:** each method fails differently (size: lying/young animals, loose boxes; ground: horizon error, slopes, pitch). Fusing with inverse-variance weights and widening the range when they disagree gives an honest uncertainty range, shown in the UI. Defaults (70° FOV, 1.25 m mount, horizon at 50 %) are guesses until the M4 calibration screen; **distance error is not measured yet**.

## D-008 · Machine constraints: project on E:, no local GPU

- C: had < 1 GB free, so the repo, Python venv, pnpm store (`E:\.pnpm-store`) and temp files live on E:. No NVIDIA GPU → training (M3) runs on Google Colab or a rented GPU.

## D-009 · M1 alert policy is position-only (no tracker)

- Only animals make sound in M1. Roadside animals are silent (requirement 2, crude form). On-road animal within the speed-based warning distance → voice; within 1.5× → tone. Debounce 3 of 6 frames, per-class 8 s cooldown, ≥ 2.5 s between any two sounds. The tracker, motion toward the road and proper hysteresis come in M4.

## D-010 · Baseline evaluation method

- **Data:** test splits of two CC BY 4.0 Indian-road datasets (Indian Roads Detection v4, indian road obstacles v6). They are interim: their splits are random per image, so they cannot become our locked test set once we train on the same datasets (M2 builds a video-level split).
- **Evaluation classes:** each dataset config (`ml/configs/datasets/*.yaml`) maps dataset labels and model classes onto common classes (e.g. both datasets use one "cattle" class, so cow + buffalo predictions both count as cattle). Unmappable objects (ambulance, cart, crane, cat, ambiguous "rickshaw") are *ignore regions*: predictions on them count as neither right nor wrong.
- **Headline safety metric:** "any animal" recall at the app's own threshold (conf ≥ 0.25), because the app alerts on any animal regardless of species. Every recall is reported with a Wilson 95 % confidence interval so small samples are not over-read.
- **Same pipeline as the app:** `ml/common/yolo_onnx.py` mirrors `packages/core` pre/post-processing (parity test vs Ultralytics in `ml/tests`). Metric code cross-checked against Ultralytics `val` (identical AP for cattle, dog, person).

## D-011 · Dashboard line is a per-mount calibration, off by default

- **Problem:** the M1 error analysis found a dashboard idol detected as "dog" in 6 of the top 12 false animal boxes; in the app it sits inside the driving corridor → repeated false alerts.
- **Options:** (a) fixed default dashboard line; (b) per-mount calibrated line, off by default; (c) tracker rule "fixed in the image while the car moves = part of the car" (M4).
- **Decision:** (b) now, (c) in M4. A validation-chosen default of 0.80 hid two real cows on the test set (camera tilted up, no dashboard visible). Missing an animal is worse than a false alert, so no fixed default. Numbers: [baseline_eval.md](baseline_eval.md#follow-up-dashboard-line-own-vehicle-filter-2026-12-08).
