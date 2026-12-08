# Road Hazard Alert — Phase 1

Phone-on-dashboard app that detects animals and vehicles on Indian roads, estimates distance, and warns the driver by voice (Hindi, Odia, English).

> **Assistive warning system only.** It never controls the vehicle and can miss hazards.

Current milestone: **M1 — baseline web demo** (see [docs/m1_status.md](docs/m1_status.md)).

## Layout

```
ml/              Python: export, (later) data, training, evaluation
  configs/       versioned YAML configs
  export/        ONNX export + export verification
  common/        shared Python helpers (class map)
  tests/         pytest
packages/core/   pure TypeScript: decode/NMS, distance, warning distance, zones, alert policy, voice text
apps/app/        Expo (React Native) app, web target first
  worker/        inference Web Worker (bundled by esbuild)
  src/adapters/  platform adapters (camera, detector, GPS, audio) — *.web.ts now, *.native.ts in M6
docs/            decisions, data sources, experiments, status
```

## Prerequisites

- Node 22+, pnpm 12, Python 3.11
- Keep the repo on a drive with ≥ 10 GB free (PyTorch, node_modules, later datasets).

## Setup

```powershell
pnpm install
```

```powershell
py -3.11 -m venv ml/.venv
```

```powershell
ml/.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```powershell
ml/.venv/Scripts/python -m pip install -r ml/requirements.txt
```

## Export the baseline model

Downloads `yolo11n.pt` (AGPL-3.0, see [docs/decisions.md](docs/decisions.md) D-003), exports ONNX to `ml/artifacts/models/` and verifies it against PyTorch:

```powershell
ml/.venv/Scripts/python ml/export/export_baseline.py --config ml/configs/baseline_yolo11n_coco.yaml
```

## Run the web app

```powershell
pnpm web
```

Open http://localhost:8081 in Chrome. "Demo with a dashcam video" works on the laptop. The live camera and GPS need **HTTPS** when opened on a phone (localhost is the only exception).

## Tests

```powershell
pnpm test
```

```powershell
pnpm typecheck
```

```powershell
ml/.venv/Scripts/python -m pytest ml/tests
```
