import type { Detection, LetterboxParams } from '@road-hazard/core';

/** Metadata written next to every exported .onnx by ml/export/*.py */
export interface ModelMeta {
  name: string;
  file: string;
  classes: string[];
  classSet: 'coco80' | 'project16';
  inputSize: number;
  input: { name: string; shape: (number | string)[] };
  output: { name: string; shape: (number | string)[] };
  precision: string;
  sha256: string;
  bytes: number;
  source: string;
  license: string;
}

export type Backend = 'webgpu' | 'wasm';

export type MainToWorker =
  | { type: 'init'; modelUrl: string; meta: ModelMeta; ortBaseUrl: string; preferWebGPU: boolean }
  | {
      type: 'detect';
      id: number;
      /** Already cropped to the ROI and resized to (scaledWidth × scaledHeight). */
      bitmap: ImageBitmap;
      letterbox: LetterboxParams;
      confThreshold: number;
      iouThreshold: number;
    };

export type WorkerToMain =
  | { type: 'ready'; backend: Backend; loadMs: number; warmupMs: number }
  | { type: 'result'; id: number; detections: Detection[]; timings: { preMs: number; inferMs: number; postMs: number } }
  | { type: 'error'; id?: number; message: string };
