/// <reference lib="webworker" />
/**
 * Inference Web Worker. Runs the ONNX model off the main thread so the UI and
 * video never freeze (brief §3). Bundled separately by esbuild
 * (scripts/prepare-web.mjs) into public/workers/detector.js because Metro does
 * not bundle Web Workers.
 *
 * Flow per frame: ImageBitmap (already cropped + resized on the main thread)
 * → draw into a grey 640×640 canvas (letterbox) → RGBA → float CHW tensor
 * → ONNX Runtime → decode + NMS (packages/core, same code as every platform).
 */
import * as ort from 'onnxruntime-web/webgpu';
import {
  COCO_TO_PROJECT,
  LETTERBOX_PAD_VALUE,
  PROJECT_IDENTITY_MAP,
  buildClassRemap,
  decodeYoloOutput,
  rgbaToFloat32CHW,
  type ProjectClass,
} from '@road-hazard/core';
import type { Backend, MainToWorker, ModelMeta, WorkerToMain } from '../src/lib/workerProtocol';

declare const self: DedicatedWorkerGlobalScope;

let session: ort.InferenceSession | null = null;
let meta: ModelMeta | null = null;
let remap: (ProjectClass | undefined)[] = [];
let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;
let inputBuf: Float32Array | null = null;

const post = (msg: WorkerToMain) => self.postMessage(msg);

async function createSession(modelUrl: string, preferWebGPU: boolean): Promise<Backend> {
  const hasWebGPU = typeof (self.navigator as WorkerNavigator & { gpu?: unknown }).gpu !== 'undefined';
  const order: Backend[] = preferWebGPU && hasWebGPU ? ['webgpu', 'wasm'] : ['wasm'];
  let lastErr: unknown;
  for (const ep of order) {
    try {
      session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: [ep],
        graphOptimizationLevel: 'all',
      });
      return ep;
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

async function init(msg: Extract<MainToWorker, { type: 'init' }>) {
  const t0 = performance.now();
  ort.env.wasm.wasmPaths = msg.ortBaseUrl;
  // Threads need cross-origin isolation (COOP/COEP headers); without it ORT falls back to 1 thread.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, self.navigator.hardwareConcurrency || 2) : 1;
  meta = msg.meta;
  remap = buildClassRemap(meta.classes, meta.classSet === 'coco80' ? COCO_TO_PROJECT : PROJECT_IDENTITY_MAP);
  const backend = await createSession(msg.modelUrl, msg.preferWebGPU);
  const loadMs = performance.now() - t0;

  const s = meta.inputSize;
  canvas = new OffscreenCanvas(s, s);
  ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('OffscreenCanvas 2D context not available');
  inputBuf = new Float32Array(3 * s * s);

  // Warm-up run: the first inference compiles GPU shaders and is much slower.
  const t1 = performance.now();
  await runModel(inputBuf);
  post({ type: 'ready', backend, loadMs, warmupMs: performance.now() - t1 });
}

async function runModel(data: Float32Array): Promise<{ output: Float32Array; dims: readonly number[] }> {
  if (!session || !meta) throw new Error('model not loaded');
  const s = meta.inputSize;
  const feeds = { [session.inputNames[0]!]: new ort.Tensor('float32', data, [1, 3, s, s]) };
  const results = await session.run(feeds);
  const out = results[session.outputNames[0]!]!;
  const output = (await out.getData()) as Float32Array;
  const dims = out.dims;
  out.dispose();
  return { output, dims };
}

async function detect(msg: Extract<MainToWorker, { type: 'detect' }>) {
  if (!ctx || !meta || !inputBuf) throw new Error('worker not initialised');
  const s = meta.inputSize;
  const lb = msg.letterbox;
  const t0 = performance.now();
  const pad = LETTERBOX_PAD_VALUE;
  ctx.fillStyle = `rgb(${pad},${pad},${pad})`;
  ctx.fillRect(0, 0, s, s);
  ctx.drawImage(msg.bitmap, lb.padX, lb.padY, lb.scaledWidth, lb.scaledHeight);
  msg.bitmap.close();
  const rgba = ctx.getImageData(0, 0, s, s).data;
  rgbaToFloat32CHW(rgba, s, s, inputBuf);
  const t1 = performance.now();

  const { output, dims } = await runModel(inputBuf);
  const t2 = performance.now();

  const numClasses = (dims[1] ?? 0) - 4;
  const numAnchors = dims[2] ?? 0;
  const detections = decodeYoloOutput(output, {
    numClasses,
    numAnchors,
    classRemap: remap,
    modelClassNames: meta.classes,
    letterbox: lb,
    confThreshold: msg.confThreshold,
    iouThreshold: msg.iouThreshold,
  });
  const t3 = performance.now();
  post({ type: 'result', id: msg.id, detections, timings: { preMs: t1 - t0, inferMs: t2 - t1, postMs: t3 - t2 } });
}

self.onmessage = (e: MessageEvent<MainToWorker>) => {
  const msg = e.data;
  const run = msg.type === 'init' ? init(msg) : detect(msg);
  run.catch((err: unknown) =>
    post({ type: 'error', id: msg.type === 'detect' ? msg.id : undefined, message: err instanceof Error ? err.message : String(err) }),
  );
};
