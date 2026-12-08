import { computeLetterbox, type DetectRequest, type DetectResult, type Detector } from '@road-hazard/core';
import type { Backend, MainToWorker, ModelMeta, WorkerToMain } from '@/lib/workerProtocol';

/** Anything createImageBitmap accepts: <video> for live camera / uploaded file. */
export type WebFrame = HTMLVideoElement | HTMLCanvasElement | ImageBitmap;

export interface OnnxWorkerDetectorOptions {
  modelName: string;
  preferWebGPU?: boolean;
  confThreshold?: number;
  iouThreshold?: number;
}

/**
 * `Detector` adapter for the web: ONNX Runtime Web inside a Web Worker.
 * The main thread only crops/resizes the frame (fast, GPU-backed
 * createImageBitmap) and transfers it; everything else runs in the worker.
 */
export class OnnxWorkerDetector implements Detector<WebFrame> {
  description = 'not loaded';
  backend: Backend | null = null;
  meta: ModelMeta | null = null;
  loadInfo: { loadMs: number; warmupMs: number } | null = null;

  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, { resolve: (r: DetectResult) => void; reject: (e: Error) => void }>();

  constructor(private readonly opts: OnnxWorkerDetectorOptions) {}

  async load(): Promise<void> {
    const base = globalThis.location?.origin ?? '';
    const metaRes = await fetch(`${base}/models/${this.opts.modelName}.json`);
    if (!metaRes.ok) throw new Error(`Model metadata not found (${metaRes.status}). Did you run the export + prepare:web?`);
    const meta = (await metaRes.json()) as ModelMeta;
    this.meta = meta;

    const worker = new Worker(`${base}/workers/detector.js`, { type: 'module' });
    this.worker = worker;
    const ready = new Promise<void>((resolve, reject) => {
      worker.onmessage = (e: MessageEvent<WorkerToMain>) => {
        const msg = e.data;
        if (msg.type === 'ready') {
          this.backend = msg.backend;
          this.loadInfo = { loadMs: msg.loadMs, warmupMs: msg.warmupMs };
          this.description = `${meta.name} (${msg.backend})`;
          worker.onmessage = (ev: MessageEvent<WorkerToMain>) => this.onMessage(ev.data);
          resolve();
        } else if (msg.type === 'error') {
          reject(new Error(msg.message));
        }
      };
      worker.onerror = (e) => reject(new Error(e.message || 'worker failed to start'));
    });
    const init: MainToWorker = {
      type: 'init',
      modelUrl: `${base}/models/${meta.file}`,
      meta,
      ortBaseUrl: `${base}/ort/`,
      preferWebGPU: this.opts.preferWebGPU ?? true,
    };
    worker.postMessage(init);
    await ready;
  }

  private onMessage(msg: WorkerToMain) {
    if (msg.type === 'result') {
      this.pending.get(msg.id)?.resolve({ detections: msg.detections, timings: msg.timings });
      this.pending.delete(msg.id);
    } else if (msg.type === 'error' && msg.id !== undefined) {
      this.pending.get(msg.id)?.reject(new Error(msg.message));
      this.pending.delete(msg.id);
    }
  }

  async detect(req: DetectRequest<WebFrame>): Promise<DetectResult> {
    if (!this.worker || !this.meta) throw new Error('detector not loaded');
    const letterbox = computeLetterbox(req.size, this.meta.inputSize, req.roi);
    const { roi } = letterbox;
    const bitmap = await createImageBitmap(req.frame, roi.x, roi.y, roi.width, roi.height, {
      resizeWidth: letterbox.scaledWidth,
      resizeHeight: letterbox.scaledHeight,
      resizeQuality: 'medium',
    });
    const id = this.nextId++;
    const result = new Promise<DetectResult>((resolve, reject) => this.pending.set(id, { resolve, reject }));
    const msg: MainToWorker = {
      type: 'detect',
      id,
      bitmap,
      letterbox,
      confThreshold: this.opts.confThreshold ?? 0.25,
      iouThreshold: this.opts.iouThreshold ?? 0.45,
    };
    this.worker.postMessage(msg, [bitmap]);
    return result;
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    for (const p of this.pending.values()) p.reject(new Error('detector disposed'));
    this.pending.clear();
  }
}
