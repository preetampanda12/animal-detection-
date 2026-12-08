import { iou } from './geometry';
import { unletterboxX, unletterboxY, type LetterboxParams } from './preprocess';
import type { Box, Detection, ProjectClass } from './types';

/**
 * Decoding raw YOLO (v8 / 11, exported without built-in NMS) output.
 *
 * The model outputs a tensor of shape [1, 4 + numClasses, numAnchors], e.g.
 * [1, 84, 8400] for COCO at 640 px. For each of the 8400 candidate positions
 * ("anchors") it gives a box (centre x, centre y, width, height in model-input
 * pixels) and one score per class. Almost all candidates are junk or duplicates,
 * so we (1) keep those above a confidence threshold, then (2) run
 * Non-Maximum Suppression (NMS): when several boxes overlap heavily (IoU above a
 * threshold) and predict the same class, keep only the highest-scoring one.
 */
export interface DecodeOptions {
  numClasses: number;
  numAnchors: number;
  /** Model class index → our class, or undefined to drop that class. */
  classRemap: readonly (ProjectClass | undefined)[];
  /** Model class names, used only to fill `Detection.sourceLabel`. */
  modelClassNames: readonly string[];
  letterbox: LetterboxParams;
  /** Minimum confidence for a candidate. Global default, see `perClassConf`. */
  confThreshold: number;
  /** Optional per-project-class threshold overriding `confThreshold` (chosen on the validation set, never test). */
  perClassConf?: Partial<Record<ProjectClass, number>>;
  /** IoU above which two same-class boxes are treated as duplicates. */
  iouThreshold: number;
  /** Safety cap on output size. */
  maxDetections?: number;
}

interface Candidate {
  box: Box;
  score: number;
  modelClass: number;
  cls: ProjectClass;
}

export function decodeYoloOutput(data: Float32Array, opts: DecodeOptions): Detection[] {
  const { numClasses: nc, numAnchors: n, classRemap, letterbox } = opts;
  if (data.length < (4 + nc) * n) {
    throw new Error(`decodeYoloOutput: expected at least ${(4 + nc) * n} values, got ${data.length}`);
  }
  const minConf = Math.min(opts.confThreshold, ...Object.values(opts.perClassConf ?? {}));
  const candidates: Candidate[] = [];

  for (let a = 0; a < n; a++) {
    // Best class among the ones we care about.
    let bestScore = -1;
    let bestClass = -1;
    for (let c = 0; c < nc; c++) {
      if (classRemap[c] === undefined) continue;
      const s = data[(4 + c) * n + a]!;
      if (s > bestScore) {
        bestScore = s;
        bestClass = c;
      }
    }
    if (bestClass < 0 || bestScore < minConf) continue;
    const cls = classRemap[bestClass]!;
    const threshold = opts.perClassConf?.[cls] ?? opts.confThreshold;
    if (bestScore < threshold) continue;

    const cx = data[a]!;
    const cy = data[n + a]!;
    const w = data[2 * n + a]!;
    const h = data[3 * n + a]!;
    const box: Box = [
      unletterboxX(cx - w / 2, letterbox),
      unletterboxY(cy - h / 2, letterbox),
      unletterboxX(cx + w / 2, letterbox),
      unletterboxY(cy + h / 2, letterbox),
    ];
    candidates.push({ box, score: bestScore, modelClass: bestClass, cls });
  }

  const kept = nms(candidates, opts.iouThreshold, (c) => c.cls);
  const max = opts.maxDetections ?? 300;
  return kept.slice(0, max).map((c) => ({
    box: c.box,
    cls: c.cls,
    score: c.score,
    sourceLabel: opts.modelClassNames[c.modelClass] ?? String(c.modelClass),
  }));
}

/**
 * Class-aware greedy NMS. Items of different `groupKey` never suppress each
 * other. We group by *project* class, so "bus" and "truck" (both → bus_truck)
 * do suppress each other, avoiding two boxes on one vehicle.
 */
export function nms<T extends { box: Box; score: number }>(
  items: readonly T[],
  iouThreshold: number,
  groupKey: (item: T) => string = () => '',
): T[] {
  const sorted = [...items].sort((a, b) => b.score - a.score);
  const kept: T[] = [];
  const removed = new Uint8Array(sorted.length);
  for (let i = 0; i < sorted.length; i++) {
    if (removed[i]) continue;
    const a = sorted[i]!;
    kept.push(a);
    const ka = groupKey(a);
    for (let j = i + 1; j < sorted.length; j++) {
      if (removed[j]) continue;
      const b = sorted[j]!;
      if (groupKey(b) === ka && iou(a.box, b.box) > iouThreshold) removed[j] = 1;
    }
  }
  return kept;
}

/**
 * Merge detections coming from several passes (e.g. full frame + far-range
 * crop) into one list, removing duplicates with NMS. Used from M3 on.
 */
export function mergeDetections(lists: readonly (readonly Detection[])[], iouThreshold = 0.5): Detection[] {
  return nms(lists.flat(), iouThreshold, (d) => d.cls);
}
