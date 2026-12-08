import type { Rect, Size } from './types';

/**
 * Letterboxing: YOLO models take a fixed square input (e.g. 640×640). To fit a
 * 16:9 camera frame without stretching it (stretching distorts shapes and hurts
 * accuracy), we scale it down keeping the aspect ratio and fill the empty
 * borders with grey. `LetterboxParams` remembers that scale + padding so that
 * the model's boxes can be mapped back to original-frame pixels.
 *
 * `roi` lets us feed only part of the frame (e.g. a full-resolution crop of the
 * far road near the horizon, brief §7). By default it is the whole frame.
 */
export interface LetterboxParams {
  /** Model input size (square), e.g. 640. */
  inputSize: number;
  /** Region of the original frame that is fed to the model. */
  roi: Rect;
  /** Scale from ROI pixels to model-input pixels. */
  scale: number;
  /** Size of the scaled ROI inside the model input. */
  scaledWidth: number;
  scaledHeight: number;
  /** Grey padding on the left/top of the model input. */
  padX: number;
  padY: number;
}

export function computeLetterbox(frame: Size, inputSize: number, roi?: Rect): LetterboxParams {
  const r: Rect = roi ?? { x: 0, y: 0, width: frame.width, height: frame.height };
  if (r.width <= 0 || r.height <= 0) throw new Error('computeLetterbox: empty region');
  const scale = Math.min(inputSize / r.width, inputSize / r.height);
  const scaledWidth = Math.round(r.width * scale);
  const scaledHeight = Math.round(r.height * scale);
  return {
    inputSize,
    roi: r,
    scale,
    scaledWidth,
    scaledHeight,
    padX: Math.floor((inputSize - scaledWidth) / 2),
    padY: Math.floor((inputSize - scaledHeight) / 2),
  };
}

/** Map a point in model-input pixels back to original-frame pixels. */
export function unletterboxX(x: number, p: LetterboxParams): number {
  return (x - p.padX) / p.scale + p.roi.x;
}

export function unletterboxY(y: number, p: LetterboxParams): number {
  return (y - p.padY) / p.scale + p.roi.y;
}

/** The grey value (114/255) Ultralytics uses for letterbox padding. */
export const LETTERBOX_PAD_VALUE = 114;

/**
 * Convert RGBA pixels (as returned by canvas `getImageData`, row-major,
 * 4 bytes per pixel) into the model's input tensor layout: Float32, channels
 * first (all R values, then all G, then all B), values scaled to 0..1.
 * "CHW" = Channels, Height, Width — the layout PyTorch-trained models expect.
 */
export function rgbaToFloat32CHW(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number, out?: Float32Array): Float32Array {
  const n = width * height;
  if (rgba.length < n * 4) throw new Error('rgbaToFloat32CHW: buffer too small');
  const t = out ?? new Float32Array(3 * n);
  if (t.length < 3 * n) throw new Error('rgbaToFloat32CHW: output too small');
  const inv = 1 / 255;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    t[i] = rgba[j]! * inv;
    t[n + i] = rgba[j + 1]! * inv;
    t[2 * n + i] = rgba[j + 2]! * inv;
  }
  return t;
}
