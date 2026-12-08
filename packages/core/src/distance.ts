import { focalLengthPx, type CameraCalibration } from './camera';
import { CLASS_INFO } from './classes';
import { boxHeight } from './geometry';
import type { Detection, Size } from './types';

/**
 * Monocular (single camera) distance estimation — rough by nature.
 *
 * Two independent methods:
 *
 * 1. Size-based: an object of real height H that appears h pixels tall is at
 *    distance d = f · H / h (similar triangles, pinhole camera). Error comes from
 *    not knowing the exact animal height (calf vs adult, lying down) and from
 *    loose boxes. A lying cow looks short → estimate says "too far" (unsafe side).
 *
 * 2. Ground-plane: on a flat road, the lower an object's feet appear below the
 *    horizon, the closer it is: d = f · cameraHeight / (yFeet − yHorizon).
 *    Independent of object size, but very sensitive to the horizon row, road
 *    slope and vehicle pitch at long range (at 100 m the feet are only ~15 px
 *    below the horizon in 1080p, so a few pixels of error is a big % error).
 *
 * Each method gives a range [low, high]. We combine them in log space weighted
 * by how tight each range is (inverse-variance weighting): the more certain
 * method counts more. Log space because these errors are multiplicative
 * ("±20 %"), not additive ("±5 m").
 */
export interface DistanceEstimate {
  /** Best guess, metres. */
  meters: number;
  /** Plausible range (≈ 95 %), metres. */
  low: number;
  high: number;
  /** Which methods contributed. */
  method: 'size' | 'ground' | 'fused';
}

interface LogEstimate {
  mu: number; // log metres
  sigma: number; // log-space std dev
}

const MIN_BOX_PX = 2;
const MAX_DISTANCE_M = 500;

function rangeToLog(low: number, high: number): LogEstimate {
  const lo = Math.log(Math.max(low, 0.1));
  const hi = Math.log(Math.max(high, low, 0.1));
  // Treat [low, high] as ±2σ.
  return { mu: (lo + hi) / 2, sigma: Math.max((hi - lo) / 4, 0.02) };
}

export function sizeBasedRange(det: Detection, frame: Size, cal: CameraCalibration): [number, number] | null {
  const h = boxHeight(det.box);
  if (h < MIN_BOX_PX) return null;
  const f = focalLengthPx(frame, cal.horizontalFovDeg);
  const [hMin, hMax] = CLASS_INFO[det.cls].heightRangeM;
  // ±1 px of box error on top of the height uncertainty.
  return [(f * hMin) / (h + 1), (f * hMax) / Math.max(h - 1, 1)];
}

export function groundPlaneRange(det: Detection, frame: Size, cal: CameraCalibration): [number, number] | null {
  const f = focalLengthPx(frame, cal.horizontalFovDeg);
  const yHorizon = cal.horizonY * frame.height;
  const dy = cal.horizonUncertainty * frame.height + 1; // +1 px box-edge error
  const below = det.box[3] - yHorizon;
  // If the feet are at (or above) the horizon within the uncertainty, this method says nothing useful.
  if (below - dy <= 0) return null;
  // Feet touching the frame's bottom edge are probably cut off: object is closer than it looks; skip.
  if (det.box[3] >= frame.height - 1) return null;
  const low = (f * cal.mountHeightM) / (below + dy);
  const high = (f * cal.mountHeightM) / (below - dy);
  return [low, Math.min(high, MAX_DISTANCE_M)];
}

export function estimateDistance(det: Detection, frame: Size, cal: CameraCalibration): DistanceEstimate | null {
  const size = sizeBasedRange(det, frame, cal);
  const ground = groundPlaneRange(det, frame, cal);
  const parts: LogEstimate[] = [];
  if (size) parts.push(rangeToLog(size[0], size[1]));
  if (ground) parts.push(rangeToLog(ground[0], ground[1]));
  if (parts.length === 0) return null;

  let wSum = 0;
  let muSum = 0;
  for (const p of parts) {
    const w = 1 / (p.sigma * p.sigma);
    wSum += w;
    muSum += w * p.mu;
  }
  const mu = muSum / wSum;
  let sigma = Math.sqrt(1 / wSum);
  // If the two methods disagree, do not pretend to be sure: widen the range to cover both.
  if (parts.length === 2) sigma = Math.max(sigma, Math.abs(parts[0]!.mu - parts[1]!.mu) / 2);
  const clamp = (m: number) => Math.min(Math.max(m, 0.5), MAX_DISTANCE_M);
  return {
    meters: clamp(Math.exp(mu)),
    low: clamp(Math.exp(mu - 2 * sigma)),
    high: clamp(Math.exp(mu + 2 * sigma)),
    method: size && ground ? 'fused' : size ? 'size' : 'ground',
  };
}
