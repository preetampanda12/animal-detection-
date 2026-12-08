import type { CameraCalibration } from './camera';
import { bottomCenter, pointInPolygon, toPixels } from './geometry';
import type { Box, Point, Size } from './types';

/**
 * Where is an object relative to our driving corridor (brief §8)?
 * - on_road: its ground contact point is inside the corridor trapezoid
 * - shoulder: just outside, within `shoulderMargin`
 * - roadside: further out
 *
 * M1 uses a fixed trapezoid; M4 replaces it with the calibrated one and later a
 * road-segmentation mask.
 */
export type Zone = 'on_road' | 'shoulder' | 'roadside';

export function corridorPolygon(frame: Size, cal: CameraCalibration, expand = 0): Point[] {
  const [bl, br, tr, tl] = cal.corridor.map((p) => toPixels(p, frame)) as [Point, Point, Point, Point];
  if (expand === 0) return [bl, br, tr, tl];
  const bw = (br.x - bl.x) * expand;
  const tw = (tr.x - tl.x) * expand;
  return [
    { x: bl.x - bw, y: bl.y },
    { x: br.x + bw, y: br.y },
    { x: tr.x + tw, y: tr.y },
    { x: tl.x - tw, y: tl.y },
  ];
}

export function classifyZone(box: Box, frame: Size, cal: CameraCalibration): Zone {
  const feet = bottomCenter(box);
  // Treat boxes reaching below the frame as being at the bottom edge.
  const p = { x: feet.x, y: Math.min(feet.y, frame.height - 0.5) };
  if (pointInPolygon(p, corridorPolygon(frame, cal))) return 'on_road';
  if (pointInPolygon(p, corridorPolygon(frame, cal, cal.shoulderMargin))) return 'shoulder';
  return 'roadside';
}
