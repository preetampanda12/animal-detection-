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

/**
 * Fraction of a box's height that must lie below the dashboard line for the
 * box to count as part of our own vehicle. A real animal very close to the
 * car can be partly hidden by the dashboard, but most of its box is still
 * above the line, so it is kept.
 */
export const OWN_VEHICLE_MIN_FRACTION = 0.6;

/** True if the detection is (mostly) on our own dashboard / bonnet. */
export function isOnOwnVehicle(box: Box, frame: Size, cal: CameraCalibration): boolean {
  if (cal.dashboardY >= 1) return false;
  const lineY = cal.dashboardY * frame.height;
  const h = box[3] - box[1];
  if (h <= 0) return box[1] >= lineY;
  const below = Math.max(0, box[3] - Math.max(box[1], lineY));
  return below / h >= OWN_VEHICLE_MIN_FRACTION;
}
