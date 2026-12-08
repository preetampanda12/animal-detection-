import type { Box, NormPoint, Point, Size } from './types';

export function boxWidth(b: Box): number {
  return Math.max(0, b[2] - b[0]);
}

export function boxHeight(b: Box): number {
  return Math.max(0, b[3] - b[1]);
}

export function boxArea(b: Box): number {
  return boxWidth(b) * boxHeight(b);
}

/** Bottom-centre of a box: where the object touches the ground (if fully visible). */
export function bottomCenter(b: Box): Point {
  return { x: (b[0] + b[2]) / 2, y: b[3] };
}

/**
 * Intersection-over-Union: overlap area divided by combined area, 0..1.
 * 1 means the boxes are identical, 0 means they do not touch. It is the
 * standard way to say "these two boxes are the same object".
 */
export function iou(a: Box, b: Box): number {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter === 0) return 0;
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 0 ? inter / union : 0;
}

export function clampBox(b: Box, size: Size): Box {
  return [
    Math.min(Math.max(b[0], 0), size.width),
    Math.min(Math.max(b[1], 0), size.height),
    Math.min(Math.max(b[2], 0), size.width),
    Math.min(Math.max(b[3], 0), size.height),
  ];
}

export function toPixels(p: NormPoint, size: Size): Point {
  return { x: p.x * size.width, y: p.y * size.height };
}

/** Ray-casting point-in-polygon test. Polygon vertices in order (any winding). */
export function pointInPolygon(p: Point, polygon: readonly Point[]): boolean {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i]!;
    const b = polygon[j]!;
    const crosses = a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x;
    if (crosses) inside = !inside;
  }
  return inside;
}
