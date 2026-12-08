/**
 * Shared types for the road-hazard core.
 *
 * Conventions used everywhere in this package:
 * - Image coordinates are in pixels of the ORIGINAL camera frame, origin top-left,
 *   x to the right, y downwards.
 * - Boxes are axis-aligned `[x1, y1, x2, y2]` (top-left and bottom-right corners).
 * - Distances are in metres, speeds in metres/second, times in seconds unless a
 *   name says otherwise (e.g. `timestampMs`).
 */

export type Box = readonly [x1: number, y1: number, x2: number, y2: number];

/** Our product classes (brief §4). Order matters: it is the class index of our own models. */
export const PROJECT_CLASSES = [
  'cow',
  'buffalo',
  'dog',
  'goat',
  'sheep',
  'pig',
  'horse_donkey',
  'deer_nilgai',
  'elephant',
  'camel',
  'person',
  'two_wheeler',
  'auto_rickshaw',
  'car',
  'bus_truck',
  'tractor',
] as const;

export type ProjectClass = (typeof PROJECT_CLASSES)[number];

export type ClassGroup = 'animal' | 'road_user';

/** One detected object in one frame. */
export interface Detection {
  box: Box;
  /** Our product class (after remapping from the model's own classes). */
  cls: ProjectClass;
  /** Model confidence 0..1. */
  score: number;
  /** The model's raw class name before remapping, kept for debugging/eval. */
  sourceLabel: string;
}

/** Size of an image in pixels. */
export interface Size {
  width: number;
  height: number;
}

/** A rectangle in pixels: used for regions of interest (e.g. far-range crop). */
export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** A point in pixels. */
export interface Point {
  x: number;
  y: number;
}

/** A point in normalised image coordinates (0..1 of width/height). */
export interface NormPoint {
  x: number;
  y: number;
}
