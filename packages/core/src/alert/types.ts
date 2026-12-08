import type { DistanceEstimate } from '../distance';
import type { Detection, ProjectClass } from '../types';
import type { Zone } from '../zones';

/**
 * Alert levels (brief §9):
 * - info: silent icon on screen
 * - caution: short tone
 * - danger: voice message
 */
export type AlertLevel = 'info' | 'caution' | 'danger';

/** A detection enriched with everything the policy needs. */
export interface Hazard {
  detection: Detection;
  distance: DistanceEstimate | null;
  zone: Zone;
}

export interface AlertEvent {
  level: AlertLevel;
  cls: ProjectClass;
  distanceM: number | null;
  zone: Zone;
  timestampMs: number;
  /** Why the policy decided this, for logs and debugging. */
  reason: string;
}

/** Per-frame decision: what to show silently, and which (at most one) alert to play. */
export interface PolicyOutput {
  /** Every hazard with the level it would have on screen. */
  display: { hazard: Hazard; level: AlertLevel }[];
  /** The one alert to play now (tone or voice), or null. */
  alert: AlertEvent | null;
}
