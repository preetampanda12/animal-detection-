import { CLASS_INFO, isAnimal } from '../classes';
import type { ProjectClass } from '../types';
import type { AlertEvent, AlertLevel, Hazard, PolicyOutput } from './types';

/**
 * M1 baseline alert policy — deliberately simple, *no tracking yet*.
 *
 * Without a tracker (M4) we cannot tell if a roadside animal is moving toward
 * the road, so M1 uses position only:
 * - Only animals can trigger sound (vehicles/people are drawn but silent in M1).
 * - Animal on the road (inside corridor) and closer than the speed-based
 *   warning distance → danger (voice). Within 1.5× that distance → caution (tone).
 * - Animal on the shoulder and closer than the warning distance → caution, and
 *   danger for "sudden mover" classes (dog, goat, …) — they can dart in.
 * - Roadside animal → info only (silent icon). This is requirement 2's
 *   "no alert for harmless roadside animals", in its crude M1 form; M4 adds
 *   motion so a roadside animal walking toward the road escalates.
 * - Debounce: a class must be seen in ≥ `minHits` of the last `window` frames
 *   before it can alert (one-frame false detections are common).
 * - Cooldown: the same class at the same level cannot alert again for
 *   `cooldownMs`, and no two sounds within `minGapMs`.
 * - Real per-object hysteresis (an object's state must change clearly before
 *   its level flips) needs stable track IDs, so it comes with the tracker in
 *   M4. In M1 the per-class cooldown is what stops repeated alerts.
 */
export interface BaselinePolicyOptions {
  window: number;
  minHits: number;
  cooldownMs: number;
  minGapMs: number;
  cautionFactor: number;
  /** Ignore detections below this confidence for alerting (still displayed). */
  minAlertScore: number;
}

export const DEFAULT_BASELINE_POLICY: BaselinePolicyOptions = {
  window: 6,
  minHits: 3,
  cooldownMs: 8000,
  minGapMs: 2500,
  cautionFactor: 1.5,
  minAlertScore: 0.35,
};

const LEVEL_RANK: Record<AlertLevel, number> = { info: 0, caution: 1, danger: 2 };

export function levelFor(h: Hazard, requiredDistanceM: number, cautionFactor: number): AlertLevel {
  const cls = h.detection.cls;
  if (!isAnimal(cls)) return 'info';
  // Unknown distance: be cautious but do not shout.
  const d = h.distance?.meters ?? null;
  if (h.zone === 'on_road') {
    if (d === null) return 'caution';
    if (d <= requiredDistanceM) return 'danger';
    if (d <= requiredDistanceM * cautionFactor) return 'caution';
    return 'info';
  }
  if (h.zone === 'shoulder') {
    if (d === null || d > requiredDistanceM) return 'info';
    return CLASS_INFO[cls].suddenMover ? 'danger' : 'caution';
  }
  return 'info';
}

export class BaselineAlertPolicy {
  /** Per class: ring of recent frames' booleans (seen at ≥ caution level). */
  private history = new Map<ProjectClass, boolean[]>();
  private lastAlert = new Map<string, number>();
  private lastAnyAlertMs = -Infinity;

  constructor(private readonly opts: BaselinePolicyOptions = DEFAULT_BASELINE_POLICY) {}

  update(hazards: readonly Hazard[], requiredDistanceM: number, nowMs: number): PolicyOutput {
    const display = hazards.map((hazard) => ({
      hazard,
      level: levelFor(hazard, requiredDistanceM, this.opts.cautionFactor),
    }));

    // Most severe candidate per class this frame (only confident detections).
    const bestPerClass = new Map<ProjectClass, { hazard: Hazard; level: AlertLevel }>();
    for (const d of display) {
      if (d.level === 'info' || d.hazard.detection.score < this.opts.minAlertScore) continue;
      const cls = d.hazard.detection.cls;
      const prev = bestPerClass.get(cls);
      const closer = (d.hazard.distance?.meters ?? Infinity) < (prev?.hazard.distance?.meters ?? Infinity);
      if (!prev || LEVEL_RANK[d.level] > LEVEL_RANK[prev.level] || (d.level === prev.level && closer)) {
        bestPerClass.set(cls, d);
      }
    }

    // Update debounce history for every class we have seen before or now.
    const classes = new Set<ProjectClass>([...this.history.keys(), ...bestPerClass.keys()]);
    for (const cls of classes) {
      const ring = this.history.get(cls) ?? [];
      ring.push(bestPerClass.has(cls));
      if (ring.length > this.opts.window) ring.shift();
      if (ring.every((x) => !x) && ring.length >= this.opts.window) this.history.delete(cls);
      else this.history.set(cls, ring);
    }

    let alert: AlertEvent | null = null;
    if (nowMs - this.lastAnyAlertMs >= this.opts.minGapMs) {
      const ready = [...bestPerClass.entries()]
        .filter(([cls]) => (this.history.get(cls) ?? []).filter(Boolean).length >= this.opts.minHits)
        .filter(([cls, d]) => nowMs - (this.lastAlert.get(`${cls}:${d.level}`) ?? -Infinity) >= this.opts.cooldownMs)
        .sort(([, a], [, b]) => {
          const byLevel = LEVEL_RANK[b.level] - LEVEL_RANK[a.level];
          if (byLevel !== 0) return byLevel;
          return (a.hazard.distance?.meters ?? Infinity) - (b.hazard.distance?.meters ?? Infinity);
        });
      const top = ready[0];
      if (top) {
        const [cls, d] = top;
        alert = {
          level: d.level,
          cls,
          distanceM: d.hazard.distance?.meters ?? null,
          zone: d.hazard.zone,
          timestampMs: nowMs,
          reason: `${cls} ${d.hazard.zone} at ${d.hazard.distance ? Math.round(d.hazard.distance.meters) + 'm' : 'unknown distance'}, required ${Math.round(requiredDistanceM)}m`,
        };
        this.lastAlert.set(`${cls}:${d.level}`, nowMs);
        // A danger alert also covers caution for the same class.
        if (d.level === 'danger') this.lastAlert.set(`${cls}:caution`, nowMs);
        this.lastAnyAlertMs = nowMs;
      }
    }
    return { display, alert };
  }

  reset(): void {
    this.history.clear();
    this.lastAlert.clear();
    this.lastAnyAlertMs = -Infinity;
  }
}
