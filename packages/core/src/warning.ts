/**
 * Speed-based warning distance (brief §1 and §8).
 *
 * How far ahead must a hazard be noticed so the driver can still stop?
 *
 *   required = v · (reactionTime + systemLatency + alertDuration)   ← distance covered before braking starts
 *            + v² / (2 · μ · g)                                     ← braking distance
 *
 * v = vehicle speed (m/s), μ = tyre–road friction (≈0.7 dry asphalt, ≈0.4 wet),
 * g = 9.81 m/s². `systemLatency` is camera → detection → decision time and should
 * be the *measured* value from the app, not a guess.
 */
export interface WarningParams {
  reactionTimeS: number;
  systemLatencyS: number;
  alertDurationS: number;
  friction: number;
  /** Never use a smaller distance than this (slow traffic, parking). */
  minDistanceM: number;
}

export const G = 9.81;

export const DEFAULT_WARNING_PARAMS: WarningParams = {
  reactionTimeS: 1.5,
  systemLatencyS: 0.3,
  alertDurationS: 1.5,
  friction: 0.7,
  minDistanceM: 10,
};

/** Wet-road friction option (brief §8: "a lower μ option for wet roads"). */
export const WET_ROAD_FRICTION = 0.4;

export interface WarningDistance {
  totalM: number;
  /** Distance travelled before the brakes are applied. */
  beforeBrakingM: number;
  brakingM: number;
}

export function requiredWarningDistance(speedMps: number, p: WarningParams = DEFAULT_WARNING_PARAMS): WarningDistance {
  if (!(p.friction > 0)) throw new Error('requiredWarningDistance: friction must be > 0');
  const v = Math.max(0, Number.isFinite(speedMps) ? speedMps : 0);
  const beforeBrakingM = v * (p.reactionTimeS + p.systemLatencyS + p.alertDurationS);
  const brakingM = (v * v) / (2 * p.friction * G);
  return { totalM: Math.max(p.minDistanceM, beforeBrakingM + brakingM), beforeBrakingM, brakingM };
}

export const kmhToMps = (kmh: number): number => kmh / 3.6;
export const mpsToKmh = (mps: number): number => mps * 3.6;
