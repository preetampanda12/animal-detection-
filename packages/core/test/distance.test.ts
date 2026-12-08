import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CALIBRATION,
  DEFAULT_WARNING_PARAMS,
  SpeedSmoother,
  estimateDistance,
  focalLengthPx,
  groundPlaneRange,
  kmhToMps,
  requiredWarningDistance,
  sizeBasedRange,
  type CameraCalibration,
  type Detection,
} from '../src';

const FRAME = { width: 1920, height: 1080 };
const CAL: CameraCalibration = { ...DEFAULT_CALIBRATION, horizontalFovDeg: 70, mountHeightM: 1.25, horizonY: 0.5 };
const f = focalLengthPx(FRAME, 70);

/** Place a cow of real height `hM` at distance `dM` directly ahead, on flat ground. */
function cowAt(dM: number, hM = 1.4): Detection {
  const yHorizon = CAL.horizonY * FRAME.height;
  const yFeet = yHorizon + (f * CAL.mountHeightM) / dM;
  const hPx = (f * hM) / dM;
  return { box: [950, yFeet - hPx, 970, yFeet], cls: 'cow', score: 0.9, sourceLabel: 'cow' };
}

describe('camera', () => {
  it('focal length for 1920 px wide, 70° FOV ≈ 1371 px', () => {
    expect(f).toBeCloseTo(1371, 0);
  });
});

describe('distance', () => {
  it.each([10, 20, 40, 60, 80, 100])('recovers a synthetic cow at %i m within its range', (d) => {
    const est = estimateDistance(cowAt(d), FRAME, CAL)!;
    expect(est.method).toBe('fused');
    expect(est.low).toBeLessThanOrEqual(d);
    expect(est.high).toBeGreaterThanOrEqual(d);
    expect(Math.abs(est.meters - d) / d).toBeLessThan(0.1);
  });

  it('a lying cow (half height) makes size-based say "too far"; fused range still contains the truth', () => {
    const det = cowAt(40, 0.7);
    const [, sizeHigh] = sizeBasedRange(det, FRAME, CAL)!;
    const [sizeLow] = sizeBasedRange(det, FRAME, CAL)!;
    expect(sizeLow).toBeGreaterThan(40); // size method alone is wrong (unsafe side)
    expect(sizeHigh).toBeGreaterThan(sizeLow);
    const est = estimateDistance(det, FRAME, CAL)!;
    expect(est.low).toBeLessThanOrEqual(40);
  });

  it('ground-plane gives nothing for objects at/above the horizon or cut off at the bottom', () => {
    const above: Detection = { box: [900, 400, 950, 540], cls: 'cow', score: 0.9, sourceLabel: 'cow' };
    expect(groundPlaneRange(above, FRAME, CAL)).toBeNull();
    const cut: Detection = { box: [900, 700, 1200, 1080], cls: 'cow', score: 0.9, sourceLabel: 'cow' };
    expect(groundPlaneRange(cut, FRAME, CAL)).toBeNull();
    expect(estimateDistance(cut, FRAME, CAL)?.method).toBe('size');
  });

  it('range widens with distance (far objects are less certain)', () => {
    const near = estimateDistance(cowAt(20), FRAME, CAL)!;
    const far = estimateDistance(cowAt(100), FRAME, CAL)!;
    expect((far.high - far.low) / 100).toBeGreaterThan((near.high - near.low) / 20);
  });
});

describe('warning distance', () => {
  it('matches the brief formula at 80 km/h', () => {
    const v = kmhToMps(80);
    const w = requiredWarningDistance(v);
    const expected = v * (1.5 + 0.3 + 1.5) + (v * v) / (2 * 0.7 * 9.81);
    expect(w.totalM).toBeCloseTo(expected, 6);
    expect(w.totalM).toBeCloseTo(109.3, 1);
  });

  it('reaction + braking only (brief §1 sanity: ≈70 m at 80 km/h, ≈100 m at 100 km/h)', () => {
    const p = { ...DEFAULT_WARNING_PARAMS, systemLatencyS: 0, alertDurationS: 0 };
    expect(requiredWarningDistance(kmhToMps(80), p).totalM).toBeCloseTo(69.3, 1);
    expect(requiredWarningDistance(kmhToMps(100), p).totalM).toBeCloseTo(97.8, 1);
  });

  it('wet road needs more distance; zero speed gives the floor', () => {
    const v = kmhToMps(80);
    expect(requiredWarningDistance(v, { ...DEFAULT_WARNING_PARAMS, friction: 0.4 }).totalM).toBeGreaterThan(
      requiredWarningDistance(v).totalM,
    );
    expect(requiredWarningDistance(0).totalM).toBe(DEFAULT_WARNING_PARAMS.minDistanceM);
  });
});

describe('SpeedSmoother', () => {
  it('smooths, ignores invalid readings, and falls back when stale', () => {
    const s = new SpeedSmoother({ alpha: 0.5, staleAfterMs: 3000, fallbackSpeedMps: 16 });
    expect(s.get(0)).toEqual({ speedMps: 16, source: 'assumed' });
    s.push({ speedMps: 20, timestampMs: 0 });
    s.push({ speedMps: 10, timestampMs: 1000 });
    s.push({ speedMps: null, timestampMs: 1500 });
    s.push({ speedMps: -5, timestampMs: 1600 });
    expect(s.get(1500)).toEqual({ speedMps: 15, source: 'gps' });
    expect(s.get(5000).source).toBe('assumed');
  });
});
