import { describe, expect, it } from 'vitest';
import {
  BaselineAlertPolicy,
  DEFAULT_BASELINE_POLICY,
  DEFAULT_CALIBRATION,
  DEFAULT_WARNING_PARAMS,
  allClipIds,
  buildHazardMessage,
  classifyZone,
  distanceBucket,
  focalLengthPx,
  isOnOwnVehicle,
  kmhToMps,
  messageText,
  processFrame,
  type Detection,
  type ProjectClass,
} from '../src';

const FRAME = { width: 1920, height: 1080 };
const CAL = DEFAULT_CALIBRATION;
const f = focalLengthPx(FRAME, CAL.horizontalFovDeg);

/** Object of class `cls` at distance d, horizontally at normalised x of the frame. */
function objAt(cls: ProjectClass, dM: number, xNorm = 0.5, hM = 1.4): Detection {
  const yFeet = CAL.horizonY * FRAME.height + (f * CAL.mountHeightM) / dM;
  const hPx = (f * hM) / dM;
  const cx = xNorm * FRAME.width;
  return { box: [cx - 10, yFeet - hPx, cx + 10, yFeet], cls, score: 0.8, sourceLabel: cls };
}

const ctx = (nowMs: number, kmh = 80) => ({
  frame: FRAME,
  calibration: CAL,
  speedMps: kmhToMps(kmh),
  warning: DEFAULT_WARNING_PARAMS,
  nowMs,
});

/** Run the same detections for `frames` frames at 10 fps, collect alerts. */
function run(policy: BaselineAlertPolicy, dets: Detection[], frames: number, startMs = 0, kmh = 80) {
  const alerts = [];
  for (let i = 0; i < frames; i++) {
    const r = processFrame(dets, ctx(startMs + i * 100, kmh), policy);
    if (r.alert) alerts.push(r.alert);
  }
  return alerts;
}

describe('zones', () => {
  it('centre of the road is on_road, far left is roadside', () => {
    expect(classifyZone(objAt('cow', 30, 0.5).box, FRAME, CAL)).toBe('on_road');
    expect(classifyZone(objAt('cow', 30, 0.02).box, FRAME, CAL)).toBe('roadside');
  });
});

describe('BaselineAlertPolicy', () => {
  it('cow on the road within warning distance → one danger alert after debounce, then cooldown', () => {
    const policy = new BaselineAlertPolicy();
    const alerts = run(policy, [objAt('cow', 60)], 20); // 2 s
    expect(alerts).toHaveLength(1);
    expect(alerts[0]!.level).toBe('danger');
    expect(alerts[0]!.cls).toBe('cow');
    // needs minHits frames first
    expect(alerts[0]!.timestampMs).toBe((DEFAULT_BASELINE_POLICY.minHits - 1) * 100);
  });

  it('alerts again after the cooldown if the cow is still there', () => {
    const policy = new BaselineAlertPolicy();
    const alerts = run(policy, [objAt('cow', 60)], 100); // 10 s
    expect(alerts).toHaveLength(2);
    expect(alerts[1]!.timestampMs - alerts[0]!.timestampMs).toBeGreaterThanOrEqual(DEFAULT_BASELINE_POLICY.cooldownMs);
  });

  it('roadside grazing cow → no alert (requirement 2), but still displayed', () => {
    const policy = new BaselineAlertPolicy();
    const det = objAt('cow', 30, 0.02);
    expect(run(policy, [det], 50)).toHaveLength(0);
    const r = processFrame([det], ctx(10_000), policy);
    expect(r.display).toHaveLength(1);
    expect(r.display[0]!.level).toBe('info');
  });

  it('single-frame flicker does not alert', () => {
    const policy = new BaselineAlertPolicy();
    const cow = objAt('cow', 60);
    let alerts = 0;
    for (let i = 0; i < 30; i++) {
      const dets = i % 4 === 0 ? [cow] : []; // seen 1 frame in 4 → fewer than minHits in window
      if (processFrame(dets, ctx(i * 100), policy).alert) alerts++;
    }
    expect(alerts).toBe(0);
  });

  it('far cow beyond 1.5× warning distance at low speed → no sound', () => {
    const policy = new BaselineAlertPolicy();
    // At 30 km/h required ≈ 32 m; cow at 90 m is beyond 1.5×.
    expect(run(policy, [objAt('cow', 90)], 30, 0, 30)).toHaveLength(0);
  });

  it('caution between 1× and 1.5× warning distance', () => {
    const policy = new BaselineAlertPolicy();
    // 50 km/h: required = 13.9*3.3 + 13.9²/13.73 ≈ 59.9 m → 75 m is caution
    const alerts = run(policy, [objAt('cow', 75)], 10, 0, 50);
    expect(alerts[0]?.level).toBe('caution');
  });

  it('vehicles never make sound in M1', () => {
    const policy = new BaselineAlertPolicy();
    expect(run(policy, [objAt('car', 30, 0.5, 1.5)], 30)).toHaveLength(0);
  });

  it('dog on the shoulder within warning distance → danger (sudden mover); cow there → caution', () => {
    const xShoulder = 0.37; // at 15 m: corridor starts at x≈0.42, shoulder spans ≈0.32–0.42
    const dog = objAt('dog', 15, xShoulder, 0.6);
    const cow = objAt('cow', 15, xShoulder);
    expect(classifyZone(dog.box, FRAME, CAL)).toBe('shoulder');
    expect(run(new BaselineAlertPolicy(), [dog], 10)[0]?.level).toBe('danger');
    expect(run(new BaselineAlertPolicy(), [cow], 10)[0]?.level).toBe('caution');
  });
});

describe('voice', () => {
  it('rounds distance down to a bucket', () => {
    expect(distanceBucket(67)).toBe(60);
    expect(distanceBucket(100)).toBe(100);
    expect(distanceBucket(15)).toBeNull();
  });

  it('builds the Hindi example from the brief', () => {
    expect(messageText(buildHazardMessage('cow', 62, 'hi'))).toBe('आगे 60 मीटर पर गाय है, स्पीड कम करो।');
    expect(messageText(buildHazardMessage('cow', 62, 'en'))).toBe('Cow ahead, 60 metres. Slow down.');
  });

  it('every message part has a recordable clip id', () => {
    const ids = new Set(allClipIds());
    for (const lang of ['en', 'hi', 'or'] as const) {
      for (const p of buildHazardMessage('buffalo', 45, lang)) expect(ids.has(p.clipId)).toBe(true);
    }
  });
});

describe('own vehicle (dashboard) filter', () => {
  // Calibration with the dashboard starting at 85 % of the frame height.
  const cal = { ...CAL, dashboardY: 0.85 };
  const ctxDash = (nowMs: number) => ({ ...ctx(nowMs), calibration: cal });
  // A small idol on the dashboard, bottom-centre: box 940..980 x 950..1040 (all below 918 px).
  const idol: Detection = { box: [940, 950, 980, 1040], cls: 'dog', score: 0.7, sourceLabel: 'dog' };

  it('dashboard idol detected as a dog never alerts (M1 baseline error analysis)', () => {
    expect(isOnOwnVehicle(idol.box, FRAME, cal)).toBe(true);
    const policy = new BaselineAlertPolicy();
    let alerts = 0;
    let dropped = 0;
    for (let i = 0; i < 50; i++) {
      const r = processFrame([idol], ctxDash(i * 100), policy);
      if (r.alert) alerts++;
      dropped += r.ownVehicle.length;
      expect(r.hazards).toHaveLength(0);
    }
    expect(alerts).toBe(0);
    expect(dropped).toBe(50);
  });

  it('without the dashboard line the same idol WOULD alert (shows why the fix is needed)', () => {
    const noDash = { ...CAL, dashboardY: 1 };
    const policy = new BaselineAlertPolicy();
    let alerts = 0;
    for (let i = 0; i < 20; i++) if (processFrame([idol], { ...ctx(i * 100), calibration: noDash }, policy).alert) alerts++;
    expect(alerts).toBeGreaterThan(0);
  });

  it('a very close cow partly hidden by the dashboard is kept', () => {
    // box from 600 to 1000 px: only 82/400 = 20 % below the 918 px line
    expect(isOnOwnVehicle([800, 600, 1100, 1000], FRAME, cal)).toBe(false);
  });

  it('dashboardY = 1 disables the filter', () => {
    expect(isOnOwnVehicle(idol.box, FRAME, { ...CAL, dashboardY: 1 })).toBe(false);
  });
});
