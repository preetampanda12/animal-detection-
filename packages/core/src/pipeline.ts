import type { BaselineAlertPolicy } from './alert/baselinePolicy';
import type { Hazard, PolicyOutput } from './alert/types';
import type { CameraCalibration } from './camera';
import { estimateDistance } from './distance';
import type { Detection, Size } from './types';
import { requiredWarningDistance, type WarningDistance, type WarningParams } from './warning';
import { classifyZone, isOnOwnVehicle } from './zones';

/**
 * One step of the M1 pipeline, after detection:
 * detections → drop those on our own dashboard → (distance, zone)
 * → speed-based warning distance → alert policy.
 * Pure function of its inputs plus the policy's internal state, so it runs the
 * same on web, React Native and in Node tests.
 */
export interface FrameContext {
  frame: Size;
  calibration: CameraCalibration;
  speedMps: number;
  warning: WarningParams;
  nowMs: number;
}

export interface FrameResult extends PolicyOutput {
  hazards: Hazard[];
  warning: WarningDistance;
  /** Detections dropped because they lie on our own dashboard / bonnet. */
  ownVehicle: Detection[];
}

export function enrichDetections(detections: readonly Detection[], frame: Size, cal: CameraCalibration): Hazard[] {
  return detections.map((detection) => ({
    detection,
    distance: estimateDistance(detection, frame, cal),
    zone: classifyZone(detection.box, frame, cal),
  }));
}

export function processFrame(detections: readonly Detection[], ctx: FrameContext, policy: BaselineAlertPolicy): FrameResult {
  const ownVehicle: Detection[] = [];
  const outside: Detection[] = [];
  for (const d of detections) (isOnOwnVehicle(d.box, ctx.frame, ctx.calibration) ? ownVehicle : outside).push(d);
  const hazards = enrichDetections(outside, ctx.frame, ctx.calibration);
  const warning = requiredWarningDistance(ctx.speedMps, ctx.warning);
  const out = policy.update(hazards, warning.totalM, ctx.nowMs);
  return { ...out, hazards, warning, ownVehicle };
}
