import type { NormPoint, Size } from './types';

/**
 * Everything we know (or assume) about the mounted phone camera.
 *
 * Browsers do not tell us the lens focal length, so we work from the camera's
 * horizontal field of view (FOV): how wide an angle the picture covers. A
 * typical phone main camera in landscape covers about 65–78°. The calibration
 * screen (M4) will measure this properly; until then the default is a guess and
 * distances are rough.
 */
export interface CameraCalibration {
  /** Horizontal field of view in degrees, for the frame as delivered (landscape). */
  horizontalFovDeg: number;
  /** Height of the camera lens above the road, metres (dashboard mount ≈ 1.1–1.4 m in a car). */
  mountHeightM: number;
  /**
   * Image row of the horizon, as a fraction of frame height (0 = top). On a flat
   * road this is where the road's far end vanishes. 0.5 = camera looking level.
   */
  horizonY: number;
  /** How unsure we are about the horizon row, as a fraction of frame height. */
  horizonUncertainty: number;
  /**
   * Driving corridor: the road area our vehicle will drive through, as a
   * trapezoid in normalised image coordinates (bottom-left, bottom-right,
   * top-right, top-left). Adjustable in calibration (M4).
   */
  corridor: readonly [NormPoint, NormPoint, NormPoint, NormPoint];
  /** Extra width (fraction of corridor width) that counts as "shoulder". */
  shoulderMargin: number;
  /**
   * Image row (fraction of frame height, 0 = top) where our own car begins:
   * the top edge of the dashboard / bonnet as seen by the camera. Anything
   * mostly below this line (a dashboard idol, phone holder, wipers, bonnet
   * reflections) is part of our vehicle and must never cause an alert.
   * 1.0 = off (default). It depends on the car and phone mount, so it must be
   * calibrated: a fixed default hid real cows on test images from a mount with
   * no visible dashboard (see docs/baseline_eval.md). Found in the M1 error analysis.
   */
  dashboardY: number;
}

export const DEFAULT_CALIBRATION: CameraCalibration = {
  horizontalFovDeg: 70,
  mountHeightM: 1.25,
  horizonY: 0.5,
  horizonUncertainty: 0.01,
  corridor: [
    { x: 0.18, y: 1.0 },
    { x: 0.82, y: 1.0 },
    { x: 0.53, y: 0.52 },
    { x: 0.47, y: 0.52 },
  ],
  shoulderMargin: 0.6,
  dashboardY: 1,
};

/**
 * Focal length in pixels for a frame of the given size: the "zoom" of the
 * camera expressed in pixels. Pinhole camera model:
 *   f = (imageWidth / 2) / tan(horizontalFov / 2)
 * Square pixels are assumed, so the same f applies vertically.
 */
export function focalLengthPx(frame: Size, horizontalFovDeg: number): number {
  if (horizontalFovDeg <= 0 || horizontalFovDeg >= 180) throw new Error('focalLengthPx: FOV must be in (0, 180)');
  const halfFov = (horizontalFovDeg * Math.PI) / 360;
  return frame.width / 2 / Math.tan(halfFov);
}
