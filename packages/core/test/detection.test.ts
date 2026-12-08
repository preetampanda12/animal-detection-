import { describe, expect, it } from 'vitest';
import {
  COCO_CLASSES,
  COCO_TO_PROJECT,
  buildClassRemap,
  computeLetterbox,
  decodeYoloOutput,
  iou,
  nms,
  pointInPolygon,
  rgbaToFloat32CHW,
  unletterboxX,
  unletterboxY,
  type Box,
} from '../src';

describe('geometry', () => {
  it('iou of identical, disjoint and half-overlapping boxes', () => {
    expect(iou([0, 0, 10, 10], [0, 0, 10, 10])).toBe(1);
    expect(iou([0, 0, 10, 10], [20, 20, 30, 30])).toBe(0);
    // overlap 50, union 150
    expect(iou([0, 0, 10, 10], [5, 0, 15, 10])).toBeCloseTo(1 / 3);
  });

  it('pointInPolygon on a trapezoid', () => {
    const trap = [
      { x: 0, y: 10 },
      { x: 10, y: 10 },
      { x: 6, y: 0 },
      { x: 4, y: 0 },
    ];
    expect(pointInPolygon({ x: 5, y: 5 }, trap)).toBe(true);
    expect(pointInPolygon({ x: 1, y: 1 }, trap)).toBe(false);
  });
});

describe('letterbox', () => {
  it('fits 1920x1080 into 640 with vertical padding and maps back exactly', () => {
    const p = computeLetterbox({ width: 1920, height: 1080 }, 640);
    expect(p.scale).toBeCloseTo(1 / 3);
    expect(p.scaledWidth).toBe(640);
    expect(p.scaledHeight).toBe(360);
    expect(p.padX).toBe(0);
    expect(p.padY).toBe(140);
    // centre of model input → centre of frame
    expect(unletterboxX(320, p)).toBeCloseTo(960);
    expect(unletterboxY(320, p)).toBeCloseTo(540);
  });

  it('respects a region of interest (far-range crop)', () => {
    const roi = { x: 640, y: 400, width: 640, height: 360 };
    const p = computeLetterbox({ width: 1920, height: 1080 }, 640, roi);
    expect(p.scale).toBe(1);
    expect(unletterboxX(0, p)).toBe(640);
    expect(unletterboxY(p.padY, p)).toBe(400);
  });

  it('converts RGBA to planar float CHW', () => {
    const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255]); // 2x1: red, green
    const t = rgbaToFloat32CHW(rgba, 2, 1);
    expect(Array.from(t)).toEqual([1, 0, 0, 1, 0, 0]);
  });
});

/** Build a fake YOLO output [1, 4+nc, n] from a list of anchors. */
function fakeOutput(nc: number, anchors: { cx: number; cy: number; w: number; h: number; cls: number; score: number }[]) {
  const n = anchors.length;
  const data = new Float32Array((4 + nc) * n);
  anchors.forEach((a, i) => {
    data[i] = a.cx;
    data[n + i] = a.cy;
    data[2 * n + i] = a.w;
    data[3 * n + i] = a.h;
    data[(4 + a.cls) * n + i] = a.score;
  });
  return { data, n };
}

describe('decodeYoloOutput', () => {
  const nc = COCO_CLASSES.length;
  const remap = buildClassRemap(COCO_CLASSES, COCO_TO_PROJECT);
  const letterbox = computeLetterbox({ width: 1920, height: 1080 }, 640);
  const COW = COCO_CLASSES.indexOf('cow');
  const TRUCK = COCO_CLASSES.indexOf('truck');
  const BUS = COCO_CLASSES.indexOf('bus');
  const CAT = COCO_CLASSES.indexOf('cat');

  it('keeps confident mapped classes, drops low scores and unmapped classes, maps boxes back', () => {
    const { data, n } = fakeOutput(nc, [
      { cx: 320, cy: 320, w: 30, h: 30, cls: COW, score: 0.9 },
      { cx: 100, cy: 300, w: 20, h: 20, cls: COW, score: 0.1 }, // too low
      { cx: 200, cy: 300, w: 20, h: 20, cls: CAT, score: 0.95 }, // not our class
    ]);
    const dets = decodeYoloOutput(data, {
      numClasses: nc,
      numAnchors: n,
      classRemap: remap,
      modelClassNames: COCO_CLASSES,
      letterbox,
      confThreshold: 0.25,
      iouThreshold: 0.45,
    });
    expect(dets).toHaveLength(1);
    expect(dets[0]!.cls).toBe('cow');
    expect(dets[0]!.sourceLabel).toBe('cow');
    const [x1, y1, x2, y2] = dets[0]!.box;
    expect((x1 + x2) / 2).toBeCloseTo(960);
    expect((y1 + y2) / 2).toBeCloseTo(540);
    expect(x2 - x1).toBeCloseTo(90); // 30 px at scale 1/3
  });

  it('NMS merges bus + truck on the same vehicle (both map to bus_truck)', () => {
    const { data, n } = fakeOutput(nc, [
      { cx: 300, cy: 300, w: 100, h: 80, cls: TRUCK, score: 0.8 },
      { cx: 302, cy: 301, w: 100, h: 80, cls: BUS, score: 0.6 },
    ]);
    const dets = decodeYoloOutput(data, {
      numClasses: nc,
      numAnchors: n,
      classRemap: remap,
      modelClassNames: COCO_CLASSES,
      letterbox,
      confThreshold: 0.25,
      iouThreshold: 0.45,
    });
    expect(dets).toHaveLength(1);
    expect(dets[0]!.sourceLabel).toBe('truck');
  });

  it('per-class threshold overrides the global one', () => {
    const { data, n } = fakeOutput(nc, [{ cx: 320, cy: 320, w: 30, h: 30, cls: COW, score: 0.2 }]);
    const base = {
      numClasses: nc,
      numAnchors: n,
      classRemap: remap,
      modelClassNames: COCO_CLASSES,
      letterbox,
      confThreshold: 0.25,
      iouThreshold: 0.45,
    };
    expect(decodeYoloOutput(data, base)).toHaveLength(0);
    expect(decodeYoloOutput(data, { ...base, perClassConf: { cow: 0.15 } })).toHaveLength(1);
  });

  it('rejects a too-small buffer', () => {
    expect(() =>
      decodeYoloOutput(new Float32Array(10), {
        numClasses: nc,
        numAnchors: 8400,
        classRemap: remap,
        modelClassNames: COCO_CLASSES,
        letterbox,
        confThreshold: 0.25,
        iouThreshold: 0.45,
      }),
    ).toThrow();
  });
});

describe('nms', () => {
  it('does not suppress across groups', () => {
    const box: Box = [0, 0, 10, 10];
    const kept = nms(
      [
        { box, score: 0.9, g: 'a' },
        { box, score: 0.8, g: 'b' },
        { box, score: 0.7, g: 'a' },
      ],
      0.5,
      (x) => x.g,
    );
    expect(kept.map((k) => k.score)).toEqual([0.9, 0.8]);
  });
});
