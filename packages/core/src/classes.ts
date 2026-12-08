import type { ClassGroup, ProjectClass } from './types';

/**
 * Static knowledge about each product class.
 *
 * `heightM` is the typical visible height (ground to top of box) of the object,
 * used by the size-based distance estimate. `heightRangeM` is the plausible
 * range; it becomes the uncertainty of that estimate. These are rough priors
 * from typical Indian breeds/vehicles and must be validated with tape-measured
 * tests (brief §8). A lying animal is much lower than `heightM`, which makes the
 * size-based estimate say "farther than reality" — that is why we also use the
 * ground-plane estimate (see distance.ts).
 *
 * `dangerWeight` (0..1) feeds the risk score later (M4). `suddenMover` marks
 * classes that can dart into the road without warning (brief §8).
 */
export interface ClassInfo {
  group: ClassGroup;
  heightM: number;
  heightRangeM: readonly [min: number, max: number];
  dangerWeight: number;
  suddenMover: boolean;
}

export const CLASS_INFO: Readonly<Record<ProjectClass, ClassInfo>> = {
  cow: { group: 'animal', heightM: 1.4, heightRangeM: [1.2, 1.6], dangerWeight: 0.9, suddenMover: false },
  buffalo: { group: 'animal', heightM: 1.45, heightRangeM: [1.3, 1.6], dangerWeight: 1.0, suddenMover: false },
  dog: { group: 'animal', heightM: 0.6, heightRangeM: [0.45, 0.75], dangerWeight: 0.6, suddenMover: true },
  goat: { group: 'animal', heightM: 0.75, heightRangeM: [0.6, 0.9], dangerWeight: 0.5, suddenMover: true },
  sheep: { group: 'animal', heightM: 0.8, heightRangeM: [0.65, 0.95], dangerWeight: 0.5, suddenMover: true },
  pig: { group: 'animal', heightM: 0.75, heightRangeM: [0.6, 0.95], dangerWeight: 0.6, suddenMover: true },
  horse_donkey: { group: 'animal', heightM: 1.45, heightRangeM: [1.1, 1.75], dangerWeight: 0.9, suddenMover: false },
  deer_nilgai: { group: 'animal', heightM: 1.4, heightRangeM: [1.0, 1.6], dangerWeight: 1.0, suddenMover: true },
  elephant: { group: 'animal', heightM: 2.8, heightRangeM: [2.3, 3.3], dangerWeight: 1.0, suddenMover: false },
  camel: { group: 'animal', heightM: 2.0, heightRangeM: [1.8, 2.3], dangerWeight: 1.0, suddenMover: false },
  person: { group: 'road_user', heightM: 1.65, heightRangeM: [1.45, 1.85], dangerWeight: 1.0, suddenMover: true },
  two_wheeler: { group: 'road_user', heightM: 1.4, heightRangeM: [1.1, 1.7], dangerWeight: 0.8, suddenMover: true },
  auto_rickshaw: { group: 'road_user', heightM: 1.75, heightRangeM: [1.6, 1.9], dangerWeight: 0.7, suddenMover: false },
  car: { group: 'road_user', heightM: 1.5, heightRangeM: [1.35, 1.9], dangerWeight: 0.7, suddenMover: false },
  bus_truck: { group: 'road_user', heightM: 3.2, heightRangeM: [2.6, 3.8], dangerWeight: 0.8, suddenMover: false },
  tractor: { group: 'road_user', heightM: 2.4, heightRangeM: [1.8, 2.9], dangerWeight: 0.8, suddenMover: false },
};

export function isAnimal(cls: ProjectClass): boolean {
  return CLASS_INFO[cls].group === 'animal';
}

/**
 * COCO (80-class) → our classes, used only for the M1 *baseline* (a model
 * pre-trained on COCO, not yet fine-tuned on Indian roads).
 *
 * COCO has no buffalo, goat, pig, nilgai, camel, auto-rickshaw or tractor, so
 * the baseline can never output those classes. In practice a buffalo is usually
 * detected as "cow" and a goat as "sheep" — that is a known baseline limitation
 * that fine-tuning (M3) must fix. Unlisted COCO classes (cat, bird, bear, ...)
 * are dropped.
 */
export const COCO_TO_PROJECT: Readonly<Record<string, ProjectClass>> = {
  person: 'person',
  bicycle: 'two_wheeler',
  motorcycle: 'two_wheeler',
  car: 'car',
  bus: 'bus_truck',
  truck: 'bus_truck',
  horse: 'horse_donkey',
  sheep: 'sheep',
  cow: 'cow',
  elephant: 'elephant',
  dog: 'dog',
};

/** The 80 COCO class names in the index order Ultralytics/YOLO models use. */
export const COCO_CLASSES: readonly string[] = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
  'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
  'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
  'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
  'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
  'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
  'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
  'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
  'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
];

/**
 * Build an index → project-class lookup for a model whose output classes are
 * `modelClassNames` (e.g. COCO for the baseline, or our own 16 classes later).
 * Entries are `undefined` for model classes we ignore.
 */
export function buildClassRemap(
  modelClassNames: readonly string[],
  mapping: Readonly<Record<string, ProjectClass>>,
): (ProjectClass | undefined)[] {
  return modelClassNames.map((name) => mapping[name]);
}

/** Identity mapping for models trained directly on our classes (M3+). */
export const PROJECT_IDENTITY_MAP: Readonly<Record<string, ProjectClass>> = Object.fromEntries(
  (Object.keys(CLASS_INFO) as ProjectClass[]).map((c) => [c, c]),
) as Record<string, ProjectClass>;
