"""Project classes and the COCO -> project mapping for the baseline.

Must stay identical to packages/core/src/classes.ts and types.ts
(checked by ml/tests/test_class_map_sync.py).
"""

PROJECT_CLASSES = [
    "cow",
    "buffalo",
    "dog",
    "goat",
    "sheep",
    "pig",
    "horse_donkey",
    "deer_nilgai",
    "elephant",
    "camel",
    "person",
    "two_wheeler",
    "auto_rickshaw",
    "car",
    "bus_truck",
    "tractor",
]

ANIMAL_CLASSES = PROJECT_CLASSES[:10]

# COCO class name -> project class. COCO has no buffalo, goat, pig, nilgai,
# camel, auto-rickshaw or tractor, so the baseline cannot predict those.
COCO_TO_PROJECT = {
    "person": "person",
    "bicycle": "two_wheeler",
    "motorcycle": "two_wheeler",
    "car": "car",
    "bus": "bus_truck",
    "truck": "bus_truck",
    "horse": "horse_donkey",
    "sheep": "sheep",
    "cow": "cow",
    "elephant": "elephant",
    "dog": "dog",
}
