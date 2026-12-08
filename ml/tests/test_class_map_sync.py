"""The COCO -> project class map lives in packages/core/src/classes.ts (used by the
app). Python eval code must use exactly the same map, so this test parses the TS
source and compares it with ml/common/classes.py. If it fails, update one side."""

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))

from common.classes import COCO_TO_PROJECT, PROJECT_CLASSES  # noqa: E402

TS = (REPO / "packages" / "core" / "src" / "classes.ts").read_text(encoding="utf-8")
TYPES = (REPO / "packages" / "core" / "src" / "types.ts").read_text(encoding="utf-8")


def test_project_classes_match():
    block = TYPES[TYPES.index("PROJECT_CLASSES = [") : TYPES.index("] as const")]
    ts_classes = re.findall(r"'([a-z_]+)'", block)
    assert ts_classes == PROJECT_CLASSES


def test_coco_map_matches():
    start = TS.index("COCO_TO_PROJECT")
    block = TS[start : TS.index("};", start)]
    ts_map = dict(re.findall(r"(\w+): '([a-z_]+)'", block))
    assert ts_map == COCO_TO_PROJECT
