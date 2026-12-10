"""Dependency-free parsing helpers for GUI-G2 grounding output."""

import ast
import re
from typing import Any, Optional


_BBOX_PATTERN = re.compile(r"\[[^\[\]]+\]")


def parse_gui_g2_bbox(raw: Any) -> Optional[list[float]]:
    """Parse GUI-G2's official ``[x1,y1,x2,y2]`` output safely."""
    if isinstance(raw, (list, tuple)) and len(raw) == 1 and isinstance(raw[0], str):
        raw = raw[0]
    if isinstance(raw, (list, tuple)):
        value = raw
    elif isinstance(raw, str):
        match = _BBOX_PATTERN.search(raw)
        if not match:
            return None
        try:
            value = ast.literal_eval(match.group(0))
        except (SyntaxError, ValueError):
            return None
    else:
        return None

    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        return [float(v) for v in value]
    except (TypeError, ValueError):
        return None


def bbox_to_normalized_result(raw: Any, input_width: int, input_height: int):
    """Convert a processed-image bbox into normalized bbox and center point."""
    bbox = parse_gui_g2_bbox(raw)
    if bbox is None or input_width <= 0 or input_height <= 0:
        return {"bbox": None, "point": None}

    x1, y1, x2, y2 = bbox
    normalized = [
        max(0.0, min(1.0, x1 / input_width)),
        max(0.0, min(1.0, y1 / input_height)),
        max(0.0, min(1.0, x2 / input_width)),
        max(0.0, min(1.0, y2 / input_height)),
    ]
    return {
        "bbox": normalized,
        "point": [
            (normalized[0] + normalized[2]) / 2.0,
            (normalized[1] + normalized[3]) / 2.0,
        ],
    }
