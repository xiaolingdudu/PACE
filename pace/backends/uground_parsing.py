"""Parse UGround's official relative point output."""

from __future__ import annotations

import re
from typing import Any, Optional


_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_POINT_PATTERN = re.compile(
    rf"\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)"
)


def parse_uground_point(raw: Any) -> Optional[list[float]]:
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    if not isinstance(raw, str):
        return None
    match = _POINT_PATTERN.search(raw)
    if not match:
        return None
    return [float(match.group(1)), float(match.group(2))]


def point_to_normalized_result(raw: Any) -> dict:
    point = parse_uground_point(raw)
    if point is None:
        return {"point": None}
    return {
        "point": [
            max(0.0, min(1.0, point[0] / 1000.0)),
            max(0.0, min(1.0, point[1] / 1000.0)),
        ]
    }
