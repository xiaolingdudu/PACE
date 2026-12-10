"""Strict coordinate parsing for InternVL3.5 visual grounding."""

from __future__ import annotations

import re


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_FLAT_BOX = re.compile(
    rf"\[\s*\[?\s*({_NUMBER})\s*,\s*({_NUMBER})\s*,\s*"
    rf"({_NUMBER})\s*,\s*({_NUMBER})\s*\]?\s*\]"
)
_PAIR_BOX = re.compile(
    rf"(?:<box>\s*)?\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)"
    rf"\s*,\s*\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)"
    rf"(?:\s*</box>)?"
)
_POINT = re.compile(
    rf"(?:<point>\s*)?\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)"
    rf"(?:\s*</point>)?"
)


def _clamp(value: float) -> float:
    return max(0.0, min(1000.0, float(value)))


def _empty(raw: str) -> dict:
    return {"point": None, "bbox": None, "raw": raw}


def parse_internvl_grounding(raw: str) -> dict:
    """Parse an explicit InternVL point or box on its 1000-unit canvas."""

    if not isinstance(raw, str):
        return _empty(raw)

    box_match = _FLAT_BOX.search(raw) or _PAIR_BOX.search(raw)
    if box_match:
        x1, y1, x2, y2 = (_clamp(value) for value in box_match.groups())
        if x2 <= x1 or y2 <= y1:
            return _empty(raw)
        return {
            "point": [(x1 + x2) / 2000.0, (y1 + y2) / 2000.0],
            "bbox": [x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0],
            "raw": raw,
        }

    point_match = _POINT.search(raw)
    if point_match:
        x, y = (_clamp(value) for value in point_match.groups())
        return {
            "point": [x / 1000.0, y / 1000.0],
            "bbox": None,
            "raw": raw,
        }

    return _empty(raw)
