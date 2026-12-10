"""Dependency-free parsing for UI-TARS click actions."""

from __future__ import annotations

import re
from typing import Any, Optional


_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_CLICK_PATTERN = re.compile(
    rf"click\s*\([^)]*(?:point|start_box)\s*=\s*['\"]"
    rf"(?:<\|box_start\|>|<point>)?\s*\(?\s*({_NUMBER})\s*[, ]+\s*({_NUMBER})",
    re.IGNORECASE | re.DOTALL,
)


def parse_ui_tars_click(raw: Any) -> Optional[list[float]]:
    """Extract the first click point from UI-TARS Action output."""
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    if not isinstance(raw, str):
        return None
    action_text = raw.rsplit("Action:", 1)[-1]
    match = _CLICK_PATTERN.search(action_text)
    if not match:
        return None
    return [float(match.group(1)), float(match.group(2))]


def click_to_normalized_result(
    raw: Any,
    input_width: int,
    input_height: int,
) -> dict:
    """Normalize Qwen2.5 resized-image coordinates into [0, 1]."""
    point = parse_ui_tars_click(raw)
    if point is None or input_width <= 0 or input_height <= 0:
        return {"point": None}
    return {
        "point": [
            max(0.0, min(1.0, point[0] / float(input_width))),
            max(0.0, min(1.0, point[1] / float(input_height))),
        ]
    }
