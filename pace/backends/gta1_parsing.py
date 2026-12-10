r"""Parse GTA1 click actions and bare ``(x,y)`` coordinate output.

The checkpoint normally emits ``pyautogui.click(...)``.  Some Transformers
generations emit only the coordinate pair, so both forms are accepted.
"""

from __future__ import annotations

import re
from typing import Any, Optional


_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_CLICK_PATTERNS = (
    # Transformers occasionally drops the action name and keeps only (x,y).
    re.compile(
        rf"\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)",
    ),
    # Checkpoint-native pyautogui formats.
    re.compile(
        rf"(?:pyautogui\.)?click\s*\(\s*x\s*=\s*({_NUMBER})\s*,"
        rf"\s*y\s*=\s*({_NUMBER})\s*\)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:pyautogui\.)?click\s*\(\s*({_NUMBER})\s*,"
        rf"\s*({_NUMBER})\s*\)",
        re.IGNORECASE,
    ),
)


def normalize_gta1_media_tokens(prompt: str) -> str:
    """Convert OpenCUA media blocks to Qwen2.5-VL vision placeholders."""
    return re.sub(
        r"<\|media_begin\|>.*?<\|media_end\|>",
        "<|vision_start|><|image_pad|><|vision_end|>",
        prompt,
        flags=re.DOTALL,
    )


def parse_gta1_click(raw: Any) -> Optional[list[float]]:
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    if not isinstance(raw, str):
        return None
    for pattern in _CLICK_PATTERNS:
        match = pattern.search(raw)
        if match:
            return [float(match.group(1)), float(match.group(2))]
    return None


def click_to_normalized_result(
    raw: Any,
    input_width: int,
    input_height: int,
) -> dict:
    point = parse_gta1_click(raw)
    if point is None or input_width <= 0 or input_height <= 0:
        return {"point": None}
    return {
        "point": [
            max(0.0, min(1.0, point[0] / float(input_width))),
            max(0.0, min(1.0, point[1] / float(input_height))),
        ]
    }
