"""WinDeskGround loading for multi-window desktop GUI grounding.

WinDeskGround (arXiv 2605.16402) synthesises cluttered multi-window desktops
from real single-window screenshots, with parametric difficulty levels
L1..L5 (window count, occlusion, semantic-similarity distractors).

Expected on-disk layout (produced by the official generator with a fixed
seed, one directory per difficulty level)::

    <root>/L1/desktop_000000.jpg
    <root>/L1/test.json
    ...
    <root>/L5/test.json

Each record inside ``test.json`` carries::

    image_path   absolute path at generation time (basename is stable)
    gt_bbox      (x1, y1, x2, y2) target box in screen pixels
    instruction  natural-language target description
    windows      per-window placement metadata (incl. visible_ratio)

Samples map onto the repository's generic positive-ground-truth protocol:
point-in-bbox on ``bbox`` (xyxy pixels), so no benchmark-specific evaluator
is required.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


LEVELS = ("L1", "L2", "L3", "L4", "L5")


def resolve_windeskground_levels(task: str) -> list[str]:
    """Map --task onto an ordered list of difficulty levels.

    ``all`` selects every level; otherwise a comma-separated subset such as
    ``L1`` or ``L1,L3,L5`` is accepted (case-insensitive, deduplicated,
    reported in canonical L1..L5 order).
    """

    value = task.strip()
    if value.lower() == "all":
        return list(LEVELS)
    requested = {part.strip().upper() for part in value.split(",") if part.strip()}
    unknown = requested - set(LEVELS)
    if unknown or not requested:
        raise ValueError(
            "WinDeskGround task must be 'all' or a comma-separated subset of "
            f"{'/'.join(LEVELS)}, got {task!r}"
        )
    return [level for level in LEVELS if level in requested]


def validate_windeskground_modes(
    inst_style: str,
    language: str,
    gt_type: str,
) -> None:
    if inst_style != "instruction" or language != "en":
        raise ValueError(
            "WinDeskGround requires --inst_style instruction --language en"
        )
    if gt_type != "positive":
        raise ValueError("WinDeskGround --gt_type must be positive")


def _valid_bbox(value: Any) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("WinDeskGround gt_bbox must be [x1, y1, x2, y2]")
    coords = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("WinDeskGround gt_bbox values must be numbers")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError("WinDeskGround gt_bbox values must be finite")
        coords.append(number)
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"WinDeskGround gt_bbox must be a positive box: {coords}")
    return coords


def normalize_windeskground_sample(
    record: dict,
    *,
    level: str,
    index: int,
) -> dict | None:
    """Return a pipeline-ready sample, or None for target-less records.

    The official generator occasionally emits records without a resolvable
    target (``gt_bbox``/``instruction`` missing); the official summariser
    skips those, and we mirror that behaviour instead of failing the run.
    """

    if not isinstance(record, dict):
        raise ValueError("WinDeskGround record must be a JSON object")
    raw_bbox = record.get("gt_bbox")
    instruction = record.get("instruction") or record.get("gt_content")
    if raw_bbox is None or not isinstance(instruction, str) or not instruction.strip():
        return None
    bbox = _valid_bbox(raw_bbox)
    image_path = record.get("image_path")
    if not isinstance(image_path, str) or not image_path.strip():
        raise ValueError("WinDeskGround record must carry image_path")

    target_visible_ratio = None
    windows = record.get("windows")
    if isinstance(windows, list):
        for window in windows:
            if isinstance(window, dict) and window.get("is_target"):
                ratio = window.get("visible_ratio")
                if isinstance(ratio, (int, float)):
                    target_visible_ratio = float(ratio)
                break

    return {
        "id": f"windeskground_{level}_{index:06d}",
        "img_filename": f"{level}/{Path(image_path).name}",
        "instruction": instruction,
        "prompt_to_evaluate": instruction,
        "bbox": bbox,
        "gt_type": "positive",
        "group": level,
        "application": f"WinDeskGround-{level}",
        "platform": "desktop",
        "task_type": "grounding",
        "difficulty_level": level,
        "target_visible_ratio": target_visible_ratio,
    }


def load_windeskground(
    annotation_root: str | Path,
    levels: list[str] | None = None,
) -> list[dict]:
    root = Path(annotation_root)
    selected = levels or list(LEVELS)
    samples: list[dict] = []
    for level in selected:
        annotation_path = root / level / "test.json"
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing WinDeskGround annotation file: {annotation_path}"
            )
        with annotation_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list) or not payload:
            raise ValueError(
                f"WinDeskGround {level}/test.json must be a non-empty JSON list"
            )
        skipped = 0
        for index, record in enumerate(payload):
            sample = normalize_windeskground_sample(
                record, level=level, index=index
            )
            if sample is None:
                skipped += 1
                continue
            samples.append(sample)
        if skipped:
            print(
                f"[WinDeskGround] {level}: skipped {skipped}/{len(payload)} "
                "target-less records (mirrors official summariser)",
                flush=True,
            )
    if not samples:
        raise ValueError("WinDeskGround produced no usable samples")
    return samples
