"""Native loader for UI-Vision Element Grounding."""

from __future__ import annotations

import json
import math
from pathlib import Path


SETTING_FILES = {
    "basic": "element_grounding_basic.json",
    "functional": "element_grounding_functional.json",
    "spatial": "element_grounding_spatial.json",
}


def resolve_ui_vision_protocol(prompt_profile: str) -> str:
    """Resolve the UI-Vision protocol switch used by model adapters."""

    if prompt_profile == "auto":
        return "ui_vision_official"
    if prompt_profile in {"native", "ui_vision_official"}:
        return prompt_profile
    raise ValueError(
        "UI-Vision prompt profile must be auto, native, or ui_vision_official"
    )


def validate_ui_vision_modes(
    inst_style: str,
    language: str,
    gt_type: str,
) -> None:
    if (inst_style, language, gt_type) != ("instruction", "en", "positive"):
        raise ValueError(
            "UI-Vision requires --inst_style instruction "
            "--language en --gt_type positive"
        )


def resolve_ui_vision_settings(task: str) -> list[str]:
    if task == "all":
        return list(SETTING_FILES)
    settings = [value.strip().lower() for value in task.split(",") if value.strip()]
    if not settings:
        raise ValueError("UI-Vision task must select at least one setting")
    if "layout" in settings:
        raise ValueError(
            "UI-Vision Layout Grounding requires bounding-box IoU metrics; "
            "the current point-grounding method supports Element Grounding only."
        )
    unsupported = [value for value in settings if value not in SETTING_FILES]
    if unsupported:
        raise ValueError(
            "Unsupported UI-Vision setting(s): " + ", ".join(unsupported)
        )
    return settings


def _required_text(sample: dict, field: str) -> str:
    value = sample.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"UI-Vision field {field!r} must be non-empty text")
    return value


def _image_size(value) -> list[int | float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("UI-Vision image_size must be [width, height]")
    if any(isinstance(item, bool) or not isinstance(item, (int, float))
           for item in value):
        raise ValueError("UI-Vision image_size values must be numeric")
    if any(not math.isfinite(float(item)) or item <= 0 for item in value):
        raise ValueError("UI-Vision image_size values must be finite and positive")
    return list(value)


def _finite_xyxy(value) -> list[int | float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("UI-Vision bbox must be [x1, y1, x2, y2]")
    if any(isinstance(item, bool) or not isinstance(item, (int, float))
           for item in value):
        raise ValueError("UI-Vision bbox values must be numeric")
    if any(not math.isfinite(float(item)) for item in value):
        raise ValueError("UI-Vision bbox values must be finite")
    return list(value)


def normalize_ui_vision_bbox(value) -> list[int | float]:
    """Normalize an official UI-Vision bbox while preserving point targets.

    The released evaluator swaps reversed endpoints immediately before the
    inclusive point-in-box test.  Some Spatial samples are zero-area point
    targets, so equality is valid and must not be rejected.
    """

    x1, y1, x2, y2 = _finite_xyxy(value)
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def evaluate_ui_vision_sample(sample: dict, response: dict | None) -> dict:
    """Apply the released UI-Vision inclusive point-in-bbox rule.

    ``response['point']`` is expected in original-image pixel coordinates,
    matching the evaluator's internal result contract.
    """

    bbox = normalize_ui_vision_bbox(sample.get("bbox"))
    point = response.get("point") if isinstance(response, dict) else None
    if (
        not isinstance(point, (list, tuple))
        or len(point) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in point
        )
    ):
        return {
            "correctness": "wrong_format",
            "official_match": 0,
            "official_wrong_format": 1,
        }

    x, y = point
    match = bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]
    return {
        "correctness": "correct" if match else "wrong",
        "official_match": int(match),
        "official_wrong_format": 0,
    }


def calculate_ui_vision_official_scores(details: list[dict]) -> dict:
    """Return released Basic/Functional/Spatial scores and Final Avg.

    UI-Vision's reported Final Avg is the unweighted arithmetic mean of the
    three setting accuracies; it is not pooled over their unequal sample
    counts.
    """

    scores: dict[str, float | int | dict] = {}
    present_scores = []
    setting_details = {}
    for setting, label in (
        ("basic", "Basic"),
        ("functional", "Functional"),
        ("spatial", "Spatial"),
    ):
        rows = [row for row in details if row.get("setting") == setting]
        correct = sum(row.get("correctness") == "correct" for row in rows)
        wrong_format = sum(
            row.get("correctness") == "wrong_format" for row in rows
        )
        accuracy = 100.0 * correct / len(rows) if rows else 0.0
        scores[f"{label} accuracy"] = accuracy
        setting_details[setting] = {
            "correct": correct,
            "total": len(rows),
            "wrong_format": wrong_format,
            "accuracy": accuracy,
        }
        if rows:
            present_scores.append(accuracy)

    scores["Final Avg"] = (
        sum(present_scores) / len(present_scores) if present_scores else 0.0
    )
    scores["settings"] = setting_details
    return scores


def normalize_ui_vision_sample(
    sample: dict,
    setting: str,
    index: int,
) -> dict:
    if setting not in SETTING_FILES:
        raise ValueError(f"Unsupported UI-Vision setting: {setting}")
    if not isinstance(sample, dict):
        raise ValueError("UI-Vision sample must be a JSON object")

    image_path = _required_text(sample, "image_path")
    instruction = _required_text(sample, "prompt_to_evaluate")
    platform = _required_text(sample, "platform")
    element_type = sample.get("element_type")
    if element_type not in {"text", "icon"}:
        raise ValueError("UI-Vision element_type must be either 'text' or 'icon'")

    normalized = dict(sample)
    normalized.update({
        "id": sample.get("id")
        if sample.get("id") is not None
        else f"ui_vision_{setting}_{index}",
        "img_filename": image_path,
        "instruction": instruction,
        "prompt_to_evaluate": instruction,
        "bbox": normalize_ui_vision_bbox(sample.get("bbox")),
        "image_size": _image_size(sample.get("image_size")),
        "ui_type": element_type,
        "setting": setting,
        "group": setting,
        "application": platform,
        "task_type": "element_grounding",
    })
    return normalized


def load_ui_vision_setting(annotation_root, setting: str) -> list[dict]:
    if setting not in SETTING_FILES:
        raise ValueError(f"Unsupported UI-Vision setting: {setting}")
    path = (
        Path(annotation_root)
        / "annotations"
        / "element_grounding"
        / SETTING_FILES[setting]
    )
    if not path.is_file():
        raise FileNotFoundError(f"Missing UI-Vision annotation: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"UI-Vision annotation must contain a JSON list: {path}")
    return [
        normalize_ui_vision_sample(sample, setting, index)
        for index, sample in enumerate(payload)
    ]
