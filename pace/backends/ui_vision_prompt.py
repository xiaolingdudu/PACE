"""Released UI-Vision Element Grounding model profiles.

The prompt and parsing contracts in this module are transcribed from
``uivision/UI-Vision`` commit ``UI_VISION_OFFICIAL_COMMIT``.  They are scoped
to ``grounding_protocol == 'ui_vision_official'`` so historical/native runs
remain reproducible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re


UI_VISION_OFFICIAL_COMMIT = "2b79355f962a2db1402ce0ad3d261aa9cb74b855"

UI_VISION_QWEN25_PROMPT = (
    'Output the bounding box in the image of the UI element corresponding '
    'to the instruction "{instruction}" with grounding. The coordinates '
    'should be relative ranging from 0 to 1000, relative to the actually '
    'image length and width (i.e. all values (x and y) in a range [0, 1000]).'
)

UI_VISION_UGROUND_PROMPT = """Your task is to help the user identify the precise coordinates (x, y) of a specific area/element/object on the screen based on a description.

- Your response should aim to point to the center or a representative point within the described area/element/object as accurately as possible.
- If the description is unclear or ambiguous, infer the most relevant area or element based on its likely context or purpose.
- Your answer should be a single string (x, y) corresponding to the point of the interest.

Description: {instruction}

Answer:"""

UI_VISION_UI_TARS_PROMPT = (
    "Output only the coordinate of one box in your response. {instruction}"
)
UI_VISION_UI_TARS_MAX_NEW_TOKENS = 128
UI_VISION_DEFAULT_MAX_NEW_TOKENS = 256


@dataclass(frozen=True)
class UIVisionPromptProfile:
    name: str
    official_reproduction: bool
    checkpoint_extension: bool
    max_new_tokens: int
    coordinate_frame: str
    official_source: str

    def to_metadata(self) -> dict:
        return asdict(self)


def _normalized_model_type(model_type: str | None) -> str:
    return (model_type or "").lower().replace("-", "_").replace(".", "_")


def resolve_ui_vision_prompt_profile(model_type: str | None) -> UIVisionPromptProfile:
    """Resolve the released adapter or an explicitly labeled extension."""

    model = _normalized_model_type(model_type)
    source_root = (
        "https://github.com/uivision/UI-Vision/tree/"
        f"{UI_VISION_OFFICIAL_COMMIT}/eval/grounding/models"
    )
    if "qwen2_5_vl" in model:
        # The released README reports Qwen2.5-VL-7B.  The prompt/parser is
        # still usable for 3B/72B, but those checkpoints are extensions.
        exact_checkpoint = model == "qwen2_5_vl_7b"
        return UIVisionPromptProfile(
            name="official_ui_vision_qwen25",
            official_reproduction=exact_checkpoint,
            checkpoint_extension=not exact_checkpoint,
            max_new_tokens=UI_VISION_DEFAULT_MAX_NEW_TOKENS,
            coordinate_frame="relative_bbox_1000",
            official_source=f"{source_root}/qwen25vl.py",
        )
    if "uground_v1" in model:
        exact_checkpoint = model == "uground_v1_7b"
        return UIVisionPromptProfile(
            name="official_ui_vision_uground_v1",
            official_reproduction=exact_checkpoint,
            checkpoint_extension=not exact_checkpoint,
            max_new_tokens=UI_VISION_DEFAULT_MAX_NEW_TOKENS,
            coordinate_frame="relative_point_1000",
            official_source=f"{source_root}/uground.py",
        )
    if "ui_tars" in model or "uitars" in model:
        # UI-Vision evaluates UI-TARS-7B-DPO; UI-TARS-1.5-7B is a later
        # checkpoint using a compatible Qwen-family processor.
        return UIVisionPromptProfile(
            name="official_ui_vision_uitars_extension",
            official_reproduction=False,
            checkpoint_extension=True,
            max_new_tokens=UI_VISION_UI_TARS_MAX_NEW_TOKENS,
            coordinate_frame="relative_point_1000",
            official_source=f"{source_root}/uitars.py",
        )
    return UIVisionPromptProfile(
        name="checkpoint_native_extension",
        official_reproduction=False,
        checkpoint_extension=True,
        max_new_tokens=UI_VISION_DEFAULT_MAX_NEW_TOKENS,
        coordinate_frame="model_native",
        official_source="checkpoint-native adapter (not in released UI-Vision evaluator)",
    )


def ui_vision_model_metadata(model_type: str | None) -> dict:
    metadata = resolve_ui_vision_prompt_profile(model_type).to_metadata()
    metadata["official_commit"] = UI_VISION_OFFICIAL_COMMIT
    return metadata


_NUMBER = r"-?\d+\.?\d*"


def _qwen_bbox(raw: str):
    try:
        block_match = re.search(r"```json(.*?)```", raw, re.DOTALL)
        payload = json.loads(
            block_match.group(1).strip() if block_match else raw.strip()
        )
        candidates = payload if isinstance(payload, list) else [payload]
        for item in candidates:
            if isinstance(item, dict):
                bbox = item.get("bbox_2d")
                if isinstance(bbox, list) and len(bbox) == 4:
                    return [float(value) for value in bbox]
    except Exception:
        pass

    patterns = (
        r"<\|box_start\|>\[\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*\]<\|box_end\|>",
        r"<\|box_start\|>\(\s*(\d+),\s*(\d+)\s*\),\(\s*(\d+),\s*(\d+)\s*\)<\|box_end\|>",
    )
    for pattern in patterns:
        matches = re.findall(pattern, raw)
        if matches:
            return [float(value) for value in matches[-1]]
    return None


def parse_ui_vision_qwen25(raw) -> dict:
    """Mirror the released Qwen2.5-VL bbox-first, number fallback parser."""

    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    if not isinstance(raw, str):
        return {"bbox": None, "point": None}

    bbox = _qwen_bbox(raw)
    if bbox is not None:
        normalized_bbox = [value / 1000.0 for value in bbox]
        return {
            "bbox": normalized_bbox,
            "point": [
                (normalized_bbox[0] + normalized_bbox[2]) / 2.0,
                (normalized_bbox[1] + normalized_bbox[3]) / 2.0,
            ],
        }

    values = [float(value) for value in re.findall(_NUMBER, raw)]
    if len(values) == 2:
        point = values
    elif len(values) == 4:
        point = [
            (values[0] + values[2]) / 2.0,
            (values[1] + values[3]) / 2.0,
        ]
    else:
        return {"bbox": None, "point": None}
    return {"bbox": None, "point": [value / 1000.0 for value in point]}


def parse_ui_vision_ui_tars(raw) -> dict:
    """Mirror the released UI-TARS first-parenthesized-coordinate parser."""

    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    if not isinstance(raw, str):
        return {"point": None}
    match = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", raw)
    if not match:
        # Released UITARSModel returns (0, 0) when parsing fails.
        return {"point": [0.0, 0.0]}
    return {
        "point": [float(match.group(1)) / 1000.0, float(match.group(2)) / 1000.0]
    }
