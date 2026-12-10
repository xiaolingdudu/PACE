"""Unverified iterative zoom sharing the exact EMZ viewport generator."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional, Sequence, Tuple

from PIL import Image

from pace.zoom.evidence_monotonic_zoom import (
    EvidenceMonotonicZoomConfig,
    next_viewport,
    normalized_to_global_point,
)


class StandardIterativeZoomRunner:
    """Always accept the child view instead of comparing it with the parent."""

    def __init__(
        self,
        ground_fn: Callable[[str, Image.Image], Tuple[Optional[Sequence[float]], Any]],
        config: Optional[EvidenceMonotonicZoomConfig] = None,
    ):
        self.ground_fn = ground_fn
        self.config = config or EvidenceMonotonicZoomConfig()

    def _ground(self, instruction: str, image: Image.Image):
        try:
            point, raw = self.ground_fn(instruction, image)
            if point is None or len(point) != 2:
                return None, raw
            return (
                max(0.0, min(1.0, float(point[0]))),
                max(0.0, min(1.0, float(point[1]))),
            ), raw
        except Exception as exc:
            return None, {"error": str(exc)}

    def ground_only_positive(
        self,
        instruction: str,
        image,
        out_dir=None,
        crop_source=None,
        initial_instruction: Optional[str] = None,
    ):
        del out_dir
        if isinstance(image, str):
            with Image.open(image) as opened:
                source = opened.convert("RGB")
        elif isinstance(image, Image.Image):
            source = image.convert("RGB")
        else:
            raise TypeError("image must be a path or PIL.Image")

        image_size = source.size
        # Optional guidance-confinement (opt-in): the initial grounding sees the
        # guided image + hinted instruction, but zoom crops use a clean crop
        # source + clean instruction. Defaults (None) reproduce the original
        # behaviour exactly (crop from `source`, one instruction).
        if crop_source is None:
            crop_src = source
        elif isinstance(crop_source, str):
            with Image.open(crop_source) as opened:
                crop_src = opened.convert("RGB")
        elif isinstance(crop_source, Image.Image):
            crop_src = crop_source.convert("RGB")
        else:
            raise TypeError("crop_source must be a path or PIL.Image")
        if crop_src.size != source.size:
            crop_src = source  # viewport coords must align with the grounded image
        init_instruction = (
            initial_instruction if initial_instruction is not None else instruction
        )
        viewport = [0, 0, image_size[0], image_size[1]]
        trace = {
            "method": "standard_iterative_zoom",
            "config": {
                "max_depth": self.config.max_depth,
                "shrink_ratio": self.config.shrink_ratio,
                "min_crop_size": self.config.min_crop_size,
                "center_mode": self.config.center_mode,
            },
            "steps": [],
            "grounding_calls": 0,
            "comparison_calls": 0,
            "stop_reason": "initial_grounding_failed",
            "final_point": None,
        }

        point, raw = self._ground(init_instruction, source)
        trace["grounding_calls"] += 1
        if point is None:
            trace["initial_error"] = raw
            return {
                "result": "negative",
                "point": None,
                "raw_response": json.dumps(trace, ensure_ascii=False),
            }

        incumbent = normalized_to_global_point(point, viewport, image_size)
        trace["initial_point"] = incumbent
        trace["stop_reason"] = "max_depth"

        for depth in range(1, self.config.max_depth):
            child_viewport = next_viewport(
                viewport, incumbent, image_size, self.config
            )
            if child_viewport is None:
                trace["stop_reason"] = "minimum_crop_reached"
                break
            child_image = source.crop(tuple(child_viewport)) if crop_src is source \
                else crop_src.crop(tuple(child_viewport))
            if min(child_image.size) < 4:
                trace["stop_reason"] = "degenerate_crop"
                break
            child_norm, child_raw = self._ground(instruction, child_image)
            trace["grounding_calls"] += 1
            if child_norm is None:
                trace["stop_reason"] = "child_grounding_failed"
                trace["child_error"] = child_raw
                break
            child_point = normalized_to_global_point(
                child_norm, child_viewport, image_size
            )
            trace["steps"].append({
                "depth": depth,
                "parent_point": list(incumbent),
                "child_point": child_point,
                "child_viewport": child_viewport,
                "decision": "child",
            })
            incumbent = child_point
            viewport = child_viewport

        trace["final_point"] = incumbent
        return {
            "result": "positive",
            "point": incumbent,
            "raw_response": json.dumps(trace, ensure_ascii=False),
        }
