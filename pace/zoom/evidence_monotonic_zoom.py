"""Evidence-monotonic zooming for training-free GUI grounding."""

from __future__ import annotations

import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


@dataclass
class EvidenceMonotonicZoomConfig:
    max_depth: int = 3
    shrink_ratio: float = 0.5
    min_crop_size: int = 768
    comparison_crop_size: int = 384
    context_max_side: int = 1024
    center_mode: str = "clip"
    # Decision-policy ablation: "evidence" is the full arbitration; "always_child"
    # removes it (every deeper crop overwrites the parent, no comparison calls),
    # i.e. naive iterative zoom on the same crop schedule.
    decision_policy: str = "evidence"

    def __post_init__(self) -> None:
        if self.max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if not 0.0 < self.shrink_ratio < 1.0:
            raise ValueError("shrink_ratio must be in (0, 1)")
        if self.min_crop_size < 1:
            raise ValueError("min_crop_size must be positive")
        if self.comparison_crop_size < 1:
            raise ValueError("comparison_crop_size must be positive")
        if self.context_max_side < 1:
            raise ValueError("context_max_side must be positive")
        if self.center_mode not in {"shift", "clip", "shrink"}:
            raise ValueError("center_mode must be shift, clip, or shrink")
        if self.decision_policy not in {"evidence", "always_child"}:
            raise ValueError("decision_policy must be evidence or always_child")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalized_to_global_point(
    point: Sequence[float],
    viewport: Sequence[int],
    image_size: Tuple[int, int],
) -> List[int]:
    """Map normalized coordinates in ``viewport`` to full-image pixels."""
    x1, y1, x2, y2 = viewport
    image_width, image_height = image_size
    local_x = _clamp(float(point[0]), 0.0, 1.0)
    local_y = _clamp(float(point[1]), 0.0, 1.0)
    global_x = int(round(x1 + local_x * (x2 - x1)))
    global_y = int(round(y1 + local_y * (y2 - y1)))
    return [
        int(_clamp(global_x, 0, max(0, image_width - 1))),
        int(_clamp(global_y, 0, max(0, image_height - 1))),
    ]


def _bounded_box(
    parent: Sequence[int],
    center: Sequence[int],
    target_width: int,
    target_height: int,
    mode: str,
) -> List[int]:
    px1, py1, px2, py2 = parent
    cx, cy = center
    target_width = min(target_width, px2 - px1)
    target_height = min(target_height, py2 - py1)

    x1 = int(round(cx - target_width / 2))
    y1 = int(round(cy - target_height / 2))
    x2 = x1 + target_width
    y2 = y1 + target_height

    if mode == "clip":
        return [max(px1, x1), max(py1, y1), min(px2, x2), min(py2, y2)]

    if mode == "shrink":
        half_width = min(cx - px1, px2 - cx, target_width / 2)
        half_height = min(cy - py1, py2 - cy, target_height / 2)
        x1 = int(round(cx - max(1, half_width)))
        x2 = int(round(cx + max(1, half_width)))
        y1 = int(round(cy - max(1, half_height)))
        y2 = int(round(cy + max(1, half_height)))
        return [max(px1, x1), max(py1, y1), min(px2, x2), min(py2, y2)]

    if x1 < px1:
        x2 += px1 - x1
        x1 = px1
    if y1 < py1:
        y2 += py1 - y1
        y1 = py1
    if x2 > px2:
        x1 -= x2 - px2
        x2 = px2
    if y2 > py2:
        y1 -= y2 - py2
        y2 = py2
    return [max(px1, x1), max(py1, y1), min(px2, x2), min(py2, y2)]


def next_viewport(
    current_viewport: Sequence[int],
    center: Sequence[int],
    image_size: Tuple[int, int],
    config: EvidenceMonotonicZoomConfig,
) -> Optional[List[int]]:
    """Return the next nested viewport, or ``None`` when it cannot shrink."""
    del image_size  # The current viewport is already bounded by the full image.
    x1, y1, x2, y2 = current_viewport
    width, height = x2 - x1, y2 - y1
    target_width = min(width, max(int(round(width * config.shrink_ratio)), config.min_crop_size))
    target_height = min(height, max(int(round(height * config.shrink_ratio)), config.min_crop_size))
    if target_width == width and target_height == height:
        return None
    viewport = _bounded_box(
        current_viewport,
        center,
        target_width,
        target_height,
        config.center_mode,
    )
    if viewport[2] <= viewport[0] or viewport[3] <= viewport[1]:
        return None
    return viewport


def _font(size: int = 22):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_marker(draw: ImageDraw.ImageDraw, point, color, label, radius=10):
    x, y = point
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=4)
    draw.line((x - radius - 4, y, x + radius + 4, y), fill=color, width=3)
    draw.line((x, y - radius - 4, x, y + radius + 4), fill=color, width=3)
    draw.text((x + radius + 4, y - radius), label, fill=color, font=_font())


def _matched_crop(image: Image.Image, point, crop_size: int):
    width, height = image.size
    side_width = min(crop_size, width)
    side_height = min(crop_size, height)
    box = _bounded_box(
        [0, 0, width, height], point, side_width, side_height, "shift"
    )
    crop = image.crop(tuple(box))
    local_point = [point[0] - box[0], point[1] - box[1]]
    return crop, local_point


def render_parent_child_evidence(
    image: Image.Image,
    parent_point: Sequence[int],
    child_point: Sequence[int],
    out_dir: str,
    tag: str,
    crop_size: int = 384,
    context_max_side: int = 1024,
) -> List[str]:
    """Render global context and equal-scale marked crops for arbitration."""
    os.makedirs(out_dir, exist_ok=True)

    overview = image.convert("RGB").copy()
    original_width, original_height = overview.size
    overview.thumbnail((context_max_side, context_max_side), Image.Resampling.LANCZOS)
    scale_x = overview.width / original_width
    scale_y = overview.height / original_height
    overview_draw = ImageDraw.Draw(overview)
    _draw_marker(
        overview_draw,
        [int(round(parent_point[0] * scale_x)), int(round(parent_point[1] * scale_y))],
        "#1f77ff",
        "PARENT",
    )
    _draw_marker(
        overview_draw,
        [int(round(child_point[0] * scale_x)), int(round(child_point[1] * scale_y))],
        "#ff3b30",
        "CHILD",
    )
    overview_path = os.path.join(out_dir, f"{tag}_overview.png")
    overview.save(overview_path)

    paths = [overview_path]
    for name, point, color in (
        ("parent", parent_point, "#1f77ff"),
        ("child", child_point, "#ff3b30"),
    ):
        crop, local_point = _matched_crop(image.convert("RGB"), point, crop_size)
        _draw_marker(ImageDraw.Draw(crop), local_point, color, name.upper())
        path = os.path.join(out_dir, f"{tag}_{name}.png")
        crop.save(path)
        paths.append(path)
    return paths


def _parse_json_object(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, ValueError):
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def _comparison_prompt(instruction: str) -> str:
    return (
        "You are deciding whether a deeper GUI zoom produced a better click "
        "target than its parent view. Image 1 shows both candidates in the full "
        "interface. Image 2 is the PARENT candidate and Image 3 is the CHILD "
        "candidate at exactly the same pixel scale. Each candidate click is "
        "marked by a crosshair. Use only visible semantic and spatial evidence.\n\n"
        f'Instruction: "{instruction}"\n\n'
        "Return JSON only:\n"
        '{"decision": "parent" | "child" | "same_target" | "undecidable", '
        '"evidence": "one short visible reason"}\n\n'
        "Use same_target only when both crosshairs clearly refer to the same UI "
        "element and the child is a finer localization of it."
    )


# --------------------------------------------------------------------------- #
#  Order/label-bias controlled arbitration (neutral A/B labels, random order)
# --------------------------------------------------------------------------- #
def _neutral_comparison_prompt(instruction: str) -> str:
    """Neutral variant: no role labels and no zoom-depth hint, so the model
    cannot prefer a candidate for positional or terminological reasons."""
    return (
        "You are choosing which of two candidate clicks better matches the "
        "instruction. Image 1 shows both candidates in the full interface. "
        "Image 2 is Candidate A and Image 3 is Candidate B, rendered at "
        "exactly the same pixel scale. Each candidate click is marked by a "
        "crosshair. Use only visible semantic and spatial evidence.\n\n"
        f'Instruction: "{instruction}"\n\n'
        "Return JSON only:\n"
        '{"decision": "A" | "B" | "same_target" | "undecidable", '
        '"evidence": "one short visible reason"}\n\n'
        "Use same_target only when both crosshairs clearly refer to the same "
        "UI element."
    )


def render_neutral_evidence(
    image: Image.Image,
    point_a: Sequence[int],
    point_b: Sequence[int],
    out_dir: str,
    tag: str,
    crop_size: int = 384,
    context_max_side: int = 1024,
) -> List[str]:
    """Same rendering as render_parent_child_evidence, but candidates carry
    slot labels A/B and slot colors, decoupled from the parent/child roles."""
    os.makedirs(out_dir, exist_ok=True)
    overview = image.convert("RGB").copy()
    original_width, original_height = overview.size
    overview.thumbnail((context_max_side, context_max_side), Image.Resampling.LANCZOS)
    scale_x = overview.width / original_width
    scale_y = overview.height / original_height
    overview_draw = ImageDraw.Draw(overview)
    for label, point, color in (("A", point_a, "#1f77ff"), ("B", point_b, "#ff3b30")):
        _draw_marker(
            overview_draw,
            [int(round(point[0] * scale_x)), int(round(point[1] * scale_y))],
            color,
            label,
        )
    overview_path = os.path.join(out_dir, f"{tag}_overview.png")
    overview.save(overview_path)

    paths = [overview_path]
    for label, point, color in (("a", point_a, "#1f77ff"), ("b", point_b, "#ff3b30")):
        crop, local_point = _matched_crop(image.convert("RGB"), point, crop_size)
        _draw_marker(ImageDraw.Draw(crop), local_point, color, label.upper())
        path = os.path.join(out_dir, f"{tag}_{label}.png")
        crop.save(path)
        paths.append(path)
    return paths


@contextmanager
def _workspace(out_dir: Optional[str]):
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        yield out_dir
        return
    with tempfile.TemporaryDirectory(prefix="evidence_monotonic_zoom_") as path:
        yield path


class EvidenceMonotonicZoomRunner:
    """Zoom only when a deeper child is supported over its parent."""

    is_evidence_monotonic = True

    def __init__(
        self,
        ground_fn: Callable[[str, Image.Image], Tuple[Optional[Sequence[float]], Any]],
        vlm_call: Optional[Callable[[str, List[str]], str]],
        config: Optional[EvidenceMonotonicZoomConfig] = None,
        debug: bool = False,
        comparison_fn: Optional[Callable] = None,
    ):
        self.ground_fn = ground_fn
        self.vlm_call = vlm_call
        self.config = config or EvidenceMonotonicZoomConfig()
        self.debug = debug
        self.comparison_fn = comparison_fn

    def _ground(self, instruction: str, image: Image.Image):
        try:
            point, raw = self.ground_fn(instruction, image)
        except Exception as exc:
            return None, {"error": str(exc)}
        if point is None or len(point) != 2:
            return None, raw
        try:
            return (
                _clamp(float(point[0]), 0.0, 1.0),
                _clamp(float(point[1]), 0.0, 1.0),
            ), raw
        except (TypeError, ValueError):
            return None, raw

    def _compare_neutral(
        self,
        source: Image.Image,
        instruction: str,
        parent_point: Sequence[int],
        child_point: Sequence[int],
        out_dir: str,
        depth: int,
    ) -> Dict[str, Any]:
        """Neutral-label arbitration with deterministic order randomization.

        Enabled by PACE_EMZ_NEUTRAL_LABELS=1. Candidates are presented as
        A/B with slot colors; whether the parent occupies slot A is decided by
        a seed-free hash of the comparison identity, so runs are reproducible.
        With PACE_EMZ_ORDER_AUDIT=1 every comparison is also
        queried in the swapped order (extra VLM call, audit-only) to measure
        order-swap consistency; the primary order still drives the pipeline.
        """
        import zlib

        key = f"{depth}|{parent_point}|{child_point}"
        parent_first = (zlib.crc32(key.encode("utf-8")) & 1) == 0

        def ask(p_first: bool, tag_suffix: str) -> Dict[str, Any]:
            point_a, point_b = (
                (parent_point, child_point) if p_first else (child_point, parent_point)
            )
            paths = render_neutral_evidence(
                source, point_a, point_b, out_dir,
                tag=f"depth_{depth}{tag_suffix}",
                crop_size=self.config.comparison_crop_size,
                context_max_side=self.config.context_max_side,
            )
            raw = self.vlm_call(_neutral_comparison_prompt(instruction), paths)
            parsed = _parse_json_object(raw) or {}
            raw_decision = str(parsed.get("decision", "")).strip()
            token = raw_decision.upper().replace("CANDIDATE", "").strip()
            if token in ("A", "B"):
                mapped = ("parent" if (token == "A") == p_first else "child")
            elif raw_decision.lower() in ("same_target", "undecidable"):
                mapped = raw_decision.lower()
            else:
                mapped = "undecidable"
            return {"mapped": mapped, "raw_decision": raw_decision or "unparsed",
                    "evidence": str(parsed.get("evidence", ""))}

        try:
            primary = ask(parent_first, "")
        except Exception as exc:
            return {"decision": "undecidable",
                    "evidence": "comparison call failed", "error": str(exc)}
        result = {
            "decision": primary["mapped"],
            "evidence": primary["evidence"],
            "neutral_labels": True,
            "presented_order": "parent_first" if parent_first else "child_first",
            "decision_raw": primary["raw_decision"],
        }
        if os.environ.get("PACE_EMZ_ORDER_AUDIT", "").strip() == "1":
            try:
                swapped = ask(not parent_first, "_swap")
                result["order_audit"] = {
                    "swapped_decision": swapped["mapped"],
                    "swapped_raw": swapped["raw_decision"],
                    "consistent": swapped["mapped"] == primary["mapped"],
                }
            except Exception as exc:
                result["order_audit"] = {"error": str(exc)}
        return result

    def _compare(
        self,
        source: Image.Image,
        instruction: str,
        parent_point: Sequence[int],
        child_point: Sequence[int],
        out_dir: str,
        depth: int,
    ) -> Dict[str, Any]:
        if self.comparison_fn is not None:
            return self.comparison_fn(
                source=source,
                instruction=instruction,
                parent_point=parent_point,
                child_point=child_point,
                out_dir=out_dir if self.debug else None,
                depth=depth,
            )
        if os.environ.get("PACE_EMZ_NEUTRAL_LABELS", "").strip() == "1":
            return self._compare_neutral(
                source, instruction, parent_point, child_point, out_dir, depth
            )
        paths = render_parent_child_evidence(
            source,
            parent_point,
            child_point,
            out_dir,
            tag=f"depth_{depth}",
            crop_size=self.config.comparison_crop_size,
            context_max_side=self.config.context_max_side,
        )
        try:
            raw = self.vlm_call(_comparison_prompt(instruction), paths)
        except Exception as exc:
            return {
                "decision": "undecidable",
                "evidence": "comparison call failed",
                "error": str(exc),
            }
        parsed = _parse_json_object(raw)
        decision = parsed.get("decision") if parsed else None
        if decision not in {"parent", "child", "same_target", "undecidable"}:
            decision = "undecidable"
        return {
            "decision": decision,
            "evidence": str(parsed.get("evidence", "")) if parsed else "",
        }

    def ground_only_positive(
        self,
        instruction: str,
        image,
        out_dir: Optional[str] = None,
        crop_source=None,
        initial_instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        if isinstance(image, str):
            with Image.open(image) as opened:
                source = opened.convert("RGB")
        elif isinstance(image, Image.Image):
            source = image.convert("RGB")
        else:
            raise TypeError("image must be a path or PIL.Image")

        image_size = source.size
        # Optional guidance-confinement (opt-in): the initial grounding sees the
        # guided image + hinted instruction, but zoom crops and arbitration use a
        # clean crop source + clean instruction. Defaults (None) reproduce the
        # original behaviour exactly (crop from `source`, one instruction).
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
        full_viewport = [0, 0, image_size[0], image_size[1]]
        trace: Dict[str, Any] = {
            "method": "evidence_monotonic_zoom",
            "config": {
                "max_depth": self.config.max_depth,
                "shrink_ratio": self.config.shrink_ratio,
                "min_crop_size": self.config.min_crop_size,
                "comparison_crop_size": self.config.comparison_crop_size,
                "context_max_side": self.config.context_max_side,
                "center_mode": self.config.center_mode,
                "decision_policy": self.config.decision_policy,
            },
            "steps": [],
            "grounding_calls": 0,
            "comparison_calls": 0,
            "stop_reason": "initial_grounding_failed",
            "final_point": None,
        }

        initial_normalized, initial_raw = self._ground(init_instruction, source)
        trace["grounding_calls"] += 1
        if initial_normalized is None:
            trace["initial_error"] = initial_raw
            return {
                "result": "negative",
                "point": None,
                "raw_response": json.dumps(trace, ensure_ascii=False),
            }

        incumbent = normalized_to_global_point(
            initial_normalized, full_viewport, image_size
        )
        current_viewport = full_viewport
        trace["initial_point"] = incumbent
        trace["stop_reason"] = "max_depth"

        with _workspace(out_dir) as root:
            for depth in range(1, self.config.max_depth):
                child_viewport = next_viewport(
                    current_viewport, incumbent, image_size, self.config
                )
                if child_viewport is None:
                    trace["stop_reason"] = "minimum_crop_reached"
                    break

                child_image = source.crop(tuple(child_viewport)) if crop_src is source \
                    else crop_src.crop(tuple(child_viewport))
                if min(child_image.size) < 4:
                    trace["stop_reason"] = "degenerate_crop"
                    break

                child_normalized, child_raw = self._ground(instruction, child_image)
                trace["grounding_calls"] += 1
                if child_normalized is None:
                    trace["stop_reason"] = "child_grounding_failed"
                    trace["child_error"] = child_raw
                    break
                child_point = normalized_to_global_point(
                    child_normalized, child_viewport, image_size
                )

                if self.config.decision_policy == "always_child":
                    # Ablation: no arbitration; the deeper prediction always wins
                    # and no comparison VLM call is spent.
                    comparison = {
                        "decision": "child",
                        "evidence": "arbitration disabled (always_child)",
                    }
                else:
                    comparison = self._compare(
                        crop_src,
                        instruction,
                        incumbent,
                        child_point,
                        root,
                        depth,
                    )
                    trace["comparison_calls"] += 1
                    audit = comparison.get("order_audit")
                    if audit and "error" not in audit:
                        trace["comparison_calls"] += 1  # audit-only extra call
                decision = comparison["decision"]
                step = {
                    "depth": depth,
                    "parent_point": list(incumbent),
                    "child_point": child_point,
                    "child_viewport": child_viewport,
                    "decision": decision,
                    "evidence": comparison.get("evidence", ""),
                }
                for extra in ("neutral_labels", "presented_order",
                              "decision_raw", "order_audit"):
                    if extra in comparison:
                        step[extra] = comparison[extra]
                if "error" in comparison:
                    step["error"] = comparison["error"]
                trace["steps"].append(step)

                if decision in {"child", "same_target"}:
                    incumbent = child_point
                    current_viewport = child_viewport
                    continue
                trace["stop_reason"] = (
                    "parent_retained"
                    if decision == "parent"
                    else "comparison_undecidable"
                )
                break

        trace["final_point"] = list(incumbent)
        if self.debug:
            print(
                "[EMZ] "
                f"grounding_calls={trace['grounding_calls']} "
                f"comparison_calls={trace['comparison_calls']} "
                f"stop={trace['stop_reason']} point={incumbent}"
            )
        return {
            "result": "positive",
            "point": list(incumbent),
            "raw_response": json.dumps(trace, ensure_ascii=False),
        }
