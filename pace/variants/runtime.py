"""Standalone execution runtime for controlled method ablations."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PIL import Image

from pace.guideposts.clusterer import cluster_ui_elements
from pace.zoom.local_pace import run_local_pace
from pace.zoom.visualize import draw_soft_guidance_overlay

from .regions import build_geometric_regions
from .selectors import AllRegionScorer, RandomRegionScorer
from .variants import AblationVariant


# When soft guidance draws red boxes on the screenshot, the grounding prompt
# MUST explain what those boxes are; otherwise the overlay is unexplained visual
# noise (the model is never told the boxes mark candidate regions). This hint is
# appended to the instruction ONLY for the soft-guidance grounding call so the
# ablation measures the guidance SIGNAL, not the confound of a silent overlay.
_SOFT_GUIDANCE_HINT = (
    " The screenshot is annotated with red boxes labeled R0, R1, ... that mark "
    "the on-screen regions most likely to contain the target. Prefer looking "
    "inside these highlighted regions, but you may still click outside them if "
    "the target is clearly elsewhere."
)


@dataclass
class AblationConfig:
    cluster_k: int = 5
    top_regions: int = 3
    random_seed: int = 42
    soft_dim: bool = False
    soft_dim_factor: float = 0.45
    debug_dir: Optional[str] = None


def _parse_localization(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {"raw_response": raw}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"raw_response": raw}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {"raw_response": raw}


class AblationRuntime:
    def __init__(
        self,
        *,
        variant: AblationVariant,
        config: Optional[AblationConfig] = None,
        localizers: Dict[str, Any],
        detector_fn: Optional[Callable[[str], list]] = None,
        query_scorer=None,
    ):
        self.variant = variant
        self.config = config or AblationConfig()
        self.localizers = localizers
        self.detector_fn = detector_fn
        self.query_scorer = query_scorer
        if variant.localizer not in localizers:
            raise ValueError(f"Missing {variant.localizer!r} localizer for {variant.name}.")
        if variant.proposal == "ui" and detector_fn is None:
            raise ValueError(f"{variant.name} requires a UI detector.")
        if variant.selection == "query" and query_scorer is None:
            raise ValueError(f"{variant.name} requires a query-aware region scorer.")

    def _propose(self, image_path: str, width: int, height: int):
        if self.variant.proposal == "none":
            return []
        if self.variant.proposal == "grid":
            return build_geometric_regions(width, height, self.config.cluster_k)
        elements = self.detector_fn(image_path) or []
        return cluster_ui_elements(
            elements, width, height, k=self.config.cluster_k
        )

    def _select(self, image_path, instruction, regions, width, height, out_dir):
        if self.variant.selection == "none":
            return {"selector": "none", "selected_region_ids": []}
        if self.variant.selection == "query":
            scorer = self.query_scorer
        elif self.variant.selection == "random":
            scorer = RandomRegionScorer(self.config.random_seed)
        else:
            scorer = AllRegionScorer()
        return scorer.select_regions(
            image_path,
            instruction,
            regions,
            width,
            height,
            top_k=self.config.top_regions,
            out_dir=out_dir,
            depth=0,
        )

    def _localize(self, instruction: str, image_path: str, out_dir: Optional[str],
                  guidance_hint: Optional[str] = None,
                  crop_source=None, initial_instruction: Optional[str] = None):
        runner = self.localizers[self.variant.localizer]
        kwargs = {}
        if getattr(runner, "is_evidence_monotonic", False):
            kwargs["out_dir"] = out_dir
        if guidance_hint and getattr(runner, "supports_guidance_hint", False):
            kwargs["guidance_hint"] = guidance_hint
        # Only forward guidance-confinement args when explicitly requested; when
        # left None the localizer keeps its original single-image/instruction
        # behaviour, so the default ablation runs are byte-for-byte unchanged.
        if crop_source is not None:
            kwargs["crop_source"] = crop_source
        if initial_instruction is not None:
            kwargs["initial_instruction"] = initial_instruction
        return runner.ground_only_positive(instruction, image_path, **kwargs) or {}

    def _trace(self, regions, selection, localization, point, extra=None):
        trace = {
            "method": "soft_emz",
            "variant": self.variant.name,
            "proposal": self.variant.proposal,
            "selection": self.variant.selection,
            "guidance": self.variant.guidance,
            "localizer": self.variant.localizer,
            "config": {
                "cluster_k": self.config.cluster_k,
                "top_regions": self.config.top_regions,
                "random_seed": self.config.random_seed,
                "soft_dim": self.config.soft_dim,
                "soft_dim_factor": self.config.soft_dim_factor,
            },
            "regions": regions,
            "selected_region_ids": selection.get("selected_region_ids", []),
            "region_selection": selection,
            "localization": _parse_localization(localization.get("raw_response")),
            "final_point": point,
        }
        if extra:
            trace.update(extra)
        return trace

    def run_sample(self, image_path: str, instruction: str, sample_id: str):
        with Image.open(image_path) as image:
            width, height = image.size

        if self.config.debug_dir:
            workspace = os.path.join(self.config.debug_dir, str(sample_id))
            os.makedirs(workspace, exist_ok=True)
            return self._run(image_path, instruction, width, height, workspace)

        with tempfile.TemporaryDirectory(prefix="ablation_") as workspace:
            return self._run(image_path, instruction, width, height, workspace)

    def _run(self, image_path, instruction, width, height, workspace):
        regions = self._propose(image_path, width, height)
        selection = self._select(
            image_path, instruction, regions, width, height, workspace
        ) if regions else {"selector": "none", "selected_region_ids": []}
        selected_ids = [
            int(rid) for rid in selection.get("selected_region_ids", [])
            if any(int(r["cluster_id"]) == int(rid) for r in regions)
        ]
        selection = dict(selection)
        selection["selected_region_ids"] = selected_ids

        # Proposal failure degrades to the chosen localizer on the original image.
        target_image = image_path
        localize_instruction = instruction
        guidance_hint = None
        crop_source_arg = None
        initial_instruction_arg = None
        extra = {}
        if regions and selected_ids and self.variant.guidance == "soft":
            target_image = str(Path(workspace) / "guided.png")
            draw_soft_guidance_overlay(
                image_path,
                regions,
                selected_ids,
                target_image,
                dim=self.config.soft_dim,
                dim_factor=self.config.soft_dim_factor,
            )
            # Tell the model what the freshly drawn red boxes mean. Localizers
            # that support a dedicated hint channel receive it separately (it is
            # placed in their system prompt) so the task instruction stays clean;
            # otherwise fall back to appending the hint to the instruction.
            extra["guidance_prompt"] = _SOFT_GUIDANCE_HINT.strip()
            runner = self.localizers[self.variant.localizer]
            _force_inline = os.environ.get("PACE_HINT_INLINE", "").strip() == "1"
            _initial_only = (
                os.environ.get("PACE_GUIDE_INITIAL_ONLY", "").strip() == "1"
                and self.variant.localizer in ("standard_zoom", "emz")
            )
            if _initial_only:
                # Confine the guidance overlay + hint to the initial full-image
                # grounding: every zoom crop is taken from the CLEAN original
                # screenshot and grounded with the CLEAN instruction. This
                # removes the confound where red-box pixels leak into crops and
                # a stale "look at R0/R1" hint contradicts the cropped view.
                initial_instruction_arg = instruction + _SOFT_GUIDANCE_HINT
                crop_source_arg = image_path
                localize_instruction = instruction
                extra["guide_initial_only"] = True
            elif getattr(runner, "supports_guidance_hint", False) and not _force_inline:
                guidance_hint = _SOFT_GUIDANCE_HINT.strip()
            else:
                localize_instruction = instruction + _SOFT_GUIDANCE_HINT
        elif regions and selected_ids and self.variant.guidance == "hard":
            region_by_id = {int(r["cluster_id"]): r for r in regions}
            selected_boxes = [region_by_id[rid]["bbox"] for rid in selected_ids]
            selected_bbox = [
                min(box[0] for box in selected_boxes),
                min(box[1] for box in selected_boxes),
                max(box[2] for box in selected_boxes),
                max(box[3] for box in selected_boxes),
            ]
            runner = self.localizers[self.variant.localizer]

            def predict(crop_path, text):
                kwargs = {"out_dir": workspace} if getattr(
                    runner, "is_evidence_monotonic", False
                ) else {}
                return runner.ground_only_positive(text, crop_path, **kwargs)

            local = run_local_pace(
                image_path,
                instruction,
                selected_bbox,
                predict,
                out_dir=workspace,
                tag="hard_crop",
            )
            point = local.get("global_point")
            localization = {
                "result": "positive" if point is not None else "negative",
                "point": point,
                "raw_response": local.get("raw_response", ""),
            }
            extra["hard_crop"] = {
                key: value for key, value in local.items() if key != "raw_response"
            }
            trace = self._trace(regions, selection, localization, point, extra)
            return {
                "result": localization["result"],
                "point": point,
                "raw_response": json.dumps(trace, ensure_ascii=False, default=str),
            }

        localization = self._localize(
            localize_instruction, target_image, workspace, guidance_hint,
            crop_source=crop_source_arg, initial_instruction=initial_instruction_arg,
        )
        point = localization.get("point")
        trace = self._trace(regions, selection, localization, point, extra)
        return {
            "result": localization.get(
                "result", "positive" if point is not None else "negative"
            ),
            "point": list(point) if point is not None else None,
            "raw_response": json.dumps(trace, ensure_ascii=False, default=str),
        }
