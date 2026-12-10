"""Explicit routing between reproducible region-selection variants."""

from __future__ import annotations

from typing import Callable


REGION_SELECTORS = ("legacy_json", "json_coordinate", "cyclic_action")
DEFAULT_REGION_SELECTOR = "json_coordinate"


def validate_region_selector(selector: str, cluster_vlm_backend: str) -> None:
    if selector not in REGION_SELECTORS:
        raise ValueError(
            f"Unknown region selector {selector!r}; choose from "
            f"{', '.join(REGION_SELECTORS)}."
        )
    if selector == "cyclic_action" and cluster_vlm_backend != "reuse":
        raise ValueError(
            "cyclic_action requires --cluster_vlm_backend reuse."
        )


def build_region_selector(
    *,
    selector: str,
    cluster_vlm_backend: str,
    backend_name: str,
    backend,
    vlm_call: Callable | None,
):
    validate_region_selector(selector, cluster_vlm_backend)

    if selector == "cyclic_action":
        from pace.zoom.spatial_grounding import ActionNativeRegionScorer

        return ActionNativeRegionScorer(backend.infer_norm_point)

    from pace.guideposts.scorers import (
        CoordinateRegionScorer,
        GroundingRegionScorer,
        VLMRegionScorer,
    )

    if selector == "json_coordinate":
        return VLMRegionScorer(
            vlm_call=vlm_call,
            fallback_scorer=CoordinateRegionScorer(
                backend.infer_norm_point,
                selector_name="json_coordinate",
            ),
            selector_name="json_coordinate",
        )

    if cluster_vlm_backend == "reuse" and backend_name == "gta1_vllm":
        return GroundingRegionScorer(backend.model)
    return VLMRegionScorer(
        vlm_call=vlm_call,
        heuristic_fallback=True,
    )
