"""Recursive cluster search for UI grounding — path-based beam search.

Implements true beam search with independent paths (NOT union-based):
  1. Each path maintains its own working set of elements and trace.
  2. At each depth, every active path is independently expanded:
     - Cluster the path's elements via KMeans
     - Scorer selects top clusters
     - Each selected cluster spawns a NEW independent path
  3. All new paths are scored and the global top-N are kept.
  4. Paths that reach a stopping condition produce a candidate via
     element selection and are removed from the active set.
  5. The best candidate across all finished paths is returned.

Scoring is pluggable via BaseClusterScorer (see scorers.py):
  - VLMClusterScorer: the production method (crop + VLM prompt)
  - HeuristicClusterScorer: smoke-test fallback (position keywords)
"""

import json
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from pace.guideposts.clusterer import cluster_ui_elements
from pace.guideposts.scorers import BaseClusterScorer, HeuristicClusterScorer
from pace.zoom.local_pace import run_local_pace


# ===========================================================================
# Config
# ===========================================================================

@dataclass
class ClusterSearchConfig:
    """Configuration for recursive cluster search."""
    k: int = 5                   # KMeans cluster count per level
    max_depth: int = 2           # Maximum recursion depth
    beam_size: int = 2           # Global top-N paths to keep per level
    stop_num_elements: int = 8   # Stop recursing when path has ≤ this many elements


@dataclass
class SearchPath:
    """One independent beam search path."""
    elements: List[dict]
    trace: List[dict]
    score: float = 1.0


# ===========================================================================
# Public API
# ===========================================================================

def run_cluster_search(
    image_path: str,
    instruction: str,
    elements: List[dict],
    image_width: int,
    image_height: int,
    config: ClusterSearchConfig,
    scorer: Optional[BaseClusterScorer] = None,
    out_dir: Optional[str] = None,
) -> dict:
    """Run path-based beam search to find a target UI element.

    Args:
        image_path: Path to the screenshot (used by scorer for crop generation).
        instruction: Natural-language description of the target UI element.
        elements: Full list of detected element dicts.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        config: Search hyperparameters.
        scorer: Scoring strategy. Defaults to HeuristicClusterScorer if None.
        out_dir: Optional output directory for debug artifacts.

    Returns:
        {
            "instruction": str,
            "selected_element": {...} or None,
            "click_point": [x, y] or None,
            "candidates": [
                {
                    "path_score": float,
                    "selected_element": {...},
                    "click_point": [x, y],
                    "trace": [...]
                },
                ...
            ]
        }
    """
    if scorer is None:
        scorer = HeuristicClusterScorer()

    # Initialize root path with all elements
    root_path = SearchPath(elements=list(elements), trace=[], score=1.0)
    candidates = []

    _beam_search(
        image_path=image_path,
        instruction=instruction,
        paths=[root_path],
        image_width=image_width,
        image_height=image_height,
        config=config,
        scorer=scorer,
        out_dir=out_dir,
        current_depth=0,
        candidates=candidates,
    )

    # Select best candidate
    best = None
    if candidates:
        candidates.sort(key=lambda c: c["path_score"], reverse=True)
        best = candidates[0]

    selected_element = best["selected_element"] if best else None
    click_point = None
    if selected_element is not None:
        x1, y1, x2, y2 = selected_element["bbox"]
        click_point = [round((x1 + x2) / 2), round((y1 + y2) / 2)]

    return {
        "instruction": instruction,
        "image_path": image_path,
        "selected_element": selected_element,
        "click_point": click_point,
        "candidates": candidates,
    }


# ===========================================================================
# Internal beam search
# ===========================================================================

def _beam_search(
    image_path: str,
    instruction: str,
    paths: List[SearchPath],
    image_width: int,
    image_height: int,
    config: ClusterSearchConfig,
    scorer: BaseClusterScorer,
    out_dir: Optional[str],
    current_depth: int,
    candidates: List[dict],
) -> None:
    """Recursive beam search maintaining independent paths."""
    if not paths:
        return

    new_paths: List[SearchPath] = []

    for path in paths:
        # ---- Check if path should stop ----
        if len(path.elements) <= config.stop_num_elements:
            _finish_path(path, image_path, instruction, image_width,
                         image_height, scorer, out_dir, current_depth,
                         candidates, "few_elements")
            continue

        if current_depth >= config.max_depth:
            _finish_path(path, image_path, instruction, image_width,
                         image_height, scorer, out_dir, current_depth,
                         candidates, "max_depth")
            continue

        # ---- 1. Cluster this path's elements ----
        clusters = cluster_ui_elements(
            elements=path.elements,
            image_width=image_width,
            image_height=image_height,
            k=config.k,
        )

        if not clusters:
            _finish_path(path, image_path, instruction, image_width,
                         image_height, scorer, out_dir, current_depth,
                         candidates, "no_clusters")
            continue

        # ---- 2. Score clusters and select top beam_size ----
        cluster_result = scorer.select_clusters(
            image_path=image_path,
            instruction=instruction,
            clusters=clusters,
            elements=path.elements,
            image_width=image_width,
            image_height=image_height,
            beam_size=config.beam_size,
            out_dir=out_dir,
            depth=current_depth,
        )
        selected_ids = cluster_result["selected_cluster_ids"]
        cluster_scores = _extract_cluster_scores(cluster_result, selected_ids)

        path.trace.append({
            "depth": current_depth,
            "num_elements": len(path.elements),
            "candidate_clusters": clusters,
            "selected_cluster_ids": selected_ids,
            "reason": cluster_result["reason"],
        })

        # ---- 3. Spawn new independent paths (one per selected cluster) ----
        for cid in selected_ids:
            child_elements = [
                el for el in path.elements if el["element_id"] in
                _get_cluster_element_ids(clusters, cid)
            ]
            if not child_elements:
                continue

            child_score = path.score * cluster_scores.get(cid, 1.0)
            new_paths.append(SearchPath(
                elements=child_elements,
                trace=list(path.trace),
                score=child_score,
            ))

    # ---- 4. Keep global top beam_size paths ----
    new_paths.sort(key=lambda p: p.score, reverse=True)
    new_paths = new_paths[:config.beam_size]

    # ---- 5. Recurse ----
    if new_paths:
        _beam_search(
            image_path=image_path,
            instruction=instruction,
            paths=new_paths,
            image_width=image_width,
            image_height=image_height,
            config=config,
            scorer=scorer,
            out_dir=out_dir,
            current_depth=current_depth + 1,
            candidates=candidates,
        )


def _finish_path(
    path: SearchPath,
    image_path: str,
    instruction: str,
    image_width: int,
    image_height: int,
    scorer: BaseClusterScorer,
    out_dir: Optional[str],
    current_depth: int,
    candidates: List[dict],
    stop_reason: str,
) -> None:
    """Finish a path: select element and add to candidates."""
    sel_result = scorer.select_element(
        image_path=image_path,
        instruction=instruction,
        candidate_elements=path.elements,
        image_width=image_width,
        image_height=image_height,
        out_dir=out_dir,
        depth=current_depth,
    )

    path.trace.append({
        "depth": current_depth,
        "num_elements": len(path.elements),
        "candidate_clusters": [],
        "selected_cluster_ids": [],
        "reason": f"Stopping ({stop_reason}). {sel_result['reason']}",
    })

    selected = sel_result["selected_element"]
    x1, y1, x2, y2 = selected["bbox"]
    candidates.append({
        "path_score": path.score,
        "selected_element": selected,
        "click_point": [round((x1 + x2) / 2), round((y1 + y2) / 2)],
        "trace": path.trace,
    })


def _extract_cluster_scores(
    cluster_result: dict, selected_ids: List[int]
) -> Dict[int, float]:
    """Extract per-cluster scores from scorer output for path ranking.

    Tries heuristic format first, then VLM answerability.
    Falls back to 1.0 for all clusters.
    """
    scores: Dict[int, float] = {}
    details = cluster_result.get("details", {})

    # Heuristic format: {"scores": [{"cluster_id": 0, "score": 1.5}, ...]}
    if isinstance(details, dict) and "scores" in details:
        for item in details["scores"]:
            scores[item["cluster_id"]] = float(item["score"])

    # VLM format: no per-cluster scores; use 1.0
    if not scores:
        for cid in selected_ids:
            scores[cid] = 1.0

    return scores


def _get_cluster_element_ids(clusters: List[dict], cluster_id: int) -> set:
    """Get the set of element_ids belonging to a specific cluster."""
    for cl in clusters:
        if cl["cluster_id"] == cluster_id:
            return set(cl.get("element_ids", []))
    return set()


# ===========================================================================
# Region-guided PACE (insight 2 + 3 + 5)
# ===========================================================================

def run_region_guided_pace(
    image_path: str,
    instruction: str,
    elements: List[dict],
    image_width: int,
    image_height: int,
    pace_predict_fn,
    region_scorer=None,
    verifier=None,
    fallback_predict_fn=None,
    top_regions: int = 2,
    k: int = 5,
    region_padding: int = 0,
    out_dir: Optional[str] = None,
) -> dict:
    """Region-guided PACE: propose regions, then PACE + verify + backtrack.

    Pipeline (single-level region proposal, no recursion):
      1. Cluster detected elements into candidate regions.
      2. region_scorer selects the top-k regions.
      3. For each selected region (in order): crop it, run PACE free
         coordinate regression inside the crop, map back to a global point,
         then verify. On verification success, return immediately.
      4. If all selected regions fail verification, fall back to full-image
         PACE (if fallback_predict_fn is provided), else the first
         predicted point, else None.

    Key differences from run_cluster_search:
      - Detection/clustering only PROPOSE regions; they never decide the click.
      - The click comes from PACE regression, NOT selected_element center.

    Args:
        pace_predict_fn: Callable(crop_path, instruction) -> dict with
            {"point": [x_px, y_px] | None, ...} in CROP-LOCAL pixel coords.
        region_scorer: Object with .select_regions(...); defaults to a
            heuristic VLMRegionScorer(vlm_call=None).
        verifier: Object with .verify(...); if None, predictions are accepted
            (equivalent to disabling verification/backtracking).
        fallback_predict_fn: Callable(image_path, instruction) -> dict with
            {"point": [x_px, y_px] | None, ...} in FULL-IMAGE pixel coords.

    Returns:
        {
            "instruction", "image_path",
            "regions": [...],
            "region_selection": {...},
            "attempts": [ {region_id, region_bbox, local_point, global_point,
                           verification, accepted}, ... ],
            "final": {"click_point", "source", "region_id"},
            "click_point": [x, y] | None,
        }
    """
    if region_scorer is None:
        from pace.guideposts.scorers import VLMRegionScorer
        region_scorer = VLMRegionScorer(vlm_call=None)

    result = {
        "instruction": instruction,
        "image_path": image_path,
        "regions": [],
        "region_selection": {},
        "attempts": [],
        "final": {"click_point": None, "source": "none", "verified": False, "region_id": None},
        "click_point": None,
    }

    def _do_fallback():
        if fallback_predict_fn is None:
            return
        pred = fallback_predict_fn(image_path, instruction) or {}
        pt = pred.get("point")
        if pt is not None and len(pt) == 2:
            cp = [int(round(pt[0])), int(round(pt[1]))]
            result["final"] = {"click_point": cp, "source": "fallback_full_pace",
                               "verified": False, "region_id": None}
            result["click_point"] = cp

    # 1. Cluster into regions
    regions = cluster_ui_elements(elements, image_width, image_height, k=k)
    result["regions"] = regions
    if not regions:
        _do_fallback()
        return result

    # 2. Select top-k regions
    selection = region_scorer.select_regions(
        image_path=image_path,
        instruction=instruction,
        regions=regions,
        image_width=image_width,
        image_height=image_height,
        top_k=top_regions,
        out_dir=out_dir,
        depth=0,
    )
    result["region_selection"] = selection
    selected_ids = selection.get("selected_region_ids", [])
    region_by_id = {r["cluster_id"]: r for r in regions}

    # 3. Try each selected region with verification + backtracking
    first_global_point = None
    for rid in selected_ids:
        region = region_by_id.get(rid)
        if region is None:
            continue
        lz = run_local_pace(
            image_path=image_path,
            instruction=instruction,
            region_bbox=region["bbox"],
            pace_predict_fn=pace_predict_fn,
            out_dir=out_dir,
            padding=region_padding,
            tag=f"R{rid}",
        )
        gp = lz["global_point"]
        if gp is not None and first_global_point is None:
            first_global_point = gp

        # ---- Verify (three-way: True / False / None=skipped) ----
        if gp is None:
            verification = {"is_correct": False, "confidence": "low",
                            "reason": "PACE returned no point in this region.",
                            "raw_response": None}
            attempt_source = "no_point"
        elif verifier is not None:
            verification = verifier.verify(
                image_path=image_path,
                instruction=instruction,
                global_point=gp,
                region_bbox=region["bbox"],
                image_width=image_width,
                image_height=image_height,
                out_dir=out_dir,
                depth=0,
            )
        else:
            verification = {"is_correct": None, "confidence": "skipped",
                            "reason": "No verifier configured.",
                            "raw_response": None}

        is_correct = verification.get("is_correct")
        if gp is None:
            pass  # attempt_source already set
        elif is_correct is True:
            attempt_source = "region_pace_verified"
        elif is_correct is None:
            attempt_source = "region_pace_unverified"
        else:
            attempt_source = "region_pace_rejected"

        accepted = bool(is_correct is True)
        result["attempts"].append({
            "region_id": rid,
            "region_bbox": lz["region_bbox"],
            "crop_path": lz["crop_path"],
            "local_point": lz["local_point"],
            "global_point": gp,
            "verification": verification,
            "accepted": accepted,
            "source": attempt_source,
        })

        if gp is None:
            continue  # no usable point -> try next region

        if is_correct is True:
            # Verified hit -> commit and stop.
            result["final"] = {"click_point": gp, "source": "region_pace_verified",
                               "verified": True, "region_id": rid}
            result["click_point"] = gp
            return result
        if is_correct is None:
            # Verifier skipped: v1 returns this region's result but marks it
            # explicitly UNVERIFIED. Do NOT continue backtracking.
            result["final"] = {"click_point": gp, "source": "region_pace_unverified",
                               "verified": False, "region_id": rid}
            result["click_point"] = gp
            return result
        # is_correct is False -> rejected, backtrack to next region.
        continue

    # 4. All selected regions were rejected (or produced no point).
    _do_fallback()
    if result["click_point"] is None and first_global_point is not None:
        # Best-effort: use the first region prediction even if unverified.
        result["final"] = {"click_point": first_global_point,
                           "source": "unverified_region", "verified": False,
                           "region_id": None}
        result["click_point"] = first_global_point
    return result


def run_soft_guided_pace(
    image_path: str,
    instruction: str,
    elements: List[dict],
    image_width: int,
    image_height: int,
    pace_predict_fn,
    region_scorer=None,
    fallback_predict_fn=None,
    top_regions: int = 3,
    k: int = 5,
    dim: bool = False,
    dim_factor: float = 0.45,
    out_dir: Optional[str] = None,
) -> dict:
    """Soft region guidance followed by a selectable zoom localization backbone.

    Motivation: hard-cropping to a region loses page-level context and hurts
    small models (in-region click accuracy drops below full-image PACE).
    Here we keep the whole image and only draw the selected regions to nudge
    attention. The selected backbone sees the full layout and returns a point
    directly in full-image coordinates because the overlay keeps the original
    size.

    Recall escape hatch: if there are no regions or no selection, fall back to
    full-image PACE on the ORIGINAL (un-annotated) image.
    """
    import tempfile
    from pace.zoom.visualize import draw_soft_guidance_overlay

    result = {
        "instruction": instruction, "image_path": image_path,
        "regions": [], "region_selection": {}, "attempts": [],
        "localization": {"point": None, "trace": {}},
        "final": {"click_point": None, "source": "none",
                  "verified": False, "region_id": None},
        "click_point": None,
    }

    def _full_fallback(reason):
        fn = fallback_predict_fn or pace_predict_fn
        pred = fn(image_path, instruction) or {}
        pt = pred.get("point")
        if pt is not None and len(pt) == 2:
            cp = [int(round(pt[0])), int(round(pt[1]))]
            result["final"] = {"click_point": cp, "source": reason,
                               "verified": False, "region_id": None}
            result["click_point"] = cp

    if region_scorer is None:
        from pace.guideposts.scorers import VLMRegionScorer
        region_scorer = VLMRegionScorer(vlm_call=None)

    regions = cluster_ui_elements(elements, image_width, image_height, k=k)
    result["regions"] = regions
    if not regions:
        _full_fallback("fallback_full_pace_no_regions")
        return result

    selection = region_scorer.select_regions(
        image_path=image_path, instruction=instruction, regions=regions,
        image_width=image_width, image_height=image_height,
        top_k=top_regions, out_dir=out_dir, depth=0,
    )
    result["region_selection"] = selection
    selected_ids = selection.get("selected_region_ids", [])
    if not selected_ids:
        _full_fallback("fallback_full_pace_no_selection")
        return result

    # Highlight selected regions on the full image, then run PACE on it.
    if out_dir:
        overlay_out = os.path.join(out_dir, "soft_overlay.png")
    else:
        overlay_out = os.path.join(
            tempfile.gettempdir(), f"pace_p{os.getpid()}", "soft_overlay.png")
    overlay_path = draw_soft_guidance_overlay(
        image_path, regions, selected_ids, overlay_out,
        dim=dim, dim_factor=dim_factor)

    pred = pace_predict_fn(overlay_path, instruction) or {}
    pt = pred.get("point")
    # Prefer a structured per-depth trace (PIN backbone now emits one directly);
    # otherwise fall back to parsing a JSON raw_response (EMZ backbone).
    struct_trace = pred.get("trace")
    if isinstance(struct_trace, dict) and struct_trace:
        parsed_trace = struct_trace
    else:
        raw_trace = pred.get("raw_response")
        parsed_trace = raw_trace if isinstance(raw_trace, dict) else {}
        if isinstance(raw_trace, str):
            try:
                candidate_trace = json.loads(raw_trace)
                if isinstance(candidate_trace, dict):
                    parsed_trace = candidate_trace
            except (json.JSONDecodeError, ValueError):
                pass
    result["localization"] = {"point": None, "trace": parsed_trace}

    region_by_id = {r["cluster_id"]: r for r in regions}
    sel_bboxes = [region_by_id[i]["bbox"] for i in selected_ids if i in region_by_id]

    if pt is not None and len(pt) == 2:
        cp = [int(round(max(0, min(image_width - 1, pt[0])))),
              int(round(max(0, min(image_height - 1, pt[1]))))]
        result["localization"] = {"point": cp, "trace": parsed_trace}
        # Record one attempt per selected region (region_bbox) so the same
        # diagnostic (selected-region recall) works for the soft mode too.
        result["attempts"] = [{"region_id": None, "region_bbox": b,
                               "global_point": cp, "accepted": True,
                               "source": "soft_guided"} for b in sel_bboxes]
        result["final"] = {"click_point": cp, "source": "soft_guided",
                           "verified": False, "region_id": None}
        result["click_point"] = cp
    else:
        _full_fallback("fallback_full_pace_no_point")
    return result
