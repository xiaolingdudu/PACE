"""Diagnostics connecting ablations to their intended mechanisms."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterable, Sequence

from PIL import Image


def _point_in_box(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def _intersection_area(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def _union_area(boxes: Iterable[Sequence[float]]):
    boxes = [list(map(float, box)) for box in boxes]
    xs = sorted({x for box in boxes for x in (box[0], box[2])})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        if right <= left:
            continue
        intervals = sorted(
            (box[1], box[3]) for box in boxes
            if box[0] < right and box[2] > left and box[3] > box[1]
        )
        covered = 0.0
        if intervals:
            start, end = intervals[0]
            for low, high in intervals[1:]:
                if low > end:
                    covered += end - start
                    start, end = low, high
                else:
                    end = max(end, high)
            covered += end - start
        area += (right - left) * covered
    return area


def _trace(raw: Any):
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def summarize_detail(detail: dict, image_size):
    width, height = image_size
    gt = detail.get("bbox") or detail.get("gt_bbox")
    trace = _trace(detail.get("raw_response"))
    gt_center = [(gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2] if gt else None
    region_by_id = {
        int(region["cluster_id"]): region for region in trace.get("regions", [])
    }
    selected = [
        region_by_id[int(rid)]["bbox"]
        for rid in trace.get("selected_region_ids", [])
        if int(rid) in region_by_id
    ]
    localization = trace.get("localization") or {}
    result = {
        "selected_region_hit": bool(
            gt_center and any(_point_in_box(gt_center, box) for box in selected)
        ),
        "selected_area_ratio": (
            _union_area(selected) / float(width * height) if selected else 0.0
        ),
        "complete_viewports": 0,
        "fragmented_viewports": 0,
        "lost_viewports": 0,
        "accepted_child_rescue": 0,
        "accepted_child_harm": 0,
        "safe_parent_preservation": 0,
        "grounding_calls": int(localization.get("grounding_calls", 0)),
        "comparison_calls": int(localization.get("comparison_calls", 0)),
    }
    for step in localization.get("steps", []):
        viewport = step.get("child_viewport")
        if viewport and gt:
            overlap = _intersection_area(viewport, gt)
            if overlap <= 0:
                result["lost_viewports"] += 1
            elif (viewport[0] <= gt[0] and viewport[1] <= gt[1]
                  and viewport[2] >= gt[2] and viewport[3] >= gt[3]):
                result["complete_viewports"] += 1
            else:
                result["fragmented_viewports"] += 1

        parent_hit = bool(gt and step.get("parent_point")
                          and _point_in_box(step["parent_point"], gt))
        child_hit = bool(gt and step.get("child_point")
                         and _point_in_box(step["child_point"], gt))
        accepted = step.get("decision") in {"child", "same_target"}
        if accepted and child_hit and not parent_hit:
            result["accepted_child_rescue"] += 1
        if accepted and parent_hit and not child_hit:
            result["accepted_child_harm"] += 1
        if not accepted and parent_hit and not child_hit:
            result["safe_parent_preservation"] += 1
    return result


def summarize_report(report: dict):
    details = report.get("details", [])
    totals = Counter()
    selected_area = []
    region_examples = 0
    for detail in details:
        image_path = detail.get("img_path")
        if not image_path:
            continue
        try:
            with Image.open(image_path) as image:
                summary = summarize_detail(detail, image.size)
        except (FileNotFoundError, OSError):
            continue
        trace = _trace(detail.get("raw_response"))
        if trace.get("selected_region_ids"):
            region_examples += 1
            totals["selected_region_hit"] += int(summary["selected_region_hit"])
            selected_area.append(summary["selected_area_ratio"])
        for key in (
            "complete_viewports", "fragmented_viewports", "lost_viewports",
            "accepted_child_rescue", "accepted_child_harm",
            "safe_parent_preservation", "grounding_calls", "comparison_calls",
        ):
            totals[key] += summary[key]

    evaluated = len(details)
    correct = sum(d.get("correctness") == "correct" for d in details)
    return {
        "samples": evaluated,
        "accuracy": correct / evaluated if evaluated else 0.0,
        "region_examples": region_examples,
        "selected_region_hit_rate": (
            totals["selected_region_hit"] / region_examples
            if region_examples else None
        ),
        "mean_selected_area_ratio": (
            sum(selected_area) / len(selected_area) if selected_area else None
        ),
        **dict(totals),
    }
