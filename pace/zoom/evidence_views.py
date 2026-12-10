"""Build independent full, structure, and coverage views for ACE-Ground."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

from pace.guideposts.clusterer import cluster_ui_elements


def local_to_global_point(point: List[float], view: Dict[str, Any]) -> List[int]:
    """Map a point in view pixels to original-image pixels."""
    x1, y1, _, _ = view["bbox"]
    return [int(round(x1 + point[0])), int(round(y1 + point[1]))]


def local_to_global_bbox(
    bbox: Optional[List[float]], view: Dict[str, Any]
) -> Optional[List[int]]:
    """Map a box in view pixels to original-image pixels."""
    if bbox is None:
        return None
    x1, y1, _, _ = view["bbox"]
    return [
        int(round(x1 + bbox[0])),
        int(round(y1 + bbox[1])),
        int(round(x1 + bbox[2])),
        int(round(y1 + bbox[3])),
    ]


def _coverage_bbox(
    row: int,
    col: int,
    rows: int,
    cols: int,
    overlap: float,
    image_width: int,
    image_height: int,
) -> List[int]:
    cell_w = image_width / cols
    cell_h = image_height / rows
    pad_x = cell_w * overlap
    pad_y = cell_h * overlap
    x1 = math.floor(col * cell_w - (pad_x if col > 0 else 0))
    y1 = math.floor(row * cell_h - (pad_y if row > 0 else 0))
    x2 = math.ceil((col + 1) * cell_w + (pad_x if col < cols - 1 else 0))
    y2 = math.ceil((row + 1) * cell_h + (pad_y if row < rows - 1 else 0))
    return [
        max(0, x1),
        max(0, y1),
        min(image_width, x2),
        min(image_height, y2),
    ]


def _context_thumbnail(
    source: Image.Image, bbox: List[int], max_side: int
) -> Image.Image:
    context = source.copy()
    context.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    scale_x = context.width / source.width
    scale_y = context.height / source.height
    scaled_bbox = [
        int(round(bbox[0] * scale_x)),
        int(round(bbox[1] * scale_y)),
        int(round(bbox[2] * scale_x)),
        int(round(bbox[3] * scale_y)),
    ]
    ImageDraw.Draw(context).rectangle(scaled_bbox, outline=(255, 40, 40), width=3)
    return context


def _build_views(
    image_path: str,
    elements: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    out_dir: str,
    cluster_k: int = 5,
    coverage_rows: int = 2,
    coverage_cols: int = 3,
    coverage_overlap: float = 0.15,
    include_full: bool = True,
    include_structure: bool = True,
    include_coverage: bool = True,
    context_max_side: int = 1024,
) -> List[Dict[str, Any]]:
    """Create selected observation families without constraining click space."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if include_coverage and (coverage_rows <= 0 or coverage_cols <= 0):
        raise ValueError("coverage rows and columns must be positive")
    if not 0.0 <= coverage_overlap < 1.0:
        raise ValueError("coverage_overlap must be in [0, 1)")
    if context_max_side <= 0:
        raise ValueError("context_max_side must be positive")
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    os.makedirs(out_dir, exist_ok=True)
    source = Image.open(image_path).convert("RGB")
    views: List[Dict[str, Any]] = []
    if include_full:
        views.append({
            "view_id": "full",
            "kind": "full",
            "bbox": [0, 0, image_width, image_height],
            "image_path": image_path,
            "context_image_path": image_path,
        })

    def save_crop(view_id: str, kind: str, bbox: List[int]) -> None:
        path = os.path.join(out_dir, f"{view_id}.png")
        source.crop(tuple(bbox)).save(path)
        context_path = os.path.join(out_dir, f"{view_id}_context.png")
        context = _context_thumbnail(source, bbox, context_max_side)
        context.save(context_path)
        views.append(
            {
                "view_id": view_id,
                "kind": kind,
                "bbox": bbox,
                "image_path": path,
                "context_image_path": context_path,
            }
        )

    if include_structure:
        for region in cluster_ui_elements(
            elements, image_width, image_height, k=cluster_k
        ):
            save_crop(
                f"structure_{region['cluster_id']}", "structure", region["bbox"]
            )

    if include_coverage:
        for row in range(coverage_rows):
            for col in range(coverage_cols):
                bbox = _coverage_bbox(
                    row,
                    col,
                    coverage_rows,
                    coverage_cols,
                    coverage_overlap,
                    image_width,
                    image_height,
                )
                save_crop(f"coverage_{row}_{col}", "coverage", bbox)

    return views


def build_initial_evidence_views(
    image_path: str,
    elements: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    out_dir: str,
    cluster_k: int = 5,
    context_max_side: int = 1024,
) -> List[Dict[str, Any]]:
    """Build the full and structure evidence used before disagreement."""
    return _build_views(
        image_path,
        elements,
        image_width,
        image_height,
        out_dir,
        cluster_k=cluster_k,
        coverage_rows=0,
        coverage_cols=0,
        coverage_overlap=0.0,
        include_full=True,
        include_structure=True,
        include_coverage=False,
        context_max_side=context_max_side,
    )


def build_coverage_evidence_views(
    image_path: str,
    image_width: int,
    image_height: int,
    out_dir: str,
    rows: int = 2,
    cols: int = 3,
    overlap: float = 0.15,
    context_max_side: int = 1024,
) -> List[Dict[str, Any]]:
    """Build coverage views only when initial evidence is unresolved."""
    return _build_views(
        image_path,
        [],
        image_width,
        image_height,
        out_dir,
        cluster_k=0,
        coverage_rows=rows,
        coverage_cols=cols,
        coverage_overlap=overlap,
        include_full=False,
        include_structure=False,
        include_coverage=True,
        context_max_side=context_max_side,
    )


def build_evidence_views(
    image_path: str,
    elements: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    out_dir: str,
    cluster_k: int = 5,
    coverage_rows: int = 2,
    coverage_cols: int = 3,
    coverage_overlap: float = 0.15,
    context_max_side: int = 1024,
) -> List[Dict[str, Any]]:
    """Build all evidence families for the exhaustive ACE ablation."""
    return _build_views(
        image_path,
        elements,
        image_width,
        image_height,
        out_dir,
        cluster_k=cluster_k,
        coverage_rows=coverage_rows,
        coverage_cols=coverage_cols,
        coverage_overlap=coverage_overlap,
        include_full=True,
        include_structure=True,
        include_coverage=True,
        context_max_side=context_max_side,
    )
