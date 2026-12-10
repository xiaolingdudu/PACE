"""Visualization utilities for UI element detection and clustering.

Draws bounding boxes on screenshots using PIL only (no seaborn/matplotlib
dependency). Saves annotated images to disk.
"""

import os
from typing import List, Dict, Any

from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Color palette: 8 distinct colors, cycled if more clusters than colors
# ---------------------------------------------------------------------------
_COLORS = [
    (46, 204, 113),   # green
    (52, 152, 219),   # blue
    (231, 76, 60),    # red
    (241, 196, 15),   # yellow
    (155, 89, 182),   # purple
    (230, 126, 34),   # orange
    (26, 188, 156),   # teal
    (236, 100, 165),  # pink
]


def _get_font(size: int = 13):
    """Try to load a TrueType font; fall back to default bitmap."""
    # Common system font paths
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",           # macOS
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
        "C:/Windows/Fonts/arial.ttf",                    # Windows
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    # Fallback: default bitmap font (no size param)
    return ImageFont.load_default()


def _get_color(idx: int):
    return _COLORS[idx % len(_COLORS)]


def draw_elements(
    image_path: str,
    elements: List[Dict[str, Any]],
    out_path: str,
    line_width: int = 2,
) -> None:
    """Draw all detected element bboxes on the image and save.

    Each box is annotated with "id:{element_id} {confidence:.2f}".

    Args:
        image_path: Path to the source screenshot.
        elements: List of element dicts (from detect_ui_elements).
        out_path: Destination path for the annotated image.
        line_width: Bounding box line thickness.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font(13)

    for el in elements:
        x1, y1, x2, y2 = el["bbox"]
        color = _get_color(el.get("element_id", 0))
        # Draw rectangle
        for offset in range(line_width):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)
        # Label
        label = f"id:{el['element_id']} {el.get('confidence', 0):.2f}"
        # Position label above the box
        lx, ly = x1, max(0, y1 - 16)
        # Draw text background for readability
        bbox_text = draw.textbbox((lx, ly), label, font=font)
        draw.rectangle([bbox_text[0] - 1, bbox_text[1] - 1, bbox_text[2] + 1, bbox_text[3] + 1],
                       fill=(0, 0, 0))
        draw.text((lx, ly), label, fill=(255, 255, 255), font=font)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)
    print(f"[visualize] Saved elements visualization to {out_path}")


def draw_clusters(
    image_path: str,
    clusters: List[Dict[str, Any]],
    out_path: str,
    line_width: int = 3,
) -> None:
    """Draw cluster merged bboxes on the image and save.

    Each box is annotated with "C{cluster_id} n={num_elements}".

    Args:
        image_path: Path to the source screenshot.
        clusters: List of cluster dicts (from cluster_ui_elements).
        out_path: Destination path for the annotated image.
        line_width: Bounding box line thickness.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font(15)

    for cl in clusters:
        x1, y1, x2, y2 = cl["bbox"]
        color = _get_color(cl.get("cluster_id", 0))
        # Draw rectangle with thicker border
        for offset in range(line_width):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)
        # Label
        label = f"C{cl['cluster_id']} n={cl['num_elements']}"
        lx, ly = x1, max(0, y1 - 20)
        bbox_text = draw.textbbox((lx, ly), label, font=font)
        draw.rectangle([bbox_text[0] - 2, bbox_text[1] - 2, bbox_text[2] + 2, bbox_text[3] + 2],
                       fill=(0, 0, 0))
        draw.text((lx, ly), label, fill=(255, 255, 255), font=font)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)
    print(f"[visualize] Saved clusters visualization to {out_path}")


# ---------------------------------------------------------------------------
# Region-guided PACE helpers (dual-resolution inputs + debug artifacts)
# ---------------------------------------------------------------------------

def draw_numbered_regions(
    image_path: str,
    regions: List[Dict[str, Any]],
    out_path: str,
    selected_ids: List[int] = None,
    line_width: int = 3,
) -> str:
    """Draw region bboxes with large numeric IDs on the full screenshot.

    Used as the low-resolution / global-context view for the VLM region
    scorer. Selected regions (if provided) are highlighted in red.

    Returns the output path (for prompt chaining).
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    selected = set(selected_ids or [])
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font(22)

    for cl in regions:
        x1, y1, x2, y2 = cl["bbox"]
        rid = cl.get("cluster_id", cl.get("region_id", 0))
        is_sel = rid in selected
        color = (255, 50, 50) if is_sel else _get_color(rid)
        lw = line_width + 2 if is_sel else line_width
        for offset in range(lw):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)
        label = f"R{rid}"
        lx, ly = x1, max(0, y1 - 26)
        bbox_text = draw.textbbox((lx, ly), label, font=font)
        draw.rectangle([bbox_text[0] - 2, bbox_text[1] - 2, bbox_text[2] + 2, bbox_text[3] + 2],
                       fill=(0, 0, 0))
        draw.text((lx, ly), label, fill=(255, 255, 255), font=font)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    img.save(out_path)
    return out_path


def draw_highlighted_point(
    image_path: str,
    point: List[int],
    out_path: str,
    region_bbox: List[int] = None,
) -> str:
    """Draw a crosshair at `point` (and optional region box) on the full image.

    Used as the global-context view for the VLM verifier. Returns out_path.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font(16)

    if region_bbox is not None:
        rx1, ry1, rx2, ry2 = region_bbox
        for offset in range(2):
            draw.rectangle([rx1 - offset, ry1 - offset, rx2 + offset, ry2 + offset],
                           outline=(52, 152, 219))

    if point is not None:
        cx, cy = int(point[0]), int(point[1])
        r = 18
        for offset in range(-2, 3):
            draw.line([(cx - r, cy + offset), (cx + r, cy + offset)], fill=(255, 0, 255), width=2)
            draw.line([(cx + offset, cy - r), (cx + offset, cy + r)], fill=(255, 0, 255), width=2)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 0, 255), width=3)
        draw.text((cx + r + 4, cy - 10), f"({cx},{cy})", fill=(255, 0, 255), font=font)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    img.save(out_path)
    return out_path


def crop_region(
    image_path: str,
    region_bbox: List[int],
    out_path: str,
    padding: int = 0,
) -> str:
    """Save a high-resolution crop of a region. Returns out_path."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    x1, y1, x2, y2 = [int(round(v)) for v in region_bbox]
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    x1 = max(0, x1 - padding); y1 = max(0, y1 - padding)
    x2 = min(W, x2 + padding); y2 = min(H, y2 + padding)
    if x2 <= x1:
        x2 = min(W, x1 + 1)
    if y2 <= y1:
        y2 = min(H, y1 + 1)
    crop = img.crop((x1, y1, x2, y2))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    crop.save(out_path)
    return out_path


def crop_around_point(
    image_path: str,
    point: List[int],
    out_path: str,
    crop_size: int = 256,
) -> str:
    """Save a high-resolution crop centered on `point`. Returns out_path."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    cx, cy = int(point[0]), int(point[1])
    half = max(8, crop_size // 2)
    x1 = max(0, cx - half); y1 = max(0, cy - half)
    x2 = min(W, cx + half); y2 = min(H, cy + half)
    if x2 <= x1:
        x2 = min(W, x1 + 1)
    if y2 <= y1:
        y2 = min(H, y1 + 1)
    crop = img.crop((x1, y1, x2, y2))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    crop.save(out_path)
    return out_path


def draw_soft_guidance_overlay(
    image_path: str,
    regions: List[Dict[str, Any]],
    selected_ids: List[int],
    out_path: str,
    dim: bool = False,
    dim_factor: float = 0.45,
    line_width: int = 6,
) -> str:
    """Highlight selected regions on the FULL image WITHOUT cropping.

    Unlike crop_region, this keeps the whole page (and its layout context)
    visible, and only nudges attention toward the selected regions:
      - each selected region gets a thick red border + 'R<id>' label;
      - if dim=True, non-selected areas are darkened (selected regions keep
        full brightness) to focus attention more strongly.

    The output keeps the ORIGINAL image size, so a point predicted on it is
    already in full-image coordinates (no remapping needed). Returns out_path.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    base = Image.open(image_path).convert("RGB")
    sel = set(selected_ids or [])
    sel_regions = [r for r in regions
                   if r.get("cluster_id", r.get("region_id", 0)) in sel]

    if dim and sel_regions:
        # Darken everything, then paste the original (bright) selected regions.
        f = max(0.0, min(1.0, dim_factor))
        canvas = Image.eval(base, lambda p: int(p * f))
        for r in sel_regions:
            x1, y1, x2, y2 = [int(round(v)) for v in r["bbox"]]
            canvas.paste(base.crop((x1, y1, x2, y2)), (x1, y1))
    else:
        canvas = base.copy()

    draw = ImageDraw.Draw(canvas)
    font = _get_font(24)
    for r in sel_regions:
        x1, y1, x2, y2 = [int(round(v)) for v in r["bbox"]]
        rid = r.get("cluster_id", r.get("region_id", 0))
        for offset in range(line_width):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                           outline=(255, 50, 50))
        label = f"R{rid}"
        lx, ly = x1, max(0, y1 - 28)
        bbox_text = draw.textbbox((lx, ly), label, font=font)
        draw.rectangle([bbox_text[0] - 2, bbox_text[1] - 2,
                        bbox_text[2] + 2, bbox_text[3] + 2], fill=(0, 0, 0))
        draw.text((lx, ly), label, fill=(255, 255, 0), font=font)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    canvas.save(out_path)
    return out_path
