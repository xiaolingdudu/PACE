"""Region-guided local PACE.

Bridges cluster/region proposals (OmniParser + KMeans) with the PACE
free-coordinate predictor. Given a proposed region on the full screenshot:

  1. Crop the region from the original image.
  2. Run a PACE-style predictor on the crop (free coordinate regression,
     NOT constrained to detected boxes).
  3. Map the crop-local pixel point back to a global point on the full image.

This is the core of "region-guided PACE": detection provides the coarse
"where to look" structure, while PACE provides the fine "where to click"
freedom — so the pipeline is no longer bounded by the detector's recall.

The predictor is pluggable:
    pace_predict_fn(crop_path: str, instruction: str) -> dict
        Must return {"point": [x_px, y_px] | None, "raw_response": ... }
        where the point is in CROP-LOCAL pixel coordinates.

    PrezoomIterativeNarrowingRunner.ground_only_positive(instruction, path)
    already matches this contract, so it can be wrapped directly.
"""

import os
import tempfile
from typing import Callable, List, Optional

from PIL import Image


def run_local_pace(
    image_path: str,
    instruction: str,
    region_bbox: List[int],
    pace_predict_fn: Callable[[str, str], dict],
    out_dir: Optional[str] = None,
    padding: int = 0,
    tag: str = "region",
) -> dict:
    """Run PACE on a cropped region and map the result to global coords.

    Args:
        image_path: Path to the full screenshot.
        instruction: Natural-language description of the target element.
        region_bbox: [x1, y1, x2, y2] pixel coords in the FULL image.
        pace_predict_fn: Callable(crop_path, instruction) -> dict with
            {"point": [x_px, y_px] | None, ...} in CROP-LOCAL pixel coords.
        out_dir: Optional directory to persist the crop image (else tempdir).
        padding: Extra pixels to expand the region before cropping.
        tag: Filename tag for the saved crop (useful for debugging).

    Returns:
        {
            "region_bbox": [x1, y1, x2, y2],   # after padding + clamping
            "crop_path": str,
            "local_point": [x, y] | None,      # in crop coords
            "global_point": [x, y] | None,     # in full-image coords
            "raw_response": ...,
        }
    """
    x1, y1, x2, y2 = [int(round(v)) for v in region_bbox]

    with Image.open(image_path) as im:
        W, H = im.size
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(W, x2 + padding)
        y2 = min(H, y2 + padding)
        if x2 <= x1:
            x2 = min(W, x1 + 1)
        if y2 <= y1:
            y2 = min(H, y1 + 1)
        crop = im.crop((x1, y1, x2, y2)).convert("RGB")

    # Transient crop: generic (non-coordinate) name so each worker reuses a
    # bounded set of files instead of accumulating one per sample. Scope the
    # tempdir by PID to avoid cross-process overwrite in data-parallel runs.
    if out_dir:
        crop_dir = os.path.join(out_dir, "local_pace_crops")
    else:
        crop_dir = os.path.join(
            tempfile.gettempdir(), f"pace_p{os.getpid()}", "local_pace_crops")
    os.makedirs(crop_dir, exist_ok=True)
    crop_path = os.path.join(crop_dir, f"{tag}.png")
    crop.save(crop_path)

    pred = pace_predict_fn(crop_path, instruction) or {}
    local_point = pred.get("point")

    global_point = None
    if local_point is not None and len(local_point) == 2:
        gx = x1 + float(local_point[0])
        gy = y1 + float(local_point[1])
        # Clamp to region bounds (the predictor may over-shoot slightly)
        gx = max(x1, min(x2 - 1, gx))
        gy = max(y1, min(y2 - 1, gy))
        global_point = [int(round(gx)), int(round(gy))]

    return {
        "region_bbox": [x1, y1, x2, y2],
        "crop_path": crop_path,
        "local_point": list(local_point) if local_point is not None else None,
        "global_point": global_point,
        "raw_response": pred.get("raw_response", ""),
        "trace": pred.get("trace"),
    }
