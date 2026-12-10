"""OmniParser v2 icon detection wrapper.

Loads the YOLO-based icon_detect model from OmniParser weights directory
and runs detection on UI screenshots, returning bounding boxes in pixel
coordinates.
"""

import os
from functools import lru_cache
from typing import Optional

from PIL import Image


def _resolve_device(device: str) -> str:
    """Resolve 'auto' to the best available device."""
    if device != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        # MPS check (macOS Apple Silicon)
        mps_available = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        if mps_available:
            return "mps"
    except ImportError:
        pass
    return "cpu"


@lru_cache(maxsize=4)
def load_omni_icon_detector(weights_dir: str, device: str = "auto"):
    """Load the OmniParser v2 icon_detect YOLO model.

    Args:
        weights_dir: Directory containing icon_detect/model.pt
                     (e.g. external/omniparser/weights)
        device: "auto", "cpu", "cuda", or "mps"

    Returns:
        ultralytics.YOLO model instance.

    Raises:
        FileNotFoundError: if model weights cannot be found.
    """
    model_path = os.path.join(weights_dir, "icon_detect", "model.pt")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"OmniParser icon_detect weights not found at: {model_path}\n"
            f"Expected layout: <weights_dir>/icon_detect/model.pt\n"
            f"Please download OmniParser v2 weights and place them under "
            f"'{weights_dir}/icon_detect/'."
        )

    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(
            "ultralytics is required for OmniParser detection. "
            "Install it with: pip install ultralytics"
        ) from e

    resolved = _resolve_device(device)
    print(f"[omni_detector] Loading YOLO from {model_path} on device={resolved}")
    model = YOLO(model_path)
    # ultralytics YOLO moves to device on .predict(), but we can also set it here
    model.to(resolved)
    return model


def detect_ui_elements(
    image_path: str,
    weights_dir: str,
    conf: float = 0.05,
    iou: float = 0.5,
    imgsz: int = 1280,
    device: str = "auto",
    detector=None,
) -> list:
    """Detect UI icon elements in a screenshot using OmniParser v2.

    Args:
        image_path: Path to the UI screenshot image.
        weights_dir: OmniParser weights root directory.
        conf: Confidence threshold for YOLO detection.
        iou: IoU threshold for NMS.
        imgsz: Inference image size (YOLO resize target).
        device: Device string ("auto", "cpu", "cuda", "mps").

    Returns:
        List of dicts, each representing a detected UI element:
        {
            "element_id": int,
            "bbox": [x1, y1, x2, y2],   # pixel coordinates, int
            "confidence": float,
            "type": "icon",
            "text": "",
            "caption": "",
            "source": "omniparser_icon_detect"
        }

    Raises:
        FileNotFoundError: if image_path or weights are missing.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    resolved_device = _resolve_device(device)
    model = detector or load_omni_icon_detector(weights_dir, device=resolved_device)

    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=resolved_device,
        verbose=False,
    )

    # Load image to get original dimensions (for safety clamping)
    with Image.open(image_path) as img:
        orig_w, orig_h = img.size

    elements = []
    for result in results:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue
        for i, box in enumerate(boxes):
            # box.xyxy is tensor of shape (1, 4): [x1, y1, x2, y2] in pixel coords
            xyxy = box.xyxy[0].cpu().tolist()
            x1, y1, x2, y2 = xyxy
            # Clamp to image bounds and convert to int
            x1 = max(0, min(orig_w - 1, int(round(x1))))
            y1 = max(0, min(orig_h - 1, int(round(y1))))
            x2 = max(x1 + 1, min(orig_w, int(round(x2))))
            y2 = max(y1 + 1, min(orig_h, int(round(y2))))
            confidence = float(box.conf[0].cpu().item()) if box.conf is not None else 0.0
            elements.append({
                "element_id": i,
                "bbox": [x1, y1, x2, y2],
                "confidence": round(confidence, 4),
                "type": "icon",
                "text": "",
                "caption": "",
                "source": "omniparser_icon_detect",
            })

    # Re-number element_ids sequentially after all boxes collected
    for idx, el in enumerate(elements):
        el["element_id"] = idx

    return elements
