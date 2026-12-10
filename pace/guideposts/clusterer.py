"""K-Means clustering for detected UI elements.

Groups spatially-proximate UI element bounding boxes into clusters
that can later serve as zoom-in candidates for GUI grounding.
"""

import numpy as np
from typing import List, Dict, Any, Optional


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def cluster_ui_elements(
    elements: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    k: int = 5,
    random_state: int = 42,
    padding: int = 6,
) -> List[Dict[str, Any]]:
    """Cluster UI elements by spatial features using K-Means.

    Args:
        elements: List of element dicts from detect_ui_elements().
                  Each must have "bbox": [x1, y1, x2, y2] and "element_id".
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.
        k: Target number of clusters.
        random_state: Random seed for K-Means reproducibility.
        padding: Pixel padding to expand each cluster merged bbox.

    Returns:
        List of cluster dicts sorted in reading order (top-to-bottom,
        left-to-right), with cluster_id renumbered after sort:
        [
            {
                "cluster_id": int,
                "bbox": [x1, y1, x2, y2],   # pixel coords, int, union bbox + padding
                "element_ids": [int, ...],
                "num_elements": int,
                "center": [cx, cy]           # pixel coords, float
            },
            ...
        ]
    """
    if not elements:
        return []

    n = len(elements)

    # If fewer or equal elements than k, each element is its own cluster
    if n <= k:
        clusters = []
        for el in elements:
            x1, y1, x2, y2 = el["bbox"]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            # Apply padding
            px1 = _clamp(x1 - padding, 0, image_width)
            py1 = _clamp(y1 - padding, 0, image_height)
            px2 = _clamp(x2 + padding, 0, image_width)
            py2 = _clamp(y2 + padding, 0, image_height)
            clusters.append({
                "cluster_id": el["element_id"],
                "bbox": [px1, py1, px2, py2],
                "element_ids": [el["element_id"]],
                "num_elements": 1,
                "center": [round(cx, 2), round(cy, 2)],
            })
        # Sort by reading order (y1, then x1) and renumber
        clusters.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
        for i, c in enumerate(clusters):
            c["cluster_id"] = i
        return clusters

    # Build feature matrix
    # feature = [4*cx_norm, 4*cy_norm, w_norm, h_norm, area_norm]
    img_area = float(image_width * image_height)
    features = []
    for el in elements:
        x1, y1, x2, y2 = el["bbox"]
        cx = ((x1 + x2) / 2.0) / image_width
        cy = ((y1 + y2) / 2.0) / image_height
        w = (x2 - x1) / image_width
        h = (y2 - y1) / image_height
        area = ((x2 - x1) * (y2 - y1)) / img_area if img_area > 0 else 0.0
        features.append([4.0 * cx, 4.0 * cy, w, h, area])

    X = np.array(features, dtype=np.float32)

    try:
        from sklearn.cluster import KMeans
    except ImportError as e:
        raise ImportError(
            "scikit-learn is required for K-Means clustering. "
            "Install it with: pip install scikit-learn"
        ) from e

    actual_k = min(k, n)
    kmeans = KMeans(n_clusters=actual_k, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X)

    # Group elements by cluster label
    label_to_elements: Dict[int, List[Dict[str, Any]]] = {}
    for el, label in zip(elements, labels):
        label_to_elements.setdefault(int(label), []).append(el)

    clusters = []
    for label, els in label_to_elements.items():
        # Union bbox over all elements in this cluster
        all_x1 = [e["bbox"][0] for e in els]
        all_y1 = [e["bbox"][1] for e in els]
        all_x2 = [e["bbox"][2] for e in els]
        all_y2 = [e["bbox"][3] for e in els]

        ux1 = min(all_x1)
        uy1 = min(all_y1)
        ux2 = max(all_x2)
        uy2 = max(all_y2)

        # Apply padding, clamped to image bounds
        px1 = _clamp(ux1 - padding, 0, image_width)
        py1 = _clamp(uy1 - padding, 0, image_height)
        px2 = _clamp(ux2 + padding, 0, image_width)
        py2 = _clamp(uy2 + padding, 0, image_height)

        cx = (px1 + px2) / 2.0
        cy = (py1 + py2) / 2.0

        element_ids = sorted([e["element_id"] for e in els])

        clusters.append({
            "cluster_id": label,
            "bbox": [px1, py1, px2, py2],
            "element_ids": element_ids,
            "num_elements": len(els),
            "center": [round(cx, 2), round(cy, 2)],
        })

    # Sort by reading order: top-to-bottom (y1), then left-to-right (x1)
    clusters.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))

    # Renumber cluster_id after sort
    for i, c in enumerate(clusters):
        c["cluster_id"] = i

    return clusters
