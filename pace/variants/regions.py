"""Query-agnostic geometric region control for proposal ablations."""

from __future__ import annotations


def build_geometric_regions(image_width: int, image_height: int, k: int = 5):
    """Partition the image into exactly ``k`` deterministic rectangles.

    Repeatedly bisect the largest rectangle along its longer side.  This keeps
    the region count identical to the UI-aware proposal while removing all UI
    structure and semantics.
    """
    if k < 1:
        raise ValueError("k must be positive")
    boxes = [[0, 0, image_width, image_height]]
    while len(boxes) < k:
        index = max(
            range(len(boxes)),
            key=lambda i: (
                (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]),
                -(boxes[i][1]),
                -(boxes[i][0]),
            ),
        )
        x1, y1, x2, y2 = boxes.pop(index)
        width, height = x2 - x1, y2 - y1
        if width >= height:
            middle = x1 + width // 2
            first, second = [x1, y1, middle, y2], [middle, y1, x2, y2]
        else:
            middle = y1 + height // 2
            first, second = [x1, y1, x2, middle], [x1, middle, x2, y2]
        boxes.extend([first, second])
    boxes.sort(key=lambda box: (box[1], box[0]))
    return [
        {
            "cluster_id": index,
            "bbox": box,
            "element_ids": [],
            "num_elements": 0,
            "center": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
            "source": "geometric_partition",
        }
        for index, box in enumerate(boxes)
    ]
