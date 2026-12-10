"""Grounding-native region selection and EMZ evidence comparison.

Specialized GUI grounding checkpoints are most reliable when every decision is
expressed as spatial localization.  These helpers turn region selection and
parent/child arbitration into one-image bbox-grounding problems.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections import Counter
from typing import Callable, Optional, Sequence

from PIL import Image, ImageDraw


def _crop_around(image: Image.Image, point: Sequence[int], side: int) -> Image.Image:
    width, height = image.size
    side_w, side_h = min(side, width), min(side, height)
    x1 = max(0, min(width - side_w, int(round(point[0] - side_w / 2))))
    y1 = max(0, min(height - side_h, int(round(point[1] - side_h / 2))))
    return image.crop((x1, y1, x1 + side_w, y1 + side_h)).resize(
        (side, side), Image.Resampling.LANCZOS
    )


def _fit_crop(crop: Image.Image, cell_size: int) -> Image.Image:
    crop = crop.convert("RGB")
    crop.thumbnail((cell_size - 8, cell_size - 8), Image.Resampling.LANCZOS)
    cell = Image.new("RGB", (cell_size, cell_size), "white")
    cell.paste(crop, ((cell_size - crop.width) // 2, (cell_size - crop.height) // 2))
    return cell


def render_region_montage(
    image_path: str,
    regions: list[dict],
    out_path: str,
    cell_size: int = 384,
    columns: int = 3,
):
    source = Image.open(image_path).convert("RGB")
    rows = max(1, math.ceil(len(regions) / columns))
    montage = Image.new("RGB", (columns * cell_size, rows * cell_size), "white")
    panels = []
    for index, region in enumerate(regions):
        row, column = divmod(index, columns)
        x1, y1, x2, y2 = region["bbox"]
        cell = _fit_crop(source.crop((x1, y1, x2, y2)), cell_size)
        left, top = column * cell_size, row * cell_size
        montage.paste(cell, (left, top))
        panels.append({
            "region_id": region["cluster_id"],
            "bbox": [left, top, left + cell_size, top + cell_size],
        })
    draw = ImageDraw.Draw(montage)
    for column in range(1, columns):
        draw.line((column * cell_size, 0, column * cell_size, montage.height), fill="black", width=3)
    for row in range(1, rows):
        draw.line((0, row * cell_size, montage.width, row * cell_size), fill="black", width=3)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    montage.save(out_path)
    return out_path, panels, montage.size


def render_region_selection_board(
    image_path: str,
    regions: list[dict],
    panel_order: list[int],
    out_path: str,
    board_width: int = 1536,
    overview_max_height: int = 480,
    panel_height: int = 300,
):
    """Render one overview plus a clickable grid of region crops."""
    from pace.zoom.visualize import _get_font

    source = Image.open(image_path).convert("RGB")
    region_by_id = {region["cluster_id"]: region for region in regions}
    ordered = [region_by_id[region_id] for region_id in panel_order]
    margin, gap, header_height = 24, 16, 42
    # One wide panel per row preserves detail in long GUI structures such as
    # toolbars. A multi-column grid would shrink a 4K-wide toolbar to only a
    # few pixels in height and defeat the purpose of the high-resolution crop.
    columns = 1
    rows = max(1, math.ceil(len(ordered) / columns))
    panel_width = (
        board_width - 2 * margin - (columns - 1) * gap
    ) // columns

    overview_scale = min(
        (board_width - 2 * margin) / source.width,
        overview_max_height / source.height,
    )
    overview_size = (
        max(1, int(round(source.width * overview_scale))),
        max(1, int(round(source.height * overview_scale))),
    )
    overview = source.resize(overview_size, Image.Resampling.LANCZOS)
    overview_draw = ImageDraw.Draw(overview)
    overview_font = _get_font(24)
    for region in regions:
        x1, y1, x2, y2 = region["bbox"]
        box = [
            int(round(x1 * overview_scale)),
            int(round(y1 * overview_scale)),
            int(round(x2 * overview_scale)),
            int(round(y2 * overview_scale)),
        ]
        overview_draw.rectangle(box, outline="red", width=4)
        overview_draw.text(
            (box[0] + 4, box[1] + 4),
            f"R{region['cluster_id']}",
            fill="yellow",
            stroke_width=2,
            stroke_fill="black",
            font=overview_font,
        )

    overview_top = margin + header_height
    grid_top = overview_top + overview.height + gap
    board_height = (
        grid_top + rows * panel_height + (rows - 1) * gap + margin
    )
    board = Image.new("RGB", (board_width, board_height), (238, 238, 238))
    draw = ImageDraw.Draw(board)
    title_font = _get_font(28)
    panel_font = _get_font(26)
    draw.text(
        (margin, margin),
        "CONTEXT ONLY — choose a candidate panel below",
        fill="black",
        font=title_font,
    )
    overview_left = (board_width - overview.width) // 2
    board.paste(overview, (overview_left, overview_top))
    draw.rectangle(
        [overview_left, overview_top,
         overview_left + overview.width, overview_top + overview.height],
        outline=(90, 90, 90), width=3,
    )

    panels = []
    for slot, region in enumerate(ordered):
        row, column = divmod(slot, columns)
        left = margin + column * (panel_width + gap)
        top = grid_top + row * (panel_height + gap)
        right, bottom = left + panel_width, top + panel_height
        draw.rectangle([left, top, right, bottom], fill="white", outline="black", width=4)
        draw.text(
            (left + 12, top + 7), f"R{region['cluster_id']}",
            fill="black", font=panel_font,
        )

        x1, y1, x2, y2 = region["bbox"]
        crop = source.crop((x1, y1, x2, y2))
        image_width = panel_width - 16
        image_height = panel_height - header_height - 12
        crop.thumbnail((image_width, image_height), Image.Resampling.LANCZOS)
        crop_left = left + (panel_width - crop.width) // 2
        crop_top = top + header_height + (image_height - crop.height) // 2
        board.paste(crop, (crop_left, crop_top))
        panels.append({
            "region_id": region["cluster_id"],
            "bbox": [left, top, right, bottom],
        })

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    board.save(out_path)
    return out_path, panels, board.size


def _panel_for_point(point, image_size, panels):
    px, py = point[0] * image_size[0], point[1] * image_size[1]
    for panel in panels:
        x1, y1, x2, y2 = panel["bbox"]
        if x1 <= px < x2 and y1 <= py < y2:
            return panel["region_id"]
    return None


class ActionNativeRegionScorer:
    """Select regions through native coordinate grounding, not JSON chat.

    Each region appears once in every panel position across cyclic board
    permutations.  A semantic choice follows the crop and accumulates votes;
    a fixed-position bias spreads one vote to every region and produces a
    no-op fallback instead of an arbitrary geometric selection.
    """

    def __init__(self, ground_fn: Callable):
        self._ground = ground_fn

    @staticmethod
    def _selection_instruction(instruction: str) -> str:
        return (
            "This image is a region selection board. The overview at the top "
            "is context only and must not be clicked. Click inside the single "
            "candidate panel below that is most likely to contain the target "
            f"for this original task: {instruction}"
        )

    def select_regions(
        self, image_path, instruction, regions, image_width, image_height,
        top_k=3, out_dir=None, depth=0,
    ):
        del image_width, image_height
        if not regions:
            return {
                "selector": "cyclic_action",
                "selected_region_ids": [],
                "answerability": "low",
                "target_description": "",
                "reason": "No regions; no-op guidance fallback.",
                "details": {"votes": {}, "valid_clicks": 0, "rollouts": []},
            }
        if len(regions) == 1:
            region_id = regions[0]["cluster_id"]
            return {
                "selector": "cyclic_action",
                "selected_region_ids": [region_id],
                "answerability": "high",
                "target_description": "",
                "reason": "Only one candidate region.",
                "details": {
                    "votes": {region_id: 1}, "valid_clicks": 1,
                    "rollouts": [],
                },
            }

        root = out_dir or os.path.join(
            tempfile.gettempdir(), f"pace_p{os.getpid()}"
        )
        os.makedirs(root, exist_ok=True)
        region_ids = sorted(region["cluster_id"] for region in regions)
        votes = Counter()
        rollout_details = []
        selection_instruction = self._selection_instruction(instruction)

        for offset in range(len(region_ids)):
            panel_order = region_ids[offset:] + region_ids[:offset]
            board_path, panels, board_size = render_region_selection_board(
                image_path,
                regions,
                panel_order,
                os.path.join(root, f"selection_board_d{depth}_v{offset}.png"),
            )
            selected_region = None
            point = None
            raw = None
            try:
                with Image.open(board_path) as opened:
                    board = opened.convert("RGB")
                point, raw = self._ground(selection_instruction, board)
                if point is not None and len(point) == 2:
                    selected_region = _panel_for_point(
                        point, board_size, panels
                    )
            except Exception as exc:
                raw = {"error": str(exc)}
            if selected_region is not None:
                votes[selected_region] += 1
            rollout_details.append({
                "panel_order": panel_order,
                "point": point,
                "selected_region_id": selected_region,
                "raw_response": raw,
            })

        # With N cyclic boards and N regions, a pure panel-position bias gives
        # every region exactly one vote.  Only repeated support above that
        # positional null is semantic evidence.
        candidates = [
            region_id for region_id, count in votes.items() if count > 1
        ]
        candidates.sort(key=lambda region_id: (-votes[region_id], region_id))
        selected = candidates[:max(0, top_k)]
        reason = (
            "Action-native cyclic board consensus."
            if selected else
            "No region exceeded the positional null; no-op guidance fallback."
        )
        return {
            "selector": "cyclic_action",
            "selected_region_ids": selected,
            "answerability": "high" if selected else "low",
            "target_description": "",
            "reason": reason,
            "details": {
                "votes": dict(votes),
                "valid_clicks": sum(votes.values()),
                "positional_null_votes": 1,
                "rollouts": rollout_details,
            },
        }


class GroundingRegionScorer:
    def __init__(self, ground_topk_fn: Callable, fallback=None):
        self._ground_topk = ground_topk_fn
        self._fallback = fallback

    def select_regions(
        self, image_path, instruction, regions, image_width, image_height,
        top_k=3, out_dir=None, depth=0,
    ):
        if not regions:
            return {"selected_region_ids": [], "answerability": "low", "reason": "No regions."}
        root = out_dir or os.path.join(tempfile.gettempdir(), f"pace_p{os.getpid()}")
        path, panels, montage_size = render_region_montage(
            image_path, regions, os.path.join(root, f"region_montage_d{depth}.png")
        )
        try:
            points = self._ground_topk(instruction, path, top_k)
        except Exception:
            points = []
        selected = []
        for point in points or []:
            if point is None or len(point) != 2:
                continue
            region_id = _panel_for_point(point, montage_size, panels)
            if region_id is not None and region_id not in selected:
                selected.append(region_id)
            if len(selected) >= top_k:
                break
        if not selected and self._fallback is not None:
            return self._fallback.select_regions(
                image_path, instruction, regions, image_width, image_height, top_k=top_k,
                out_dir=out_dir, depth=depth,
            )
        return {
            "selected_region_ids": selected,
            "answerability": "high" if selected else "low",
            "target_description": "",
            "reason": "GUI grounding on a single region montage.",
            "details": {"candidate_points": points},
        }


class GroundingEvidenceComparator:
    def __init__(self, ground_fn: Callable, crop_size: int = 384, overview_height: int = 256):
        self._ground = ground_fn
        self.crop_size = crop_size
        self.overview_height = overview_height

    def __call__(self, source, instruction, parent_point, child_point, out_dir, depth):
        source = source.convert("RGB")
        width = self.crop_size * 2
        gap = 8
        overview = source.resize((width, self.overview_height), Image.Resampling.LANCZOS)
        parent = _crop_around(source, parent_point, self.crop_size)
        child = _crop_around(source, child_point, self.crop_size)
        canvas = Image.new(
            "RGB", (width, self.overview_height + gap + self.crop_size), "white"
        )
        canvas.paste(overview, (0, 0))
        canvas.paste(parent, (0, self.overview_height + gap))
        canvas.paste(child, (self.crop_size, self.overview_height + gap))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            canvas.save(os.path.join(out_dir, f"depth_{depth}_spatial_comparison.png"))

        point, raw = self._ground(instruction, canvas)
        if point is None:
            return {"decision": "undecidable", "evidence": "comparison grounding failed"}
        px = float(point[0]) * canvas.width
        py = float(point[1]) * canvas.height
        if py < self.overview_height:
            global_point = [px / canvas.width * source.width, py / self.overview_height * source.height]
            parent_distance = math.dist(global_point, parent_point)
            child_distance = math.dist(global_point, child_point)
            decision = "child" if child_distance < parent_distance else "parent"
            evidence = "target grounded in overview nearest to " + decision
        else:
            decision = "parent" if px < self.crop_size else "child"
            evidence = "target grounded in the matched " + decision + " panel"
        return {"decision": decision, "evidence": evidence, "raw": raw}
