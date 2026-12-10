"""Minimal region-selection controls for ablations."""

from __future__ import annotations

import hashlib
import random


class RandomRegionScorer:
    """Select a stable random subset independently for every sample."""

    def __init__(self, seed: int = 42):
        self.seed = int(seed)

    def select_regions(
        self, image_path, instruction, regions, image_width, image_height,
        top_k=3, out_dir=None, depth=0,
    ):
        del image_width, image_height, out_dir, depth
        material = f"{self.seed}|{image_path}|{instruction}".encode("utf-8")
        sample_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
        ids = sorted(int(r["cluster_id"]) for r in regions)
        random.Random(sample_seed).shuffle(ids)
        selected = ids[:max(0, min(int(top_k), len(ids)))]
        return {
            "selector": "ablation_random",
            "selected_region_ids": selected,
            "answerability": "control",
            "reason": "Deterministic per-sample random control.",
        }


class AllRegionScorer:
    def select_regions(
        self, image_path, instruction, regions, image_width, image_height,
        top_k=3, out_dir=None, depth=0,
    ):
        del image_path, instruction, image_width, image_height, top_k, out_dir, depth
        return {
            "selector": "ablation_all",
            "selected_region_ids": [int(r["cluster_id"]) for r in regions],
            "answerability": "control",
            "reason": "All proposed regions are retained.",
        }
