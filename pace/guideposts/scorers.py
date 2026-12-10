"""Scorer abstraction for cluster search.

Provides a pluggable scoring interface for the path-based beam search
(search.py) to make two decisions at each depth level:
  1. select_clusters: which clusters to recurse into
  2. select_element:  which element to click within a terminal path

Two implementations are provided:

  VLMClusterScorer — PRODUCTION METHOD
    The formal scoring strategy. Crops cluster regions, overlays numbered
    element boxes, constructs structured prompts, calls a VLM backend,
    and parses JSON responses. This is the intended method for real
    evaluation. Backend-agnostic: accepts any callable of the form
        vlm_call(prompt: str, image_paths: list[str]) -> str
    On any failure (VLM call error, JSON parse failure, invalid IDs),
    returns no regions so the caller can run the original image unchanged.

  HeuristicClusterScorer — SMOKE-TEST FALLBACK ONLY
    Lightweight position-keyword matching (top/right/bottom/left/center)
    with distance scoring. No VLM, no external model. Exists purely to:
      - Verify the pipeline runs end-to-end without a VLM backend
      - Serve as automatic fallback when VLMClusterScorer fails
    NOT suitable for real evaluation. Results from heuristic scoring
    should not be reported as method performance.
"""

import json
import math
import os
import re
import tempfile
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Callable

from PIL import Image, ImageDraw, ImageFont


class FatalVLLMEngineError(BaseException):
    """vLLM engine entered an unrecoverable state and the run must abort.

    Subclasses ``BaseException`` (not ``Exception``) on purpose: the per-call
    handlers below catch ``Exception`` and degrade to a heuristic/no-op
    fallback, which is correct for transient parse errors but catastrophic for
    an engine-level fault such as the multimodal preprocessor cache desyncing
    ("Expected a cached item for mm_hash"). Once that happens every subsequent
    VLM call fails the same way, so a whole run silently degenerates to
    coordinate fallbacks over many hours. Raising a ``BaseException`` skips the
    ``except Exception`` fallbacks and propagates to the top level so the job
    fails fast instead of wasting hours producing invalid predictions.
    """


_FATAL_VLLM_MARKERS = (
    "expected a cached item",  # vLLM V1 multimodal input cache desync
    "mm_hash",
)


def _is_fatal_vllm_error(exc: BaseException) -> bool:
    """True when ``exc`` signals an unrecoverable vLLM engine fault."""
    message = str(exc).lower()
    return any(marker in message for marker in _FATAL_VLLM_MARKERS)


def _raise_if_fatal_vllm(exc: BaseException) -> None:
    """Abort the whole run on an engine-level fault instead of degrading."""
    if _is_fatal_vllm_error(exc):
        raise FatalVLLMEngineError(
            f"vLLM multimodal cache desync ('{exc}'); aborting run instead of "
            "degrading every prediction to a fallback. Re-run with the mm "
            "preprocessor cache disabled."
        ) from exc


def _proc_tmp_base() -> str:
    """Per-process temp base for transient crop artifacts.

    Scoping by PID keeps the 8 data-parallel workers from overwriting each
    other's crop files (which would feed the wrong image to the VLM), while
    generic (non-coordinate) filenames make each worker reuse a bounded set
    of files instead of piling up one per sample.
    """
    return os.path.join(tempfile.gettempdir(), f"pace_p{os.getpid()}")


# ===========================================================================
# Position keyword helpers (shared between heuristic & VLM fallback)
# ===========================================================================

_POSITION_KEYWORDS = {
    "top":    ["top", "upper", "above", "top-right", "top-left"],
    "bottom": ["bottom", "lower", "below", "down"],
    "left":   ["left"],
    "right":  ["right"],
    "center": ["center", "middle", "central"],
}


def _extract_direction_hints(instruction: str) -> List[str]:
    """Extract spatial direction hints from an instruction string."""
    text = instruction.lower()
    hints = []
    for direction, keywords in _POSITION_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                hints.append(direction)
                break
    return hints


def _get_font(size: int = 14):
    """Try to load a TrueType font; fall back to default bitmap."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ===========================================================================
# Abstract base
# ===========================================================================

class BaseClusterScorer(ABC):
    """Abstract interface for cluster and element scoring in cluster search."""

    @abstractmethod
    def select_clusters(
        self,
        image_path: str,
        instruction: str,
        clusters: List[dict],
        elements: List[dict],
        image_width: int,
        image_height: int,
        beam_size: int,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        """Select top clusters to recurse into.

        Args:
            image_path: Path to the full screenshot.
            instruction: Natural-language description of the target element.
            clusters: List of cluster dicts from cluster_ui_elements().
            elements: List of element dicts in the current working set.
            image_width: Image width in pixels.
            image_height: Image height in pixels.
            beam_size: Maximum number of clusters to select.
            out_dir: Optional directory to save debug artifacts.
            depth: Current recursion depth (for debug file naming).

        Returns:
            {
                "selected_cluster_ids": [int, ...],
                "reason": str,
                "details": {...}  # optional extra info
            }
        """
        raise NotImplementedError

    @abstractmethod
    def select_element(
        self,
        image_path: str,
        instruction: str,
        candidate_elements: List[dict],
        image_width: int,
        image_height: int,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        """Select the best-matching element from candidates.

        Args:
            image_path: Path to the full screenshot.
            instruction: Natural-language description of the target element.
            candidate_elements: List of element dicts to choose from.
            image_width: Image width in pixels.
            image_height: Image height in pixels.
            out_dir: Optional directory to save debug artifacts.
            depth: Current recursion depth (for debug file naming).

        Returns:
            {
                "selected_element": {...},   # the chosen element dict
                "reason": str,
                "details": {...}  # optional extra info
            }
        """
        raise NotImplementedError


# ===========================================================================
# Heuristic scorer — SMOKE-TEST FALLBACK ONLY
# ===========================================================================

class HeuristicClusterScorer(BaseClusterScorer):
    """SMOKE-TEST FALLBACK: position-keyword heuristic scorer.

    WARNING: This is NOT the production scoring method. It exists only to:
      - Verify the search pipeline runs without a VLM backend
      - Serve as automatic fallback when VLMClusterScorer fails

    Uses simple keyword matching (top/right/bottom/left/center) combined
    with geometric distance. Results from this scorer should NOT be
    reported as method performance.

    For real evaluation, use VLMClusterScorer.
    """

    def _score_cluster(
        self,
        cluster: dict,
        instruction: str,
        image_width: int,
        image_height: int,
    ) -> float:
        """Heuristic cluster relevance score (higher = better)."""
        score = 0.0
        hints = _extract_direction_hints(instruction)

        cx, cy = cluster["center"]
        nx = cx / image_width if image_width > 0 else 0.5
        ny = cy / image_height if image_height > 0 else 0.5

        if "top" in hints and ny < 0.35:
            score += 1.5
        if "bottom" in hints and ny > 0.65:
            score += 1.5
        if "left" in hints and nx < 0.35:
            score += 1.5
        if "right" in hints and nx > 0.65:
            score += 1.5
        if "center" in hints and 0.3 <= nx <= 0.7 and 0.3 <= ny <= 0.7:
            score += 1.5

        # Mild penalty for very large clusters
        x1, y1, x2, y2 = cluster["bbox"]
        area_ratio = ((x2 - x1) * (y2 - y1)) / max(image_width * image_height, 1)
        score -= area_ratio * 0.5

        return score

    def _select_element_heuristic(
        self,
        elements: List[dict],
        instruction: str,
        image_width: int,
        image_height: int,
    ) -> dict:
        """Pick the best element by position keyword + distance."""
        hints = _extract_direction_hints(instruction)

        if hints:
            targets = {
                "top": 0.15, "bottom": 0.85,
                "left": 0.15, "right": 0.85,
                "center": 0.5,
            }
            tx = targets.get("left", 0.5) if "left" in hints else (
                targets.get("right", 0.5) if "right" in hints else 0.5
            )
            ty = targets.get("top", 0.5) if "top" in hints else (
                targets.get("bottom", 0.5) if "bottom" in hints else 0.5
            )

            best_el = None
            best_dist = float("inf")
            for el in elements:
                ex1, ey1, ex2, ey2 = el["bbox"]
                enx = (ex1 + ex2) / 2.0 / max(image_width, 1)
                eny = (ey1 + ey2) / 2.0 / max(image_height, 1)
                d = math.sqrt((enx - tx) ** 2 + (eny - ty) ** 2)
                if d < best_dist:
                    best_dist = d
                    best_el = el
            if best_el is not None:
                return best_el

        # Fallback: closest to geometric center of all candidates
        cx_sum, cy_sum = 0.0, 0.0
        for el in elements:
            x1, y1, x2, y2 = el["bbox"]
            cx_sum += (x1 + x2) / 2.0
            cy_sum += (y1 + y2) / 2.0
        n = len(elements)
        ccx, ccy = cx_sum / n, cy_sum / n

        best_el = None
        best_dist = float("inf")
        for el in elements:
            x1, y1, x2, y2 = el["bbox"]
            ecx = (x1 + x2) / 2.0
            ecy = (y1 + y2) / 2.0
            d = math.sqrt((ecx - ccx) ** 2 + (ecy - ccy) ** 2)
            if d < best_dist:
                best_dist = d
                best_el = el

        return best_el if best_el is not None else elements[0]

    def select_clusters(
        self,
        image_path: str,
        instruction: str,
        clusters: List[dict],
        elements: List[dict],
        image_width: int,
        image_height: int,
        beam_size: int,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        scored = []
        for cl in clusters:
            s = self._score_cluster(cl, instruction, image_width, image_height)
            scored.append((s, cl))
        scored.sort(key=lambda x: x[0], reverse=True)

        top = [cl for _, cl in scored[:beam_size]]
        selected_ids = [cl["cluster_id"] for cl in top]

        hints = _extract_direction_hints(instruction)
        hints_str = ", ".join(hints) if hints else "none"
        reason = (
            f"Heuristic: scored {len(clusters)} clusters, "
            f"selected top-{len(top)} (beam={beam_size}). "
            f"Direction hints: [{hints_str}]."
        )
        return {
            "selected_cluster_ids": selected_ids,
            "reason": reason,
            "details": {
                "scores": [
                    {"cluster_id": cl["cluster_id"], "score": round(s, 4)}
                    for s, cl in scored
                ]
            },
        }

    def select_element(
        self,
        image_path: str,
        instruction: str,
        candidate_elements: List[dict],
        image_width: int,
        image_height: int,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        selected = self._select_element_heuristic(
            candidate_elements, instruction, image_width, image_height
        )
        return {
            "selected_element": selected,
            "reason": f"Heuristic: selected element {selected['element_id']} "
                      f"by position keyword matching.",
            "details": {},
        }


# ===========================================================================
# VLM scorer — PRODUCTION METHOD
# ===========================================================================

class VLMClusterScorer(BaseClusterScorer):
    """PRODUCTION METHOD: VLM-based cluster and element scorer.

    This is the formal scoring strategy for UI cluster search. It:
      - Crops cluster regions from the screenshot
      - Overlays numbered bounding boxes on elements
      - Constructs structured prompts asking VLM to select clusters/elements
      - Parses JSON responses with robust fallback extraction
      - On any failure, automatically falls back to HeuristicClusterScorer

    Backend-agnostic: accepts any callable with signature
        vlm_call(prompt: str, image_paths: list[str]) -> str

    Wire in your VLM (OpenAI, Qwen-VL, local model, etc.):
        def my_vlm(prompt, image_paths):
            # call your VLM API
            return response_text

        scorer = VLMClusterScorer(vlm_call=my_vlm)
    """

    def __init__(self, vlm_call: Optional[Callable] = None):
        """
        Args:
            vlm_call: Callable with signature
                      (prompt: str, image_paths: list[str]) -> str
                      If None, all calls will fall back to heuristic.
        """
        self._vlm_call = vlm_call
        self._fallback = HeuristicClusterScorer()
        self._debug_counter = 0

    def _save_debug(
        self, out_dir: Optional[str], depth: int, stage: str,
        prompt: str, raw_output: str, image_paths: List[str],
    ) -> None:
        """Save prompt, raw output, and referenced images to debug dir."""
        if out_dir is None:
            return
        debug_dir = os.path.join(out_dir, "debug_prompts")
        os.makedirs(debug_dir, exist_ok=True)
        prefix = f"d{depth}_{stage}_{self._debug_counter}"
        self._debug_counter += 1

        prompt_path = os.path.join(debug_dir, f"{prefix}_prompt.txt")
        with open(prompt_path, "w", encoding="utf-8") as f:
            f.write(prompt)

        output_path = os.path.join(debug_dir, f"{prefix}_output.txt")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(raw_output if raw_output else "(empty)")

    def _make_cluster_crop(
        self,
        image: Image.Image,
        cluster: dict,
        elements: List[dict],
        out_dir: Optional[str],
        depth: int,
        idx: int,
    ) -> str:
        """Crop the cluster region from the full image, draw element IDs.

        Returns the path to the saved crop image.
        """
        x1, y1, x2, y2 = cluster["bbox"]
        crop = image.crop((x1, y1, x2, y2)).convert("RGB")
        draw = ImageDraw.Draw(crop)
        font = _get_font(max(16, min(28, (x2 - x1) // 30)))

        cluster_eids = set(cluster.get("element_ids", []))
        for el in elements:
            if el["element_id"] not in cluster_eids:
                continue
            ex1, ey1, ex2, ey2 = el["bbox"]
            # Translate to crop-local coordinates
            lx1, ly1 = ex1 - x1, ey1 - y1
            lx2, ly2 = ex2 - x1, ey2 - y1
            # Draw bbox
            for offset in range(2):
                draw.rectangle(
                    [lx1 - offset, ly1 - offset, lx2 + offset, ly2 + offset],
                    outline=(255, 255, 0),
                )
            # Draw element ID label
            label = str(el["element_id"])
            bbox_text = draw.textbbox((lx1, max(0, ly1 - 18)), label, font=font)
            draw.rectangle(
                [bbox_text[0] - 1, bbox_text[1] - 1,
                 bbox_text[2] + 1, bbox_text[3] + 1],
                fill=(0, 0, 0),
            )
            draw.text((lx1, max(0, ly1 - 18)), label,
                      fill=(255, 255, 0), font=font)

        # Save crop
        crop_dir = os.path.join(out_dir or _proc_tmp_base(), "vlm_crops")
        os.makedirs(crop_dir, exist_ok=True)
        crop_path = os.path.join(crop_dir, f"cluster_d{depth}_c{idx}.png")
        crop.save(crop_path)
        return crop_path

    def _make_elements_image(
        self,
        image: Image.Image,
        candidate_elements: List[dict],
        out_dir: Optional[str],
        depth: int,
    ) -> str:
        """Draw all candidate elements with IDs on the full image.

        Returns the path to the saved annotated image.
        """
        annotated = image.copy().convert("RGB")
        draw = ImageDraw.Draw(annotated)
        font = _get_font(16)

        for el in candidate_elements:
            ex1, ey1, ex2, ey2 = el["bbox"]
            for offset in range(2):
                draw.rectangle(
                    [ex1 - offset, ey1 - offset, ex2 + offset, ey2 + offset],
                    outline=(255, 100, 100),
                )
            label = str(el["element_id"])
            bbox_text = draw.textbbox((ex1, max(0, ey1 - 18)), label, font=font)
            draw.rectangle(
                [bbox_text[0] - 1, bbox_text[1] - 1,
                 bbox_text[2] + 1, bbox_text[3] + 1],
                fill=(0, 0, 0),
            )
            draw.text((ex1, max(0, ey1 - 18)), label,
                      fill=(255, 100, 100), font=font)

        crop_dir = os.path.join(out_dir or _proc_tmp_base(), "vlm_crops")
        os.makedirs(crop_dir, exist_ok=True)
        img_path = os.path.join(crop_dir, f"elements_d{depth}.png")
        annotated.save(img_path)
        return img_path

    def _parse_json_from_text(self, text: str) -> Optional[dict]:
        """Extract JSON object from VLM response text.

        Tries:
          1. Parse the entire text as JSON
          2. Find ```json ... ``` code blocks
          3. Find first { ... } substring
        """
        if not text:
            return None

        # 1. Direct parse
        try:
            return json.loads(text.strip())
        except (json.JSONDecodeError, ValueError):
            pass

        # 2. Code block extraction
        code_block = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
        if code_block:
            try:
                return json.loads(code_block.group(1).strip())
            except (json.JSONDecodeError, ValueError):
                pass

        # 3. First { ... } substring
        brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except (json.JSONDecodeError, ValueError):
                pass

        return None

    # ------------------------------------------------------------------
    # select_clusters
    # ------------------------------------------------------------------

    def select_clusters(
        self,
        image_path: str,
        instruction: str,
        clusters: List[dict],
        elements: List[dict],
        image_width: int,
        image_height: int,
        beam_size: int,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        """Ask VLM to select which clusters to recurse into."""

        # If no VLM callable, fall back immediately
        if self._vlm_call is None:
            return self._fallback.select_clusters(
                image_path, instruction, clusters, elements,
                image_width, image_height, beam_size, out_dir, depth,
            )

        # Generate crop images for each cluster
        with Image.open(image_path) as img:
            crop_paths = []
            for i, cl in enumerate(clusters):
                cp = self._make_cluster_crop(img, cl, elements, out_dir, depth, i)
                crop_paths.append(cp)

        # Build prompt
        cluster_descriptions = []
        for cl in clusters:
            x1, y1, x2, y2 = cl["bbox"]
            cluster_descriptions.append(
                f"  Cluster {cl['cluster_id']}: bbox=[{x1},{y1},{x2},{y2}], "
                f"num_elements={cl['num_elements']}, "
                f"center=({cl['center'][0]:.0f},{cl['center'][1]:.0f})"
            )
        cluster_info = "\n".join(cluster_descriptions)

        prompt = (
            f"You are a GUI grounding assistant. You are given a screenshot "
            f"and a user instruction. Your task is to determine which region "
            f"(cluster) of the screen is most likely to contain the target "
            f"UI element described by the instruction.\n\n"
            f"User instruction: \"{instruction}\"\n\n"
            f"The screenshot has been divided into {len(clusters)} clusters. "
            f"Each cluster crop image is provided separately, with yellow "
            f"boxes and element IDs overlaid.\n\n"
            f"Cluster metadata:\n{cluster_info}\n\n"
            f"Please select the top-1 or top-2 clusters most likely to contain "
            f"the target element. Respond with ONLY a JSON object in this format:\n"
            f'{{"selected_cluster_ids": [<id1>, ...], '
            f'"answerability": "high" or "medium" or "low", '
            f'"reason": "one sentence explanation"}}\n\n'
            f"Do not include any other text."
        )

        # Call VLM
        try:
            raw_output = self._vlm_call(prompt, crop_paths)
        except Exception as e:
            _raise_if_fatal_vllm(e)
            print(f"[VLMScorer] VLM call failed: {e}. Falling back to heuristic.")
            self._save_debug(out_dir, depth, "select_clusters_error", prompt, str(e), crop_paths)
            return self._fallback.select_clusters(
                image_path, instruction, clusters, elements,
                image_width, image_height, beam_size, out_dir, depth,
            )

        # Save debug
        self._save_debug(out_dir, depth, "select_clusters", prompt, raw_output, crop_paths)

        # Parse response
        parsed = self._parse_json_from_text(raw_output)
        if parsed is None or "selected_cluster_ids" not in parsed:
            print(f"[VLMScorer] Failed to parse cluster selection JSON. "
                  f"Falling back to heuristic.")
            return self._fallback.select_clusters(
                image_path, instruction, clusters, elements,
                image_width, image_height, beam_size, out_dir, depth,
            )

        # Validate cluster IDs
        valid_ids = {cl["cluster_id"] for cl in clusters}
        selected_ids = [
            cid for cid in parsed["selected_cluster_ids"]
            if cid in valid_ids
        ][:beam_size]

        if not selected_ids:
            print(f"[VLMScorer] No valid cluster IDs in VLM response. "
                  f"Falling back to heuristic.")
            return self._fallback.select_clusters(
                image_path, instruction, clusters, elements,
                image_width, image_height, beam_size, out_dir, depth,
            )

        reason = (
            f"VLM: answerability={parsed.get('answerability', 'unknown')}, "
            f"reason={parsed.get('reason', 'N/A')}"
        )
        return {
            "selected_cluster_ids": selected_ids,
            "reason": reason,
            "details": parsed,
        }

    # ------------------------------------------------------------------
    # select_element
    # ------------------------------------------------------------------

    def select_element(
        self,
        image_path: str,
        instruction: str,
        candidate_elements: List[dict],
        image_width: int,
        image_height: int,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        """Ask VLM to select the best-matching element."""

        if self._vlm_call is None:
            return self._fallback.select_element(
                image_path, instruction, candidate_elements,
                image_width, image_height, out_dir, depth,
            )

        # Generate annotated image with element IDs
        with Image.open(image_path) as img:
            annotated_path = self._make_elements_image(
                img, candidate_elements, out_dir, depth
            )

        # Build prompt
        element_descriptions = []
        for el in candidate_elements:
            x1, y1, x2, y2 = el["bbox"]
            element_descriptions.append(
                f"  Element {el['element_id']}: bbox=[{x1},{y1},{x2},{y2}], "
                f"type={el.get('type', 'icon')}, "
                f"confidence={el.get('confidence', 0):.2f}"
            )
        element_info = "\n".join(element_descriptions)

        prompt = (
            f"You are a GUI grounding assistant. You are given a screenshot "
            f"with numbered UI elements and a user instruction. Your task is "
            f"to select the element that best matches the instruction.\n\n"
            f"User instruction: \"{instruction}\"\n\n"
            f"Candidate elements:\n{element_info}\n\n"
            f"The image shows all candidates with red boxes and element IDs.\n\n"
            f"Please select the element that best matches the instruction. "
            f"Respond with ONLY a JSON object in this format:\n"
            f'{{"selected_element_id": <int>, '
            f'"confidence": "high" or "medium" or "low", '
            f'"reason": "one sentence explanation"}}\n\n'
            f"Do not include any other text."
        )

        try:
            raw_output = self._vlm_call(prompt, [annotated_path])
        except Exception as e:
            _raise_if_fatal_vllm(e)
            print(f"[VLMScorer] VLM call failed: {e}. Falling back to heuristic.")
            self._save_debug(out_dir, depth, "select_element_error", prompt, str(e), [annotated_path])
            return self._fallback.select_element(
                image_path, instruction, candidate_elements,
                image_width, image_height, out_dir, depth,
            )

        self._save_debug(out_dir, depth, "select_element", prompt, raw_output, [annotated_path])

        parsed = self._parse_json_from_text(raw_output)
        if parsed is None or "selected_element_id" not in parsed:
            print(f"[VLMScorer] Failed to parse element selection JSON. "
                  f"Falling back to heuristic.")
            return self._fallback.select_element(
                image_path, instruction, candidate_elements,
                image_width, image_height, out_dir, depth,
            )

        # Find the selected element
        sel_id = parsed["selected_element_id"]
        selected = None
        for el in candidate_elements:
            if el["element_id"] == sel_id:
                selected = el
                break

        if selected is None:
            print(f"[VLMScorer] VLM selected element_id={sel_id} which is not "
                  f"in candidates. Falling back to heuristic.")
            return self._fallback.select_element(
                image_path, instruction, candidate_elements,
                image_width, image_height, out_dir, depth,
            )

        reason = (
            f"VLM: confidence={parsed.get('confidence', 'unknown')}, "
            f"reason={parsed.get('reason', 'N/A')}"
        )
        return {
            "selected_element": selected,
            "reason": reason,
            "details": parsed,
        }


# ===========================================================================
# Shared JSON parsing helper (module-level, reused by region scorer/verifier)
# ===========================================================================

def _parse_json_from_text(text: str) -> Optional[dict]:
    """Extract a JSON object from VLM response text.

    Tries, in order: direct parse, ```json ...``` code block, first {...}.
    """
    if not text:
        return None
    try:
        return json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        pass
    code_block = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if code_block:
        try:
            return json.loads(code_block.group(1).strip())
        except (json.JSONDecodeError, ValueError):
            pass
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except (json.JSONDecodeError, ValueError):
            pass
    return None


# ===========================================================================
# Region scorer for region-guided PACE — PRODUCTION METHOD
# ===========================================================================

class GroundingRegionScorer:
    """Route regions using a coordinate-native GUI grounding model.

    Action-specialized models such as GTA1 reliably emit click coordinates
    but do not reliably follow a general JSON region-selection prompt.  This
    scorer asks the model to ground the original instruction on the numbered
    overview, then ranks regions by geometric distance to that semantic point.
    """

    def __init__(self, grounding_model):
        self._model = grounding_model
        self._heuristic = HeuristicClusterScorer()

    def _fallback(self, regions, instruction, image_width, image_height, top_k):
        scored = [
            (
                self._heuristic._score_cluster(
                    region, instruction, image_width, image_height
                ),
                region,
            )
            for region in regions
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [region for _, region in scored[:top_k]]
        return {
            "selector": "legacy_json",
            "selected_region_ids": [
                region["cluster_id"] for region in selected
            ],
            "answerability": "low",
            "target_description": "",
            "reason": f"Native grounding failed; heuristic region selection "
                      f"(top-{len(selected)}).",
            "details": {
                "grounding_point": None,
                "scores": [
                    {
                        "region_id": region["cluster_id"],
                        "score": round(score, 4),
                    }
                    for score, region in scored
                ],
            },
        }

    @staticmethod
    def _distance_to_region(point, region):
        x, y = point
        x1, y1, x2, y2 = region["bbox"]
        dx = max(x1 - x, 0, x - x2)
        dy = max(y1 - y, 0, y - y2)
        distance = math.hypot(dx, dy)
        area = max(1, (x2 - x1) * (y2 - y1))
        return distance, area

    def select_regions(
        self,
        image_path: str,
        instruction: str,
        regions: List[dict],
        image_width: int,
        image_height: int,
        top_k: int = 2,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        if not regions:
            return self._fallback(
                regions, instruction, image_width, image_height, top_k
            )

        from pace.zoom.visualize import draw_numbered_regions

        vis_dir = os.path.join(out_dir or _proc_tmp_base(), "region_scorer")
        os.makedirs(vis_dir, exist_ok=True)
        overview = draw_numbered_regions(
            image_path,
            regions,
            os.path.join(vis_dir, f"regions_d{depth}.png"),
        )
        try:
            prediction = self._model.ground_only_positive(
                instruction=instruction,
                image=overview,
            ) or {}
            point = prediction.get("point")
            if point is None or len(point) != 2:
                raise ValueError("grounding model returned no point")
            point_px = [
                int(round(max(0.0, min(1.0, float(point[0]))) * image_width)),
                int(round(max(0.0, min(1.0, float(point[1]))) * image_height)),
            ]
        except Exception as exc:
            print(
                f"[GroundingRegionScorer] Native grounding failed: {exc}. "
                "Using heuristic fallback."
            )
            return self._fallback(
                regions, instruction, image_width, image_height, top_k
            )

        ranked = sorted(
            regions,
            key=lambda region: self._distance_to_region(point_px, region),
        )
        ids = [region["cluster_id"] for region in ranked[:top_k]]
        best_distance, _ = self._distance_to_region(point_px, ranked[0])
        return {
            "selector": "legacy_json",
            "selected_region_ids": ids,
            "answerability": "high" if best_distance == 0 else "medium",
            "target_description": "native grounding point",
            "reason": "Regions ranked by distance to the model's click proposal.",
            "details": {
                "grounding_point": point_px,
                "raw_response": prediction.get("raw_response", ""),
            },
        }


class CoordinateRegionScorer:
    """Project a model-native grounding point onto candidate regions.

    This is a format-free fallback for JSON region selection.  The loaded
    grounding backbone predicts one normalized point on the original image;
    regions are then ranked by distance from that semantic point.  If the
    backbone cannot produce a point, guidance is skipped instead of injecting
    a hand-written positional heuristic.
    """

    def __init__(self, ground_fn: Callable, selector_name: str = "json_coordinate"):
        self._ground_fn = ground_fn
        self._selector_name = selector_name

    @staticmethod
    def _distance_to_region(point, region):
        x, y = point
        x1, y1, x2, y2 = region["bbox"]
        dx = max(x1 - x, 0, x - x2)
        dy = max(y1 - y, 0, y - y2)
        distance = math.hypot(dx, dy)
        area = max(1, (x2 - x1) * (y2 - y1))
        return distance, area

    def _no_op(self, reason: str, raw_response=None):
        return {
            "selector": self._selector_name,
            "selected_region_ids": [],
            "answerability": "low",
            "target_description": "",
            "reason": reason,
            "fallback": "no_op",
            "details": {"raw_response": raw_response},
        }

    def select_regions(
        self,
        image_path: str,
        instruction: str,
        regions: List[dict],
        image_width: int,
        image_height: int,
        top_k: int = 2,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        del out_dir, depth
        if not regions:
            return self._no_op("No regions; full-image localization fallback.")

        try:
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
            point, raw = self._ground_fn(instruction, image)
            if point is None or len(point) != 2:
                raise ValueError("grounding backbone returned no point")
            x_norm = max(0.0, min(1.0, float(point[0])))
            y_norm = max(0.0, min(1.0, float(point[1])))
            x = int(round(x_norm * max(0, image_width - 1)))
            y = int(round(y_norm * max(0, image_height - 1)))
        except Exception as exc:
            return self._no_op(
                "Native coordinate unavailable; full-image localization fallback.",
                str(exc),
            )

        ranked = sorted(
            regions,
            key=lambda region: self._distance_to_region((x, y), region),
        )
        ids = [region["cluster_id"] for region in ranked[:top_k]]
        best_distance, _ = self._distance_to_region((x, y), ranked[0])
        return {
            "selector": self._selector_name,
            "selected_region_ids": ids,
            "answerability": "high" if best_distance == 0 else "medium",
            "target_description": "native grounding point",
            "reason": "Regions projected from the model's native coordinate.",
            "fallback": "native_coordinate",
            "details": {
                "grounding_point": [x, y],
                "raw_response": raw,
            },
        }


class VLMRegionScorer:
    """Select the top-k candidate regions most likely to contain the target.

    Unlike VLMClusterScorer (which drives recursive beam search and ends by
    picking a detected element), this scorer only PROPOSES regions. The final
    click is produced later by PACE free-coordinate regression inside the
    chosen region — so we are not bound by the detector selecting the exact box.

    Dual-resolution input to the VLM:
      - a full screenshot with numbered region boxes (global context)
      - one high-resolution crop per region (local detail)

    Backend-agnostic: vlm_call(prompt: str, image_paths: list[str]) -> str.
    On failure, either returns no regions or restores the historical heuristic
    fallback, depending on ``heuristic_fallback``.
    """

    def __init__(
        self,
        vlm_call: Optional[Callable] = None,
        heuristic_fallback: bool = False,
        fallback_scorer=None,
        selector_name: str = "legacy_json",
    ):
        if heuristic_fallback and fallback_scorer is not None:
            raise ValueError(
                "Choose either heuristic_fallback or fallback_scorer, not both."
            )
        self._vlm_call = vlm_call
        self._fallback_scorer = fallback_scorer
        self._selector_name = selector_name
        self._heuristic = (
            HeuristicClusterScorer() if heuristic_fallback else None
        )

    def _fallback_name(self):
        if self._fallback_scorer is not None:
            return "native-coordinate"
        return "heuristic" if self._heuristic is not None else "no-op"

    def _no_op(self, reason, raw_response=None):
        return {
            "selector": self._selector_name,
            "selected_region_ids": [],
            "answerability": "low",
            "target_description": "",
            "reason": reason,
            "details": {"raw_response": raw_response},
        }

    def _fallback(
        self, regions, instruction, image_width, image_height, top_k,
        reason, raw_response=None, image_path=None, out_dir=None, depth=0,
    ):
        if self._fallback_scorer is not None:
            result = self._fallback_scorer.select_regions(
                image_path=image_path,
                instruction=instruction,
                regions=regions,
                image_width=image_width,
                image_height=image_height,
                top_k=top_k,
                out_dir=out_dir,
                depth=depth,
            )
            result.setdefault("details", {})["json_failure"] = {
                "reason": reason,
                "raw_response": raw_response,
            }
            return result
        if self._heuristic is None:
            return self._no_op(reason, raw_response)

        scored = [
            (
                self._heuristic._score_cluster(
                    region, instruction, image_width, image_height
                ),
                region,
            )
            for region in regions
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [region for _, region in scored[:top_k]]
        return {
            "selector": self._selector_name,
            "selected_region_ids": [
                region["cluster_id"] for region in selected
            ],
            "answerability": "low",
            "target_description": "",
            "reason": f"Heuristic region selection (top-{len(selected)}).",
            "details": {
                "fallback_reason": reason,
                "raw_response": raw_response,
                "scores": [
                    {
                        "region_id": region["cluster_id"],
                        "score": round(score, 4),
                    }
                    for score, region in scored
                ],
            },
        }

    def select_regions(
        self,
        image_path: str,
        instruction: str,
        regions: List[dict],
        image_width: int,
        image_height: int,
        top_k: int = 2,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        if not regions:
            return self._no_op("No regions; no-op guidance fallback.")
        if self._vlm_call is None:
            return self._fallback(
                regions, instruction, image_width, image_height, top_k,
                "No region selector; no-op guidance fallback.",
                image_path=image_path, out_dir=out_dir, depth=depth,
            )

        from pace.zoom.visualize import draw_numbered_regions, crop_region

        vis_dir = os.path.join(out_dir or _proc_tmp_base(), "region_scorer")
        os.makedirs(vis_dir, exist_ok=True)
        full_numbered = draw_numbered_regions(
            image_path, regions, os.path.join(vis_dir, f"regions_d{depth}.png"))
        crop_paths = [
            crop_region(image_path, r["bbox"],
                        os.path.join(vis_dir, f"region_d{depth}_R{r['cluster_id']}.png"))
            for r in regions
        ]

        region_lines = []
        for r in regions:
            x1, y1, x2, y2 = r["bbox"]
            region_lines.append(
                f"  Region {r['cluster_id']}: bbox=[{x1},{y1},{x2},{y2}], "
                f"num_elements={r['num_elements']}, "
                f"center=({r['center'][0]:.0f},{r['center'][1]:.0f})"
            )
        region_info = "\n".join(region_lines)

        prompt = (
            f"You are a GUI grounding assistant. You are given a full screenshot "
            f"with numbered candidate regions (labeled R<id>), followed by one "
            f"high-resolution crop per region. Decide which region(s) most likely "
            f"contain the target described by the instruction. You do NOT need to "
            f"locate the exact pixel — only pick the region(s).\n\n"
            f"User instruction: \"{instruction}\"\n\n"
            f"Regions:\n{region_info}\n\n"
            f"Select the top-{top_k} most likely regions. Respond with ONLY a JSON "
            f"object in this exact format:\n"
            f'{{"selected_region_ids": [<id>, ...], '
            f'"answerability": "high" or "medium" or "low", '
            f'"target_description": "short description of the target", '
            f'"reason": "one sentence explanation"}}\n\n'
            f"Do not include any other text."
        )

        try:
            raw = self._vlm_call(prompt, [full_numbered] + crop_paths)
        except Exception as e:
            _raise_if_fatal_vllm(e)
            print(
                f"[VLMRegionScorer] VLM call failed: {e}. "
                f"Using {self._fallback_name()} fallback."
            )
            return self._fallback(
                regions, instruction, image_width, image_height, top_k,
                "Region selector call failed; no-op guidance fallback.",
                str(e),
                image_path=image_path, out_dir=out_dir, depth=depth,
            )

        parsed = _parse_json_from_text(raw)
        if parsed is None or "selected_region_ids" not in parsed:
            print(
                "[VLMRegionScorer] Failed to parse region JSON. "
                f"Using {self._fallback_name()} fallback."
            )
            return self._fallback(
                regions, instruction, image_width, image_height, top_k,
                "Region JSON unavailable; no-op guidance fallback.", raw,
                image_path=image_path, out_dir=out_dir, depth=depth,
            )

        valid = {r["cluster_id"] for r in regions}
        ids = [i for i in parsed["selected_region_ids"] if i in valid][:top_k]
        if not ids:
            print(
                "[VLMRegionScorer] No valid region ids. "
                f"Using {self._fallback_name()} fallback."
            )
            return self._fallback(
                regions, instruction, image_width, image_height, top_k,
                "No valid region ids; no-op guidance fallback.", raw,
                image_path=image_path, out_dir=out_dir, depth=depth,
            )

        return {
            "selector": self._selector_name,
            "selected_region_ids": ids,
            "answerability": parsed.get("answerability", "unknown"),
            "target_description": parsed.get("target_description", ""),
            "reason": parsed.get("reason", "N/A"),
            "details": parsed,
        }


# ===========================================================================
# Verifier for region-guided PACE — enables verification + backtracking
# ===========================================================================

class VLMVerifier:
    """Verify whether a predicted global point actually hits the target.

    This turns the pipeline into a real search with a feedback signal: if
    verification fails, the caller can backtrack to the next candidate region.

    Dual-resolution input to the VLM:
      - full screenshot with the predicted point highlighted (global context)
      - a tight crop around the predicted point (local detail)

    Backend-agnostic: vlm_call(prompt: str, image_paths: list[str]) -> str.
    With no VLM wired (vlm_call=None), verification is a no-op that ACCEPTS
    the prediction (graceful degradation — behaves like no verifier).
    """

    def __init__(self, vlm_call: Optional[Callable] = None, crop_size: int = 256):
        self._vlm_call = vlm_call
        self._crop_size = crop_size

    def verify(
        self,
        image_path: str,
        instruction: str,
        global_point: List[int],
        region_bbox: Optional[List[int]] = None,
        image_width: int = 0,
        image_height: int = 0,
        out_dir: Optional[str] = None,
        depth: int = 0,
    ) -> dict:
        if self._vlm_call is None or global_point is None:
            return {
                "is_correct": None,
                "confidence": "skipped",
                "reason": "No VLM verifier is configured.",
                "raw_response": None,
            }

        from pace.zoom.visualize import draw_highlighted_point, crop_around_point

        vis_dir = os.path.join(out_dir or _proc_tmp_base(), "verifier")
        os.makedirs(vis_dir, exist_ok=True)
        full_hl = draw_highlighted_point(
            image_path, global_point,
            os.path.join(vis_dir, f"verify_full_d{depth}.png"),
            region_bbox=region_bbox)
        local_crop = crop_around_point(
            image_path, global_point,
            os.path.join(vis_dir, f"verify_crop_d{depth}.png"),
            crop_size=self._crop_size)

        prompt = (
            f"You are a GUI grounding verifier. The first image is a full "
            f"screenshot with a magenta crosshair marking a predicted click "
            f"point. The second image is a zoomed-in crop around that point. "
            f"Judge whether the marked point is exactly on the UI element the "
            f"instruction asks to click.\n\n"
            f"User instruction: \"{instruction}\"\n\n"
            f"Respond with ONLY a JSON object in this exact format:\n"
            f'{{"is_correct": true or false, '
            f'"confidence": "high" or "medium" or "low", '
            f'"reason": "one sentence explanation"}}\n\n'
            f"Do not include any other text."
        )

        try:
            raw = self._vlm_call(prompt, [full_hl, local_crop])
        except Exception as e:
            _raise_if_fatal_vllm(e)
            print(f"[VLMVerifier] VLM call failed: {e}. Marking as skipped.")
            return {"is_correct": None, "confidence": "skipped",
                    "reason": f"Verifier call failed ({e}).", "raw_response": None}

        parsed = _parse_json_from_text(raw)
        if parsed is None or "is_correct" not in parsed:
            print("[VLMVerifier] Failed to parse verifier JSON. Marking as skipped.")
            return {"is_correct": None, "confidence": "skipped",
                    "reason": "Verifier parse failed.", "raw_response": raw}

        return {
            "is_correct": bool(parsed["is_correct"]),
            "confidence": parsed.get("confidence", "unknown"),
            "reason": parsed.get("reason", "N/A"),
            "raw_response": raw,
        }
