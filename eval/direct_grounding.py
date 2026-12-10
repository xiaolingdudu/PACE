"""Single-call VLM grounding without search, zoom, or region guidance."""

from __future__ import annotations

import json
from typing import Any

from PIL import Image


def _raw_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    return json.dumps(raw, ensure_ascii=False, default=str)


class DirectGroundingRunner:
    """Map one backend prediction from normalized coordinates to pixels."""

    def __init__(self, backend):
        self.backend = backend

    @property
    def supports_guidance_hint(self):
        """True when the wrapped backend routes a red-box hint natively.

        The ablation runtime checks this attribute on the LOCALIZER (this
        runner), not on the underlying model, so it must be surfaced here or
        soft guidance silently falls back to instruction-append.
        """
        return bool(getattr(self.backend, "supports_guidance_hint", False))

    @staticmethod
    def _open_image(image) -> Image.Image:
        if isinstance(image, str):
            with Image.open(image) as opened:
                return opened.convert("RGB")
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        raise TypeError("image must be a path or PIL.Image")

    @staticmethod
    def _pixel_result(source: Image.Image, point, raw) -> dict:
        if point is None or len(point) != 2:
            return {
                "result": "negative",
                "point": None,
                "raw_response": _raw_text(raw),
                "explicit_refusal": bool(
                    isinstance(raw, dict) and raw.get("explicit_refusal") is True
                ),
            }

        width, height = source.size
        norm_x = max(0.0, min(1.0, float(point[0])))
        norm_y = max(0.0, min(1.0, float(point[1])))
        click_point = [
            min(width - 1, int(round(norm_x * width))),
            min(height - 1, int(round(norm_y * height))),
        ]
        return {
            "result": "positive",
            "point": click_point,
            "raw_response": _raw_text(raw),
            "explicit_refusal": False,
        }

    def ground_only_positive(
        self, instruction: str, image, *, guidance_hint: str | None = None
    ) -> dict:
        source = self._open_image(image)

        if guidance_hint and self.supports_guidance_hint:
            point, raw = self.backend.infer_norm_point(
                instruction, source, guidance_hint=guidance_hint
            )
        else:
            point, raw = self.backend.infer_norm_point(instruction, source)
        return self._pixel_result(source, point, raw)

    def ground_allow_negative(self, instruction: str, image) -> dict:
        """Run one refusal-aware action call when the backend supports it.

        Backends without an action/refusal interface retain their native point
        prediction.  A missing point is never promoted to an explicit refusal.
        """

        source = self._open_image(image)
        infer_action = getattr(self.backend, "infer_norm_action", None)
        if infer_action is None:
            point, raw = self.backend.infer_norm_point(instruction, source)
        else:
            point, raw = infer_action(instruction, source)
        return self._pixel_result(source, point, raw)
