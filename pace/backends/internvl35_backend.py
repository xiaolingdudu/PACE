"""Backend bridge for InternVL3.5 normalized grounding output."""


class InternVL35Backend:
    def __init__(self, model):
        self.model = model

    @property
    def supports_guidance_hint(self):
        # Surface the model capability so DirectGroundingRunner (and the
        # ablation runtime above it) can route the red-box hint natively.
        return bool(getattr(self.model, "supports_guidance_hint", False))

    def infer_norm_point(self, instruction, pil_img, guidance_hint=None):
        kwargs = {}
        if guidance_hint and self.supports_guidance_hint:
            kwargs["guidance_hint"] = guidance_hint
        result = self.model.ground_only_positive(
            instruction=instruction, image=pil_img, **kwargs
        )
        point = result.get("point") if isinstance(result, dict) else None
        if point is None or len(point) != 2:
            return None, result
        try:
            x = max(0.0, min(1.0, float(point[0])))
            y = max(0.0, min(1.0, float(point[1])))
        except (TypeError, ValueError):
            return None, result
        return (x, y), result
