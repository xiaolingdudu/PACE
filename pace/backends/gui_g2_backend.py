"""Backend bridge for GUI-G2's already-normalized model output."""


class GuiG2Backend:
    def __init__(self, model):
        self.model = model

    def infer_norm_point(self, instruction, pil_img):
        result = self.model.ground_only_positive(
            instruction=instruction, image=pil_img
        )
        point = result.get("point") if isinstance(result, dict) else None
        if point is None or len(point) != 2:
            return None, result
        try:
            return (float(point[0]), float(point[1])), result
        except (TypeError, ValueError):
            return None, result
