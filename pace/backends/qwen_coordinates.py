"""Coordinate conventions used by Qwen-VL model generations."""


def uses_absolute_coordinates(model_type: str) -> bool:
    """Only Qwen2.5-VL emits coordinates in resized-image pixels."""
    normalized = (model_type or "").lower().replace("-", "_")
    return "qwen2_5" in normalized or "qwen2.5" in normalized


def coordinate_canvas(
    abs_coords: bool,
    resized_width: int,
    resized_height: int,
) -> tuple[int, int]:
    """Return the coordinate space that should be advertised in the prompt."""
    if abs_coords:
        return int(resized_width), int(resized_height)
    return 1000, 1000


def output_to_resized_pixels(
    x: float,
    y: float,
    abs_coords: bool,
    resized_width: int,
    resized_height: int,
) -> tuple[float, float]:
    """Map a generated point into resized-image pixel coordinates."""
    if abs_coords:
        return float(x), float(y)
    return (
        float(x) / 1000.0 * float(resized_width),
        float(y) / 1000.0 * float(resized_height),
    )
