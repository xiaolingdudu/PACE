"""Official custom-format Transformers adapter for InternVL3.5."""

from __future__ import annotations

import itertools
from typing import Sequence

import torch
from PIL import Image

from .internvl35_parsing import parse_internvl_grounding


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _grounding_prompt(instruction: str) -> str:
    return (
        "Locate the single UI element described below. Return only its "
        "bounding box as [[x1, y1, x2, y2]], using integer coordinates on "
        "a [0, 1000] canvas.\n"
        f"Description: {instruction}\nAnswer:"
    )


def _build_transform(input_size: int):
    import torchvision.transforms as transforms
    from torchvision.transforms.functional import InterpolationMode

    return transforms.Compose([
        transforms.Lambda(
            lambda image: image.convert("RGB")
            if image.mode != "RGB" else image
        ),
        transforms.Resize(
            (input_size, input_size),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _closest_ratio(aspect_ratio, ratios, width, height, image_size):
    best_ratio = (1, 1)
    best_difference = float("inf")
    area = width * height
    for ratio in ratios:
        target_aspect = ratio[0] / ratio[1]
        difference = abs(aspect_ratio - target_aspect)
        if difference < best_difference:
            best_difference = difference
            best_ratio = ratio
        elif difference == best_difference:
            target_area = image_size * image_size * ratio[0] * ratio[1]
            if area > 0.5 * target_area:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = 12,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> list[Image.Image]:
    """Tile an image using the official InternVL dynamic-resolution recipe."""

    width, height = image.size
    aspect_ratio = width / max(1, height)
    ratios = {
        ratio
        for count in range(min_num, max_num + 1)
        for ratio in itertools.product(range(1, count + 1), repeat=2)
        if min_num <= ratio[0] * ratio[1] <= max_num
    }
    ordered_ratios = sorted(ratios, key=lambda ratio: ratio[0] * ratio[1])
    columns, rows = _closest_ratio(
        aspect_ratio, ordered_ratios, width, height, image_size
    )
    target_width = image_size * columns
    target_height = image_size * rows
    resized = image.convert("RGB").resize(
        (target_width, target_height), Image.Resampling.BICUBIC
    )

    tiles = []
    for index in range(columns * rows):
        left = (index % columns) * image_size
        top = (index // columns) * image_size
        tiles.append(
            resized.crop((left, top, left + image_size, top + image_size))
        )
    if use_thumbnail and len(tiles) > 1:
        tiles.append(
            image.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BICUBIC
            )
        )
    return tiles


def _load_pixels(image: Image.Image) -> torch.Tensor:
    transform = _build_transform(448)
    tiles = dynamic_preprocess(image, image_size=448, max_num=12)
    return torch.stack([transform(tile) for tile in tiles])


def _open_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    raise TypeError("image must be a path or PIL.Image")


class InternVL35Model:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.generation_config = {
            "max_new_tokens": 256,
            "do_sample": False,
        }

    def load_model(self, model_path: str):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False
        )
        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            device_map="auto",
        ).eval()

    def set_generation_config(self, **kwargs):
        self.generation_config.update(kwargs)

    def _pixel_values(self, images: Sequence[Image.Image]):
        tensors = [_load_pixels(image) for image in images]
        counts = [tensor.size(0) for tensor in tensors]
        pixels = torch.cat(tensors, dim=0).to(dtype=torch.bfloat16)
        device = getattr(self.model, "device", None)
        if device is not None:
            pixels = pixels.to(device=device)
        return pixels, counts

    @staticmethod
    def _question(prompt: str, image_count: int) -> str:
        if image_count == 0:
            return prompt
        if image_count == 1:
            return f"<image>\n{prompt}"
        placeholders = "\n".join(
            f"Image-{index}: <image>" for index in range(1, image_count + 1)
        )
        return f"{placeholders}\n{prompt}"

    def _chat(self, prompt: str, images: Sequence[Image.Image]) -> str:
        if images:
            pixels, counts = self._pixel_values(images)
        else:
            pixels, counts = None, None
        kwargs = {}
        if counts is not None:
            kwargs["num_patches_list"] = counts
        return self.model.chat(
            self.tokenizer,
            pixels,
            self._question(prompt, len(images)),
            dict(self.generation_config),
            history=None,
            return_history=False,
            **kwargs,
        )

    def ground_only_positive(self, instruction: str, image) -> dict:
        raw = self._chat(_grounding_prompt(instruction), [_open_image(image)])
        parsed = parse_internvl_grounding(raw)
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "relative_box_1000",
            "raw_response": raw,
            "bbox": parsed["bbox"],
            "point": parsed["point"],
        }

    def chat_text(self, prompt: str, image_paths=None) -> str:
        images = [_open_image(path) for path in (image_paths or [])]
        return self._chat(prompt, images)
