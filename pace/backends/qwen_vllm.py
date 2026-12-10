"""Offline vLLM adapter for Qwen-VL grounding and multimodal chat.

This deliberately mirrors ``Qwen3VLModel``'s public interface so the existing
Soft-EMZ pipeline and result format do not need to know which inference engine
is underneath.
"""

import json
import os
import re

# The evaluation process imports torch and may initialize CUDA before this
# backend is built. vLLM's default ``fork`` worker cannot safely reinitialize
# CUDA, so select the supported spawn path before importing vLLM.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from PIL import Image
from transformers import AutoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize

from .qwen3vl import (
    _build_messages,
    _guard_aspect,
    _img2b64,
    _trim_to_json,
)
from .qwen_action_parsing import parse_qwen_tool_action
from .qwen_coordinates import coordinate_canvas, output_to_resized_pixels
from .qwen_inference_budget import (
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PIXELS,
    QWEN_MIN_PIXELS,
)
from .ui_vision_prompt import (
    UI_VISION_DEFAULT_MAX_NEW_TOKENS,
    UI_VISION_QWEN25_PROMPT,
    parse_ui_vision_qwen25,
)


def _engine_setting(name: str, default: str) -> str:
    """Read PACE settings while accepting the first launcher aliases."""
    return os.environ.get(
        f"PACE_VLLM_{name}", os.environ.get(f"VLLM_{name}", default)
    )


def _mm_cache_engine_kwargs() -> dict:
    """vLLM kwargs that disable the multimodal preprocessor cache.

    The mirrored mm-input cache can desync during long multi-image runs and
    raise 'Expected a cached item for mm_hash', after which every VLM call
    fails and the run degenerates to coordinate fallbacks. The cache only
    memoizes deterministic image preprocessing, so disabling it never changes
    model output -- it only reprocesses images. The engine argument was renamed
    across vLLM versions, so probe ``EngineArgs`` (``LLM`` forwards ``**kwargs``
    to it) and fall back to the size env var. Set PACE_VLLM_MM_CACHE=1 to
    keep the cache enabled.
    """
    if _engine_setting("MM_CACHE", "0") != "0":
        return {}
    fields: set = set()
    try:
        from vllm import EngineArgs
        fields = set(getattr(EngineArgs, "__dataclass_fields__", {}).keys())
    except Exception:
        fields = set()
    if "disable_mm_preprocessor_cache" in fields:
        return {"disable_mm_preprocessor_cache": True}
    if "mm_processor_cache_gb" in fields:
        return {"mm_processor_cache_gb": 0}
    os.environ.setdefault("VLLM_MM_INPUT_CACHE_GIB", "0")
    return {}


def _grounding_prompt_style() -> str:
    style = os.environ.get("PACE_QWEN_PROMPT_STYLE", "tool_call")
    if style not in {"tool_call", "plain_point"}:
        raise ValueError(
            "PACE_QWEN_PROMPT_STYLE must be tool_call or plain_point"
        )
    return style


def _build_plain_point_messages(
    image: Image.Image,
    instruction: str,
    screen_w: int,
    screen_h: int,
):
    return [
        {
            "role": "system",
            "content": [{
                "type": "text",
                "text": "You are a helpful multimodal assistant.",
            }],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64," + _img2b64(image)
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "In this UI screenshot, what is the position of the "
                        "element corresponding to the command "
                        f'"{instruction}" (with point)? Return only [x, y] in '
                        f"pixel coordinates for this {screen_w}x{screen_h} image."
                    ),
                },
            ],
        },
    ]


def _parse_plain_coordinate(response: str):
    number = r"-?(?:\d+(?:\.\d*)?|\.\d+)"
    groups = re.findall(rf"[\[(]\s*({number})\s*,\s*({number})\s*[\])]", response)
    if groups:
        return [float(value) for value in groups[-1]]
    return None


class QwenVLLMModel:
    TRUST_REMOTE_CODE = True
    CHAT_MIN_PIXELS = QWEN_MIN_PIXELS
    CHAT_MAX_PIXELS = QWEN_MAX_PIXELS
    CHAT_MAX_NEW_TOKENS = QWEN_MAX_NEW_TOKENS
    # Soft-guidance ablation: this backend routes the red-box hint into the
    # tool_call SYSTEM prompt instead of the task slot (see _build_messages).
    supports_guidance_hint = True

    def __init__(self):
        self.llm = None
        self.processor = None
        self.abs_coords = True
        self.max_images = int(_engine_setting("MAX_IMAGES", "6"))
        self.generation_config = {
            "max_new_tokens": QWEN_MAX_NEW_TOKENS,
            "temperature": 0.0,
        }

    def load_model(
        self, model_path: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    ):
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "qwen_vllm requires the optional vLLM dependency. "
                "Install it with: pip install -r requirements-vllm.txt"
            ) from exc

        self._sampling_params_cls = SamplingParams
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=self.TRUST_REMOTE_CODE
        )
        if getattr(self.processor.tokenizer, "pad_token_id", None) is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        image_processor = self.processor.image_processor
        patch_size = image_processor.patch_size
        merge_size = image_processor.merge_size
        is_ui_vision_official = (
            getattr(self, "grounding_protocol", None) == "ui_vision_official"
            and self.abs_coords
        )
        min_pixels = (
            getattr(image_processor, "min_pixels", QWEN_MIN_PIXELS)
            if is_ui_vision_official else QWEN_MIN_PIXELS
        )
        max_pixels = (
            getattr(image_processor, "max_pixels", QWEN_MAX_PIXELS)
            if is_ui_vision_official else QWEN_MAX_PIXELS
        )
        enforce_eager = _engine_setting("ENFORCE_EAGER", "1") != "0"
        mm_cache_kwargs = _mm_cache_engine_kwargs()

        self.llm = LLM(
            model=model_path,
            trust_remote_code=self.TRUST_REMOTE_CODE,
            tensor_parallel_size=int(_engine_setting("TP_SIZE", "1")),
            limit_mm_per_prompt={"image": self.max_images},
            max_model_len=int(_engine_setting("MAX_MODEL_LEN", "16384")),
            gpu_memory_utilization=float(
                _engine_setting("GPU_MEMORY_UTILIZATION", "0.85")
            ),
            enforce_eager=enforce_eager,
            dtype=_engine_setting("DTYPE", "bfloat16"),
            mm_processor_kwargs={
                "min_pixels": min_pixels,
                "max_pixels": max_pixels,
            },
            **mm_cache_kwargs,
        )
        print(
            "[qwen_vllm] offline engine: "
            f"tp={_engine_setting('TP_SIZE', '1')}, "
            f"max_images={self.max_images}, "
            f"max_model_len={_engine_setting('MAX_MODEL_LEN', '16384')}, "
            f"enforce_eager={enforce_eager}, "
            f"max_pixels={max_pixels}, "
            f"prompt_style={_grounding_prompt_style()}, "
            f"mm_cache={mm_cache_kwargs or 'default/env'}"
        )

    def set_generation_config(self, **kwargs):
        self.generation_config.update(**kwargs)

    def _sampling_params(self, *, max_tokens=None, skip_special_tokens=True):
        return self._sampling_params_cls(
            temperature=float(self.generation_config.get("temperature", 0.0)),
            max_tokens=int(
                max_tokens
                if max_tokens is not None
                else self.generation_config.get(
                    "max_new_tokens", QWEN_MAX_NEW_TOKENS
                )
            ),
            stop=["<|endoftext|>", "<|im_end|>"],
            skip_special_tokens=skip_special_tokens,
        )

    def _generate(self, prompt: str, images, *, max_tokens=None, skip_special_tokens=True) -> str:
        request = {"prompt": prompt}
        if images:
            image_data = images[0] if len(images) == 1 else images
            request["multi_modal_data"] = {"image": image_data}
        outputs = self.llm.generate(
            [request],
            sampling_params=self._sampling_params(
                max_tokens=max_tokens,
                skip_special_tokens=skip_special_tokens,
            ),
            use_tqdm=False,
        )
        return outputs[0].outputs[0].text.strip()

    def _resize(self, image: Image.Image, *, min_pixels=None, max_pixels=None):
        image = _guard_aspect(image.convert("RGB"))
        image_processor = self.processor.image_processor
        patch_size = image_processor.patch_size
        merge_size = image_processor.merge_size
        is_ui_vision_official = (
            getattr(self, "grounding_protocol", None) == "ui_vision_official"
            and self.abs_coords
        )
        if min_pixels is None:
            min_pixels = (
                getattr(image_processor, "min_pixels", QWEN_MIN_PIXELS)
                if is_ui_vision_official else QWEN_MIN_PIXELS
            )
        if max_pixels is None:
            max_pixels = (
                getattr(image_processor, "max_pixels", QWEN_MAX_PIXELS)
                if is_ui_vision_official else QWEN_MAX_PIXELS
            )
        resized_height, resized_width = smart_resize(
            image.height,
            image.width,
            factor=patch_size * merge_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        return image.resize((resized_width, resized_height))

    def ground_only_positive(
        self, instruction: str, image, *, guidance_hint: str | None = None
    ) -> dict:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL image or path")

        resized = self._resize(image)
        is_ui_vision_official = (
            getattr(self, "grounding_protocol", None) == "ui_vision_official"
            and self.abs_coords
        )
        if is_ui_vision_official:
            official_text = UI_VISION_QWEN25_PROMPT.format(
                instruction=instruction
            )
            # Soft-guidance ablation: the official template has no system
            # slot, so the red-box hint (when routed here) extends the
            # official prompt text for the guided call only.
            if guidance_hint:
                official_text += " " + guidance_hint.strip()
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {
                        "url": "data:image/png;base64," + _img2b64(resized)
                    }},
                    {"type": "text", "text": official_text},
                ],
            }]
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            response = self._generate(
                prompt,
                [resized],
                max_tokens=UI_VISION_DEFAULT_MAX_NEW_TOKENS,
                skip_special_tokens=False,
            )
            parsed = parse_ui_vision_qwen25(response)
            point = parsed["point"]
            return {
                "result": "positive" if point is not None else "negative",
                "format": "relative_bbox_1000",
                "raw_response": response,
                "point": (
                    [point[0] * resized.width, point[1] * resized.height]
                    if point is not None else None
                ),
                "bbox": parsed["bbox"],
            }

        coordinate_width, coordinate_height = coordinate_canvas(
            self.abs_coords, resized.width, resized.height
        )
        prompt_style = _grounding_prompt_style()
        if prompt_style == "plain_point":
            plain_instruction = (
                instruction if not guidance_hint
                else f"{instruction} {guidance_hint.strip()}"
            )
            messages = _build_plain_point_messages(
                resized, plain_instruction, coordinate_width, coordinate_height
            )
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            response = self._generate(prompt, [resized])
        else:
            messages = _build_messages(
                resized, instruction, coordinate_width, coordinate_height,
                guidance_hint=guidance_hint,
            )
            guide_prefix = (
                '<tool_call>\n{"name": "computer_use", "arguments": '
                '{"action": "left_click", "coordinate": ['
            )
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ) + guide_prefix
            generated = self._generate(prompt, [resized])
            response = _trim_to_json(guide_prefix + generated)
            if not response.endswith("</tool_call>"):
                response += "\n</tool_call>"

        result = {
            "result": "positive",
            "format": "x1y1x2y2",
            "raw_response": response,
            "point": None,
            "bbox": None,
        }
        try:
            if prompt_style == "plain_point":
                coords = _parse_plain_coordinate(response)
                if coords is None:
                    raise ValueError("plain point response does not contain [x, y]")
            else:
                inner = response.split("<tool_call>")[1].split("</tool_call>")[0]
                obj = json.loads(_trim_to_json(inner))
                coords = obj["arguments"]["coordinate"]
            if len(coords) == 2:
                x, y = coords
            elif len(coords) == 4:
                x1, y1, x2, y2 = coords
                x, y = (x1 + x2) / 2, (y1 + y2) / 2
            else:
                raise ValueError("coordinate must have length 2 or 4")
            actual_x, actual_y = output_to_resized_pixels(
                x, y, self.abs_coords, resized.width, resized.height
            )
            result["point"] = [actual_x, actual_y]
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
        return result

    def ground_allow_negative(self, instruction: str, image):
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL image or path")

        resized = self._resize(image)
        coordinate_width, coordinate_height = coordinate_canvas(
            self.abs_coords, resized.width, resized.height
        )
        messages = _build_messages(
            resized,
            instruction,
            coordinate_width,
            coordinate_height,
            allow_wait=True,
        )
        guide_prefix = (
            '<tool_call>\n{"name": "computer_use", "arguments": {"action": '
        )
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ) + guide_prefix
        response = _trim_to_json(
            guide_prefix + self._generate(prompt, [resized])
        ) + "\n</tool_call>"
        result = {
            "result": "invalid",
            "format": "computer_use_action",
            "raw_response": response,
            "point": None,
            "explicit_refusal": False,
        }
        try:
            parsed = parse_qwen_tool_action(response)
            if parsed["explicit_refusal"]:
                result.update(result="negative", explicit_refusal=True)
                return result
            coordinates = parsed["coordinate"]
            if len(coordinates) == 2:
                x, y = coordinates
            elif len(coordinates) == 4:
                x1, y1, x2, y2 = coordinates
                x, y = (x1 + x2) / 2, (y1 + y2) / 2
            else:
                return result
            result["point"] = list(output_to_resized_pixels(
                x,
                y,
                self.abs_coords,
                resized.width,
                resized.height,
            ))
            result["result"] = "positive"
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
        return result

    def chat_text(self, prompt: str, image_paths=None) -> str:
        image_paths = image_paths or []
        image_processor = self.processor.image_processor
        patch_size = image_processor.patch_size
        merge_size = image_processor.merge_size
        default_min_pixels = QWEN_MIN_PIXELS
        default_max_pixels = QWEN_MAX_PIXELS
        min_pixels = getattr(self, "CHAT_MIN_PIXELS", default_min_pixels)
        max_pixels = getattr(self, "CHAT_MAX_PIXELS", default_max_pixels)

        images = []
        for item in image_paths:
            image = (
                Image.open(item).convert("RGB")
                if isinstance(item, str)
                else item.convert("RGB")
            )
            images.append(
                self._resize(image, min_pixels=min_pixels, max_pixels=max_pixels)
            )
        if len(images) > self.max_images:
            raise ValueError(
                f"Received {len(images)} images, but VLLM_MAX_IMAGES={self.max_images}"
            )

        user_content = [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + _img2b64(image)},
            }
            for image in images
        ]
        user_content.append({"type": "text", "text": prompt})
        messages = [
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": (
                        "You are a helpful multimodal assistant. Follow the user's "
                        "instruction and respond exactly in the requested format."
                    ),
                }],
            },
            {"role": "user", "content": user_content},
        ]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        max_tokens = getattr(self, "CHAT_MAX_NEW_TOKENS", None)
        return self._generate(text_prompt, images, max_tokens=max_tokens)
