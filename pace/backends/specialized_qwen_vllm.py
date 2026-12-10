"""Thin model-native adapters on the shared offline Qwen vLLM engine."""

from PIL import Image
from transformers import AutoTokenizer

from .gta1 import SYSTEM_PROMPT_TEMPLATE
from .gta1_parsing import (
    click_to_normalized_result as parse_gta1,
    normalize_gta1_media_tokens,
)
from .gui_g2_parsing import bbox_to_normalized_result
from .qwen3vl import _img2b64
from .qwen_inference_budget import (
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PIXELS,
    QWEN_MIN_PIXELS,
)
from .qwen_vllm import QwenVLLMModel
from .mmbench_gui_l2_prompt import (
    L2_UI_TARS_MAX_NEW_TOKENS,
    L2_UI_TARS_MAX_PIXELS,
    L2_UI_TARS_MIN_PIXELS,
    L2_UI_TARS_PROMPT,
    UI_TARS_NATIVE_PROMPT,
    ui_tars_prompt_for_protocol,
)
from .uground_parsing import point_to_normalized_result
from .ui_tars_parsing import click_to_normalized_result as parse_ui_tars
from .ui_vision_prompt import (
    UI_VISION_DEFAULT_MAX_NEW_TOKENS,
    UI_VISION_UI_TARS_MAX_NEW_TOKENS,
    UI_VISION_UI_TARS_PROMPT,
    UI_VISION_UGROUND_PROMPT,
    parse_ui_vision_ui_tars,
)

# Guard the established non-MMBench adapter contract while the benchmark uses
# its separately released prompt profile.
assert "click(point='x1 y1')" in UI_TARS_NATIVE_PROMPT


UGROUND_PROMPT = """Your task is to help the user identify the precise coordinates (x, y) of a specific area/element/object on the screen based on a description.

- Your response should aim to point to the center or a representative point within the described area/element/object as accurately as possible.
- If the description is unclear or ambiguous, infer the most relevant area or element based on its likely context or purpose.
- Your answer should be a single string (x, y) corresponding to the point of the interest.

Description: {instruction}

Answer:"""


class _SpecializedQwenVLLMModel(QwenVLLMModel):
    CHAT_MIN_PIXELS = QWEN_MIN_PIXELS
    CHAT_MAX_PIXELS = QWEN_MAX_PIXELS
    CHAT_MAX_NEW_TOKENS = QWEN_MAX_NEW_TOKENS
    # The specialized adapters override the grounding entrypoints WITHOUT a
    # guidance_hint parameter; keep the inherited flag off so soft guidance
    # falls back to appending the hint to the instruction (never TypeError).
    supports_guidance_hint = False

    def _grounding_response(
        self,
        instruction,
        image,
        prompt,
        *,
        max_tokens,
        max_pixels=QWEN_MAX_PIXELS,
        min_pixels=None,
        system_prompt=None,
    ):
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a path or PIL.Image")
        resized = self._resize(
            image.convert("RGB"),
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + _img2b64(resized)
                },
            },
            {"type": "text", "text": prompt.format(instruction=instruction)},
        ]
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        raw = self._generate(text_prompt, [resized], max_tokens=max_tokens)
        return raw, resized


class GuiG2VLLMModel(_SpecializedQwenVLLMModel):
    def ground_only_positive(self, instruction: str, image) -> dict:
        prompt = (
            "Outline the position corresponding to the instruction: "
            "{instruction}. The output should be only [x1,y1,x2,y2]."
        )
        raw, resized = self._grounding_response(
            instruction, image, prompt, max_tokens=QWEN_MAX_NEW_TOKENS
        )
        parsed = bbox_to_normalized_result(raw, resized.width, resized.height)
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "x1y1x2y2",
            "raw_response": raw,
            "bbox": parsed["bbox"],
            "point": parsed["point"],
        }


class UITarsVLLMModel(_SpecializedQwenVLLMModel):
    def ground_only_positive(self, instruction: str, image) -> dict:
        is_ui_vision_official = (
            getattr(self, "grounding_protocol", None) == "ui_vision_official"
        )
        is_mmbench_gui_l2 = (
            getattr(self, "grounding_protocol", None) == "mmbench_gui_l2"
        )
        raw, resized = self._grounding_response(
            instruction,
            image,
            (
                UI_VISION_UI_TARS_PROMPT
                if is_ui_vision_official
                else ui_tars_prompt_for_protocol(
                    getattr(self, "grounding_protocol", None)
                )
            ),
            max_tokens=(
                UI_VISION_UI_TARS_MAX_NEW_TOKENS
                if is_ui_vision_official
                else (
                    L2_UI_TARS_MAX_NEW_TOKENS
                    if is_mmbench_gui_l2 else QWEN_MAX_NEW_TOKENS
                )
            ),
            min_pixels=(
                getattr(self.processor.image_processor, "min_pixels", QWEN_MIN_PIXELS)
                if is_ui_vision_official
                else (
                    L2_UI_TARS_MIN_PIXELS
                    if is_mmbench_gui_l2 else QWEN_MIN_PIXELS
                )
            ),
            max_pixels=(
                getattr(self.processor.image_processor, "max_pixels", QWEN_MAX_PIXELS)
                if is_ui_vision_official
                else (
                    L2_UI_TARS_MAX_PIXELS
                    if is_mmbench_gui_l2 else QWEN_MAX_PIXELS
                )
            ),
        )
        parsed = (
            parse_ui_vision_ui_tars(raw)
            if is_ui_vision_official
            else parse_ui_tars(raw, resized.width, resized.height)
        )
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "point",
            "raw_response": raw,
            "point": parsed["point"],
        }


class UGroundVLLMModel(_SpecializedQwenVLLMModel):
    def ground_only_positive(self, instruction: str, image) -> dict:
        is_ui_vision_official = (
            getattr(self, "grounding_protocol", None) == "ui_vision_official"
        )
        raw, _ = self._grounding_response(
            instruction,
            image,
            UI_VISION_UGROUND_PROMPT if is_ui_vision_official else UGROUND_PROMPT,
            max_tokens=(
                UI_VISION_DEFAULT_MAX_NEW_TOKENS
                if is_ui_vision_official else QWEN_MAX_NEW_TOKENS
            ),
            min_pixels=(
                getattr(self.processor.image_processor, "min_pixels", QWEN_MIN_PIXELS)
                if is_ui_vision_official else QWEN_MIN_PIXELS
            ),
            max_pixels=(
                getattr(self.processor.image_processor, "max_pixels", QWEN_MAX_PIXELS)
                if is_ui_vision_official else QWEN_MAX_PIXELS
            ),
        )
        parsed = point_to_normalized_result(raw)
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "relative_point_1000",
            "raw_response": raw,
            "point": parsed["point"],
        }


class GTA1VLLMModel(_SpecializedQwenVLLMModel):
    # GTA1 advertises an OpenCUA/TikTokenV3 tokenizer that is incompatible
    # with vLLM's standard Qwen2.5-VL multimodal processor.  The checkpoint
    # weights use the standard Qwen2.5-VL vocabulary, so mirror the working
    # Transformers adapter and ignore the custom processor implementation.
    TRUST_REMOTE_CODE = False

    def load_model(self, model_path: str):
        super().load_model(model_path)
        # GTA1's OpenCUA tokenizer owns the checkpoint-native chat template.
        # Keep it outside the vLLM engine: vLLM 0.23 cannot insert TikTokenV3
        # into Qwen2_5_VLProcessor, while rendered prompt text remains valid.
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )

    def _native_prompt(self, text: str, image_count: int, system_prompt: str):
        content = [
            {"type": "image", "image": f"image_{index}"}
            for index in range(image_count)
        ]
        content.append({"type": "text", "text": text})
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        prompt = self.prompt_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return normalize_gta1_media_tokens(prompt)

    def ground_only_positive(self, instruction: str, image) -> dict:
        if isinstance(image, str):
            source = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            source = image.convert("RGB")
        else:
            raise TypeError("image must be a path or PIL.Image")
        resized = self._resize(source, max_pixels=QWEN_MAX_PIXELS)
        prompt = self._native_prompt(
            instruction,
            image_count=1,
            system_prompt=SYSTEM_PROMPT_TEMPLATE,
        )
        raw = self._generate(
            prompt, [resized], max_tokens=QWEN_MAX_NEW_TOKENS
        )
        parsed = parse_gta1(raw, resized.width, resized.height)
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "gta1_xy",
            "raw_response": raw,
            "point": parsed["point"],
        }

    def chat_text(self, prompt: str, image_paths=None) -> str:
        images = []
        for item in image_paths or []:
            image = (
                Image.open(item).convert("RGB")
                if isinstance(item, str)
                else item.convert("RGB")
            )
            images.append(
                self._resize(image, max_pixels=self.CHAT_MAX_PIXELS)
            )
        text_prompt = self._native_prompt(
            prompt,
            image_count=len(images),
            system_prompt=(
                "You are a helpful multimodal assistant. Follow the user's "
                "instruction and respond exactly in the requested format."
            ),
        )
        return self._generate(
            text_prompt, images, max_tokens=self.CHAT_MAX_NEW_TOKENS
        )


class UIVenusVLLMModel(_SpecializedQwenVLLMModel):
    def __init__(self, variant: str):
        super().__init__()
        if variant not in {"7b", "72b"}:
            raise ValueError(f"Unsupported UI-Venus variant: {variant}")
        self.variant = variant

    def inference(self, instruction, image_path, use_top_k=False, k=2):
        del use_top_k, k
        if self.variant == "72b":
            prompt = (
                'Output the bounding box in the image corresponding to the '
                'instruction "{instruction}" with grounding. The output should '
                "be only [x1,y1,x2,y2]."
            )
        else:
            prompt = (
                "Outline the position corresponding to the instruction: "
                "{instruction}. The output should be only [x1,y1,x2,y2]."
            )
        raw, resized = self._grounding_response(
            instruction,
            image_path,
            prompt,
            max_tokens=QWEN_MAX_NEW_TOKENS,
            min_pixels=QWEN_MIN_PIXELS,
        )
        parsed = bbox_to_normalized_result(raw, resized.width, resized.height)
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "x1y1x2y2",
            "raw_response": raw,
            "bbox": parsed["bbox"],
            "point": parsed["point"],
        }
