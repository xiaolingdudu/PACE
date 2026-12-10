"""UI-TARS-1.5-7B adapter for ScreenSpot-Pro grounding."""

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .qwen3vl import Qwen3VLModel, _guard_aspect, _img2b64, smart_resize
from .ui_tars_parsing import click_to_normalized_result
from .qwen_inference_budget import (
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PIXELS,
    QWEN_MIN_PIXELS,
)
from .mmbench_gui_l2_prompt import (
    L2_UI_TARS_MAX_NEW_TOKENS,
    L2_UI_TARS_MAX_PIXELS,
    L2_UI_TARS_MIN_PIXELS,
    L2_UI_TARS_PROMPT,
    ui_tars_prompt_for_protocol,
)
from .ui_vision_prompt import (
    UI_VISION_UI_TARS_MAX_NEW_TOKENS,
    UI_VISION_UI_TARS_PROMPT,
    parse_ui_vision_ui_tars,
)


class UITars15Model(Qwen3VLModel):
    """Qwen2.5-VL UI-TARS checkpoint with its native grounding action."""

    CHAT_MIN_PIXELS = QWEN_MIN_PIXELS
    CHAT_MAX_PIXELS = QWEN_MAX_PIXELS
    CHAT_MAX_NEW_TOKENS = QWEN_MAX_NEW_TOKENS

    def load_model(self, model_path: str):
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        if getattr(self.processor.tokenizer, "pad_token_id", None) is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).eval()
        print(
            "[ui_tars] attention implementation:",
            getattr(self.model.config, "_attn_implementation", "unknown"),
        )

    @torch.inference_mode()
    def ground_only_positive(self, instruction: str, image) -> dict:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a path or PIL.Image")
        image = _guard_aspect(image.convert("RGB"))
        is_ui_vision_official = (
            getattr(self, "grounding_protocol", None) == "ui_vision_official"
        )
        is_mmbench_gui_l2 = (
            getattr(self, "grounding_protocol", None) == "mmbench_gui_l2"
        )
        image_processor = self.processor.image_processor
        min_pixels = (
            getattr(image_processor, "min_pixels", QWEN_MIN_PIXELS)
            if is_ui_vision_official
            else (L2_UI_TARS_MIN_PIXELS if is_mmbench_gui_l2 else QWEN_MIN_PIXELS)
        )
        max_pixels = (
            getattr(image_processor, "max_pixels", QWEN_MAX_PIXELS)
            if is_ui_vision_official
            else (L2_UI_TARS_MAX_PIXELS if is_mmbench_gui_l2 else QWEN_MAX_PIXELS)
        )
        patch_size = image_processor.patch_size
        merge_size = image_processor.merge_size
        resized_height, resized_width = smart_resize(
            image.height,
            image.width,
            factor=patch_size * merge_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        resized = image.resize((resized_width, resized_height))
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + _img2b64(resized)
                }},
                {"type": "text", "text": (
                    UI_VISION_UI_TARS_PROMPT
                    if is_ui_vision_official
                    else ui_tars_prompt_for_protocol(
                        getattr(self, "grounding_protocol", None)
                    )
                ).format(
                    instruction=instruction
                )},
            ],
        }]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt], images=[resized], padding=True, return_tensors="pt"
        ).to(self.model.device)
        if is_ui_vision_official:
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=UI_VISION_UI_TARS_MAX_NEW_TOKENS,
                do_sample=False,
            )
        elif is_mmbench_gui_l2:
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=L2_UI_TARS_MAX_NEW_TOKENS,
                do_sample=False,
            )
        else:
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=QWEN_MAX_NEW_TOKENS, do_sample=False
            )
        trimmed = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        parsed = (
            parse_ui_vision_ui_tars(raw)
            if is_ui_vision_official
            else click_to_normalized_result(raw, resized_width, resized_height)
        )
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "point",
            "raw_response": raw,
            "point": parsed["point"],
        }
