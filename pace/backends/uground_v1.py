"""UGround-V1 adapter for the 2B and 7B Qwen2-VL checkpoints."""

from PIL import Image
import torch
from transformers import (
    AutoProcessor,
    GenerationConfig,
    Qwen2VLForConditionalGeneration,
)

from .qwen3vl import Qwen3VLModel, _guard_aspect, _img2b64, smart_resize
from .uground_parsing import point_to_normalized_result
from .qwen_inference_budget import (
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PIXELS,
    QWEN_MIN_PIXELS,
)
from .ui_vision_prompt import (
    UI_VISION_DEFAULT_MAX_NEW_TOKENS,
    UI_VISION_UGROUND_PROMPT,
)


GROUNDING_PROMPT = """Your task is to help the user identify the precise coordinates (x, y) of a specific area/element/object on the screen based on a description.

- Your response should aim to point to the center or a representative point within the described area/element/object as accurately as possible.
- If the description is unclear or ambiguous, infer the most relevant area or element based on its likely context or purpose.
- Your answer should be a single string (x, y) corresponding to the point of the interest.

Description: {instruction}

Answer:"""


class UGroundV1Model(Qwen3VLModel):
    """Shared inference adapter for UGround-V1-2B and UGround-V1-7B."""

    CHAT_MIN_PIXELS = QWEN_MIN_PIXELS
    CHAT_MAX_PIXELS = QWEN_MAX_PIXELS
    CHAT_MAX_NEW_TOKENS = QWEN_MAX_NEW_TOKENS

    def load_model(self, model_path: str):
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        if getattr(self.processor.tokenizer, "pad_token_id", None) is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).eval()
        self.generation_config = GenerationConfig.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        ).to_dict()
        self.generation_config.update(do_sample=False, temperature=0.0)
        print(
            "[uground] attention implementation:",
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

        image_processor = self.processor.image_processor
        patch_size = image_processor.patch_size
        merge_size = image_processor.merge_size
        resized_height, resized_width = smart_resize(
            image.height,
            image.width,
            factor=patch_size * merge_size,
            min_pixels=(
                getattr(image_processor, "min_pixels", QWEN_MIN_PIXELS)
                if is_ui_vision_official else QWEN_MIN_PIXELS
            ),
            max_pixels=(
                getattr(image_processor, "max_pixels", QWEN_MAX_PIXELS)
                if is_ui_vision_official else QWEN_MAX_PIXELS
            ),
        )
        resized = image.resize((resized_width, resized_height))
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + _img2b64(resized)
                }},
                {"type": "text", "text": (
                    UI_VISION_UGROUND_PROMPT
                    if is_ui_vision_official else GROUNDING_PROMPT
                ).format(
                    instruction=instruction
                )},
            ],
        }]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt], images=[resized], padding=True,
            return_tensors="pt"
        ).to(self.model.device)
        if is_ui_vision_official:
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=UI_VISION_DEFAULT_MAX_NEW_TOKENS,
                do_sample=False,
            )
        else:
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=QWEN_MAX_NEW_TOKENS,
                do_sample=False,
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
        parsed = point_to_normalized_result(raw)
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "relative_point_1000",
            "raw_response": raw,
            "point": parsed["point"],
        }
