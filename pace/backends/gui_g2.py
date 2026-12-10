"""GUI-G2 grounding model adapter.

GUI-G2 is a Qwen2.5-VL checkpoint trained to emit one bounding box in the
processed-image pixel frame.  This adapter preserves that official prompt and
converts the predicted box center to normalized coordinates for PACE.
"""

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .qwen3vl import Qwen3VLModel, _guard_aspect, _img2b64, smart_resize
from .gui_g2_parsing import bbox_to_normalized_result
from .qwen_inference_budget import (
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PIXELS,
    QWEN_MIN_PIXELS,
)


class GuiG2Model(Qwen3VLModel):
    """Qwen2.5-VL GUI-G2 with its checkpoint-native grounding prompt."""

    CHAT_MIN_PIXELS = QWEN_MIN_PIXELS
    CHAT_MAX_PIXELS = QWEN_MAX_PIXELS
    CHAT_MAX_NEW_TOKENS = QWEN_MAX_NEW_TOKENS

    def load_model(self, model_path: str = "inclusionAI/GUI-G2-7B"):
        """Load GUI-G2 with the checkpoint's official inference settings."""
        self.processor = AutoProcessor.from_pretrained(model_path)
        if getattr(self.processor.tokenizer, "pad_token_id", None) is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).eval()
        print(
            "[gui_g2] attention implementation:",
            getattr(self.model.config, "_attn_implementation", "unknown"),
        )

    @torch.inference_mode()
    def ground_only_positive(self, instruction: str, image) -> dict:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a path or PIL.Image")
        image = _guard_aspect(image.convert("RGB"))

        patch_size = self.processor.image_processor.patch_size
        merge_size = self.processor.image_processor.merge_size
        resized_height, resized_width = smart_resize(
            image.height,
            image.width,
            factor=patch_size * merge_size,
            min_pixels=QWEN_MIN_PIXELS,
            max_pixels=QWEN_MAX_PIXELS,
        )
        resized = image.resize((resized_width, resized_height))

        prompt = (
            "Outline the position corresponding to the instruction: "
            f"{instruction}. The output should be only [x1,y1,x2,y2]."
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + _img2b64(resized)
                }},
                {"type": "text", "text": prompt},
            ],
        }]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt], images=[resized], padding=True, return_tensors="pt"
        ).to(self.model.device)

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
        parsed = bbox_to_normalized_result(raw, resized_width, resized_height)
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "x1y1x2y2",
            "raw_response": raw,
            "bbox": parsed["bbox"],
            "point": parsed["point"],
        }
