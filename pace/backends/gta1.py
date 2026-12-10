"""Transformers adapter for GTA1-7B and GTA1-32B."""

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
    smart_resize,
)

from .gta1_parsing import click_to_normalized_result
from .qwen_inference_budget import (
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PIXELS,
)


SYSTEM_PROMPT_TEMPLATE = (
    "You are a GUI agent. You are given a task and a screenshot of the screen. "
    "You need to perform a series of pyautogui actions to complete the task."
)

CHAT_SYSTEM_PROMPT = (
    "You are a helpful multimodal assistant. Follow the user's instruction "
    "and respond exactly in the requested format."
)


class GTA1Model:
    """Shared checkpoint-native adapter for the 7B and 32B GTA1 models."""

    CHAT_MAX_PIXELS = QWEN_MAX_PIXELS
    CHAT_MAX_NEW_TOKENS = QWEN_MAX_NEW_TOKENS

    def load_model(self, model_path: str):
        # Load the standard Qwen2.5-VL processor without trust_remote_code.
        # The GTA1 checkpoint sets processor_class="OpenCUAProcessor", which
        # is a custom processor without a chat template. Using AutoProcessor
        # with trust_remote_code=False falls back to the standard
        # Qwen2_5_VLProcessor, whose chat template is compatible with the
        # model's <|image_pad|> / vision feature alignment.
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=True,
            min_pixels=3136,
            max_pixels=4096 * 2160,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).eval()
        print(
            "[gta1] attention implementation:",
            getattr(self.model.config, "_attn_implementation", "unknown"),
        )

    def _extract_images(self, messages):
        images = []
        for message in messages:
            content = message.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image":
                        image = item.get("image")
                        if isinstance(image, Image.Image):
                            images.append(image)
        return images

    def _resize(self, image: Image.Image, max_pixels: int) -> Image.Image:
        processor = self.processor.image_processor
        resized_height, resized_width = smart_resize(
            image.height,
            image.width,
            factor=processor.patch_size * processor.merge_size,
            min_pixels=processor.patch_size ** 2 * processor.merge_size ** 2 * 16,
            max_pixels=max_pixels,
        )
        return image.resize((resized_width, resized_height))

    def _generate(self, messages, max_new_tokens: int) -> str:
        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        images = self._extract_images(messages)
        inputs = self.processor(
            text=[text],
            images=images if images else None,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        trimmed = generated[:, inputs["input_ids"].shape[-1]:]
        return self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0]

    @torch.inference_mode()
    def ground_only_positive(self, instruction: str, image) -> dict:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a path or PIL.Image")
        resized = self._resize(image.convert("RGB"), max_pixels=QWEN_MAX_PIXELS)
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            height=resized.height, width=resized.width
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image", "image": resized},
                {"type": "text", "text": instruction},
            ]},
        ]
        raw = self._generate(messages, max_new_tokens=QWEN_MAX_NEW_TOKENS)
        parsed = click_to_normalized_result(raw, resized.width, resized.height)
        return {
            "result": "positive" if parsed["point"] is not None else "negative",
            "format": "gta1_xy",
            "raw_response": raw,
            "point": parsed["point"],
        }

    @torch.inference_mode()
    def chat_text(self, prompt: str, image_paths=None) -> str:
        content = []
        for image in image_paths or []:
            if isinstance(image, str):
                image = Image.open(image).convert("RGB")
            resized = self._resize(
                image.convert("RGB"), max_pixels=self.CHAT_MAX_PIXELS
            )
            content.append({"type": "image", "image": resized})
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        return self._generate(
            messages, max_new_tokens=self.CHAT_MAX_NEW_TOKENS
        )
