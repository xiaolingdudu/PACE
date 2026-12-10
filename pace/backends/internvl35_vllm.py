"""Offline vLLM adapter for official custom-format InternVL3.5 models."""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from PIL import Image

from .internvl35 import _grounding_prompt, _open_image
from .internvl35_parsing import parse_internvl_grounding


def _engine_setting(name: str, default: str) -> str:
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


def _messages_for_images(
    prompt: str, image_count: int, *, system_hint: str | None = None
) -> list[dict]:
    if image_count <= 0:
        content = prompt
    elif image_count == 1:
        content = f"<image>\n{prompt}"
    else:
        placeholders = "\n".join(
            f"Image-{index}: <image>"
            for index in range(1, image_count + 1)
        )
        content = f"{placeholders}\n{prompt}"
    messages: list[dict] = []
    if system_hint:
        messages.append({"role": "system", "content": system_hint.strip()})
    messages.append({"role": "user", "content": content})
    return messages


class InternVL35VLLMModel:
    # Soft-guidance ablation: route the red-box hint into a SYSTEM message
    # instead of appending it to the task prompt (see ground_only_positive).
    supports_guidance_hint = True

    def __init__(self):
        self.llm = None
        self.tokenizer = None
        self._sampling_params_cls = None
        self.stop_token_ids = []
        self.max_images = int(_engine_setting("MAX_IMAGES", "6"))
        self.generation_config = {
            "max_new_tokens": 256,
            "temperature": 0.0,
        }

    def load_model(self, model_path: str):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self._sampling_params_cls = SamplingParams
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False
        )
        stop_tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|end|>"]
        self.stop_token_ids = [
            token_id
            for token_id in (
                self.tokenizer.convert_tokens_to_ids(token)
                for token in stop_tokens
            )
            if token_id is not None and token_id >= 0
        ]
        enforce_eager = _engine_setting("ENFORCE_EAGER", "0") != "0"
        mm_cache_kwargs = _mm_cache_engine_kwargs()
        self.llm = LLM(
            model=model_path,
            trust_remote_code=True,
            tensor_parallel_size=int(_engine_setting("TP_SIZE", "1")),
            limit_mm_per_prompt={"image": self.max_images, "video": 0},
            max_model_len=int(_engine_setting("MAX_MODEL_LEN", "32768")),
            gpu_memory_utilization=float(
                _engine_setting("GPU_MEMORY_UTILIZATION", "0.85")
            ),
            enforce_eager=enforce_eager,
            dtype=_engine_setting("DTYPE", "bfloat16"),
            **mm_cache_kwargs,
        )
        print(
            "[internvl35_vllm] offline engine: "
            f"tp={_engine_setting('TP_SIZE', '1')}, "
            f"dtype={_engine_setting('DTYPE', 'bfloat16')}, "
            f"max_images={self.max_images}, "
            f"max_model_len={_engine_setting('MAX_MODEL_LEN', '32768')}, "
            f"enforce_eager={enforce_eager}, "
            f"mm_cache={mm_cache_kwargs or 'default/env'}"
        )

    def set_generation_config(self, **kwargs):
        self.generation_config.update(kwargs)

    def _sampling_params(self):
        return self._sampling_params_cls(
            temperature=float(self.generation_config.get("temperature", 0.0)),
            max_tokens=int(self.generation_config.get("max_new_tokens", 256)),
            stop_token_ids=self.stop_token_ids,
        )

    def _generate(
        self, prompt: str, images: list[Image.Image], *, system_hint: str | None = None
    ) -> str:
        messages = _messages_for_images(prompt, len(images), system_hint=system_hint)
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        request = {"prompt": rendered}
        if images:
            image_data = images[0] if len(images) == 1 else images
            request["multi_modal_data"] = {"image": image_data}
        outputs = self.llm.generate(
            [request],
            sampling_params=self._sampling_params(),
            use_tqdm=False,
        )
        return outputs[0].outputs[0].text.strip()

    def ground_only_positive(self, instruction: str, image, *, guidance_hint: str | None = None) -> dict:
        raw = self._generate(
            _grounding_prompt(instruction), [_open_image(image)],
            system_hint=guidance_hint,
        )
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
        return self._generate(prompt, images)
