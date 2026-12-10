# models/qwen3_vl.py
import json
import base64
from io import BytesIO
from typing import Tuple, Optional
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize

from .qwen_coordinates import coordinate_canvas, output_to_resized_pixels
from .qwen_action_parsing import parse_qwen_tool_action
from .qwen_inference_budget import (
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PIXELS,
    QWEN_MIN_PIXELS,
)
from .ui_vision_prompt import (
    UI_VISION_QWEN25_PROMPT,
    parse_ui_vision_qwen25,
)

# ============== helpers ==============
def _img2b64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def _build_tools_blob(screen_w: int, screen_h: int):
    return {
        "type": "function",
        "function": {
            "name_for_human": "computer_use",
            "name": "computer_use",
            "description": (
                "Use a mouse and keyboard to interact with a computer, and take screenshots.\n"
                f"* The screen's resolution is {screen_w}x{screen_h}.\n"
                "* Always consult the screenshot to determine coordinates before clicking."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string",
                               "enum": ["key","type","mouse_move","left_click","left_click_drag",
                                        "right_click","middle_click","double_click","scroll","wait","terminate"]},
                    "keys": {"type": "array"},
                    "text": {"type": "string"},
                    "coordinate": {"type": "array", "description": "[x,y] or [x1,y1,x2,y2] in pixels"},
                    "pixels": {"type": "number"},
                    "time": {"type": "number"},
                    "status": {"type": "string", "enum": ["success","failure"]}
                },
                "required": ["action"]
            },
            "args_format": "Format the arguments as a JSON object."
        }
    }

def _build_messages(
    image: Image.Image,
    instruction: str,
    screen_w: int,
    screen_h: int,
    *,
    allow_wait: bool = False,
    guidance_hint: str | None = None,
):
    tools_blob = _build_tools_blob(screen_w, screen_h)
    action_requirement = (
        "Respond with a left_click tool call when the requested target exists. "
        "If the requested target does not exist in the screenshot, respond with "
        "a wait tool call instead."
        if allow_wait
        else "You MUST respond with a tool call to click on the requested element."
    )
    sys_content = [
        {"type": "text", "text": "You are a helpful assistant that can click on elements in screenshots."},
        {"type": "text", "text":
            "You may call one or more functions to assist with the user query.\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n" + json.dumps(tools_blob) + "\n</tools>\n\n"
            f"IMPORTANT: {action_requirement}\n"
            "For each function call, return a json object within <tool_call>...</tool_call> tags:\n"
            "<tool_call>\n"
            "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
            "</tool_call>\n\n"
            "Example: To click at coordinates (500, 300), respond with:\n"
            "<tool_call>\n"
            "{\"name\": \"computer_use\", \"arguments\": {\"action\": \"left_click\", \"coordinate\": [500, 300]}}\n"
            "</tool_call>"
        }
    ]
    # Soft-guidance hint lives in the SYSTEM prompt (not the task slot) so the
    # model reads it as context about the red-box overlay without corrupting the
    # target description that follows "Please complete the following task".
    if guidance_hint:
        sys_content.append({"type": "text", "text": guidance_hint.strip()})
    user_content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _img2b64(image)}},
        {"type": "text", "text": (
            f"Please complete the following task via mouse click or wait: "
            f"{instruction}. "
            + (
                "Use wait only when the target is absent from the screenshot."
                if allow_wait
                else "Respond with a tool call containing the exact pixel coordinates."
            )
        )},
    ]
    return [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": user_content},
    ]

def _trim_to_json(s: str) -> str:
    last = s.rfind("}")
    return s[:last+1] if last != -1 else s


def _guard_aspect(img: Image.Image, max_ratio: int = 180) -> Image.Image:
    """Pad the shorter side so the aspect ratio stays < max_ratio.

    Qwen2-VL's smart_resize raises when the absolute aspect ratio is >= 200
    (e.g. a thin region crop or a degenerate 1xN window). Padding with black on
    the shorter side keeps existing content anchored at the top-left, so
    predicted coordinates for real content remain valid while avoiding a crash.
    """
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    long_side, short_side = max(w, h), min(w, h)
    if long_side / short_side <= max_ratio:
        return img
    needed_short = (long_side + max_ratio - 1) // max_ratio
    if w >= h:
        new_w, new_h = w, max(short_side, needed_short)
    else:
        new_w, new_h = max(short_side, needed_short), h
    padded = Image.new("RGB", (new_w, new_h), (0, 0, 0))
    padded.paste(img, (0, 0))
    return padded

# ============== Qwen3-VL (cookbook 风格) ==============
class Qwen3VLModel:
    CHAT_MIN_PIXELS = QWEN_MIN_PIXELS
    CHAT_MAX_PIXELS = QWEN_MAX_PIXELS
    CHAT_MAX_NEW_TOKENS = QWEN_MAX_NEW_TOKENS

    def __init__(self):
        self.model = None
        self.processor = None
        # Coordinate convention of the grounding output:
        #   abs_coords=True  -> Qwen2.5-VL resized-image pixel coordinates.
        #   abs_coords=False -> Qwen2-VL / Qwen3-VL relative [0,1000] grid.
        self.abs_coords = True
        self.generation_config = {
            "max_new_tokens": 256,
            "do_sample": False,
            "temperature": 0.0,
        }

    def load_model(self, model_path: str = "Qwen/Qwen3-VL-4B-Instruct"):
        self.processor = AutoProcessor.from_pretrained(model_path)
        if getattr(self.processor.tokenizer, "pad_token_id", None) is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        self.model, _ = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            output_loading_info=True
        )
        self.model.eval()

    def set_generation_config(self, **kwargs):
        self.generation_config.update(**kwargs)

    @torch.inference_mode()
    def ground_only_positive(self, instruction: str, image) -> dict:
        """
        返回:
        {
          "result": "positive",
          "point": [x_px, y_px] | None,
          "raw_response": "<tool_call>...json...</tool_call>",
          "format": "x1y1x2y2"
        }
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        assert isinstance(image, Image.Image)
        image = _guard_aspect(image)

        # 使用官方的 smart_resize 函数
        patch_size = self.processor.image_processor.patch_size
        merge_size = self.processor.image_processor.merge_size
        is_ui_vision_official = (
            getattr(self, "grounding_protocol", None) == "ui_vision_official"
            and self.abs_coords
        )
        image_processor = self.processor.image_processor
        min_pixels = (
            getattr(image_processor, "min_pixels", QWEN_MIN_PIXELS)
            if is_ui_vision_official else QWEN_MIN_PIXELS
        )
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
        
        resized = image.resize((resized_width, resized_height))

        if is_ui_vision_official:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {
                        "url": "data:image/png;base64," + _img2b64(resized)
                    }},
                    {"type": "text", "text": UI_VISION_QWEN25_PROMPT.format(
                        instruction=instruction
                    )},
                ],
            }]
            guide_prefix = ""
        else:
            coordinate_width, coordinate_height = coordinate_canvas(
                self.abs_coords, resized_width, resized_height
            )
            messages = _build_messages(
                resized, instruction, coordinate_width, coordinate_height
            )
            guide_prefix = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": ['

        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ) + guide_prefix
        
        inputs = self.processor(
            text=[prompt],
            images=[resized],
            padding=True,
            return_tensors="pt"
        ).to(self.model.device)

        gen_ids = self.model.generate(**inputs, **self.generation_config)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
        resp = self.processor.batch_decode(
            trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )[0]

        if is_ui_vision_official:
            parsed = parse_ui_vision_qwen25(resp)
            normalized_point = parsed["point"]
            return {
                "result": "positive" if normalized_point is not None else "negative",
                "format": "relative_bbox_1000",
                "raw_response": resp,
                "point": (
                    [
                        normalized_point[0] * resized_width,
                        normalized_point[1] * resized_height,
                    ]
                    if normalized_point is not None else None
                ),
                "bbox": parsed["bbox"],
            }

        resp = _trim_to_json(guide_prefix + resp)
        if not resp.endswith("</tool_call>"):
            resp += "\n</tool_call>"

        result = {
            "result": "positive",
            "format": "x1y1x2y2",
            "raw_response": resp,
            "point": None,
            "bbox": None,
        }

        try:
            inner = resp.split("<tool_call>")[1].split("</tool_call>")[0]
            obj = json.loads(_trim_to_json(inner))
            coords = obj["arguments"]["coordinate"]
            if len(coords) == 2:
                x, y = coords
            elif len(coords) == 4:
                x1, y1, x2, y2 = coords
                x, y = (x1 + x2) / 2, (y1 + y2) / 2
            else:
                raise ValueError("coordinate must be [x,y] or [x1,y1,x2,y2]")
            
            # Interpret coordinates according to the model's convention.
            # Qwen2.5-VL emits resized-image pixels; Qwen2-VL and Qwen3-VL
            # emit coordinates on a relative [0, 1000] grid.
            actual_x, actual_y = output_to_resized_pixels(
                x,
                y,
                self.abs_coords,
                resized_width,
                resized_height,
            )
            result["point"] = [actual_x, actual_y]
        except Exception:
            pass

        return result

    def ground_allow_negative(self, instruction: str, image):
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        assert isinstance(image, Image.Image)
        image = _guard_aspect(image)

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
        coordinate_width, coordinate_height = coordinate_canvas(
            self.abs_coords, resized_width, resized_height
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
        inputs = self.processor(
            text=[prompt], images=[resized], padding=True, return_tensors="pt"
        ).to(self.model.device)
        generated = self.model.generate(**inputs, **self.generation_config)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        suffix = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )[0]
        response = _trim_to_json(guide_prefix + suffix) + "\n</tool_call>"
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
                x, y, self.abs_coords, resized_width, resized_height
            ))
            result["result"] = "positive"
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
        return result
    
    def simple_text_response(self, instruction: str, image) -> dict:
        """
        用于候选点选择，返回简单的文本响应而不是tool_call格式
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        assert isinstance(image, Image.Image)

        # 使用官方的 smart_resize 函数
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

        # 构建简单的消息，不使用tool_call格式
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are a helpful assistant that can analyze images and respond with simple text."}
                ]
            },
            {
                "role": "user", 
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _img2b64(resized)}},
                    {"type": "text", "text": instruction}
                ]
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[prompt],
            images=[resized],
            padding=True,
            return_tensors="pt"
        ).to(self.model.device)

        gen_ids = self.model.generate(**inputs, **self.generation_config)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
        resp = self.processor.batch_decode(
            trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )[0]
        
        return {
            "raw_response": resp,
            "point": None  # 这个方法不返回坐标点
        }

    @torch.inference_mode()
    def chat_text(self, prompt: str, image_paths=None) -> str:
        """通用图文问答：给定 prompt 和若干图片路径，返回模型的原始文本输出。

        用于把本模型复用为 region scorer / verifier 的通用 VLM，接口契约为
        vlm_call(prompt: str, image_paths: list[str]) -> str。图片按传入顺序
        依次作为多图输入（image_paths[0] 对应 prompt 里描述的第 1 张图，以此类推）。
        """
        image_paths = image_paths or []
        patch_size = self.processor.image_processor.patch_size
        merge_size = self.processor.image_processor.merge_size
        default_min_pixels = QWEN_MIN_PIXELS
        default_max_pixels = QWEN_MAX_PIXELS
        min_pixels = getattr(self, "CHAT_MIN_PIXELS", default_min_pixels)
        max_pixels = getattr(self, "CHAT_MAX_PIXELS", default_max_pixels)

        resized_images = []
        for p in image_paths:
            img = Image.open(p).convert("RGB") if isinstance(p, str) else p.convert("RGB")
            img = _guard_aspect(img)
            rh, rw = smart_resize(
                img.height,
                img.width,
                factor=patch_size * merge_size,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            resized_images.append(img.resize((rw, rh)))

        user_content = []
        for im in resized_images:
            user_content.append({
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + _img2b64(im)},
            })
        user_content.append({"type": "text", "text": prompt})

        messages = [
            {"role": "system", "content": [
                {"type": "text", "text":
                    "You are a helpful multimodal assistant. Follow the user's "
                    "instruction and respond exactly in the requested format."}
            ]},
            {"role": "user", "content": user_content},
        ]

        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        proc_kwargs = {"text": [text_prompt], "padding": True, "return_tensors": "pt"}
        if resized_images:
            proc_kwargs["images"] = resized_images
        inputs = self.processor(**proc_kwargs).to(self.model.device)

        generation_config = dict(self.generation_config)
        chat_max_new_tokens = getattr(self, "CHAT_MAX_NEW_TOKENS", None)
        if chat_max_new_tokens is not None:
            generation_config["max_new_tokens"] = chat_max_new_tokens
        gen_ids = self.model.generate(**inputs, **generation_config)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
        resp = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return resp
