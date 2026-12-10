import os
import tempfile
import torch

from transformers.generation import GenerationConfig
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor,AutoTokenizer
from qwen_vl_utils import process_vision_info
from .qwen_inference_budget import (
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PIXELS,
    QWEN_MIN_PIXELS,
)


class  UI_Venus_Ground_72B():
    def load_model(self, model_name_or_path="/root/ckpt/huggingface/"):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name_or_path, 
            device_map="auto", 
            trust_remote_code=True, 
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="flash_attention_2",
        ).eval()
        print(
            "[ui_venus_72b] attention implementation:",
            getattr(self.model.config, "_attn_implementation", "unknown"),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(model_name_or_path, local_files_only=True)
        # Setting default generation config
        self.generation_config = GenerationConfig.from_pretrained(model_name_or_path, trust_remote_code=True, local_files_only=True).to_dict()
        self.set_generation_config(
            max_length=2048,
            do_sample=False,
            temperature=0.0
        )

    def set_generation_config(self, **kwargs):
        self.generation_config.update(**kwargs)
        self.model.generation_config = GenerationConfig(**self.generation_config)

    @torch.inference_mode()
    def chat_text(self, prompt: str, image_paths=None) -> str:
        """Low-token multi-image chat for region selection and EMZ comparison."""
        image_paths = image_paths or []
        temporary_paths = []
        content = []
        try:
            for image in image_paths:
                if isinstance(image, str):
                    path = image
                else:
                    handle = tempfile.NamedTemporaryFile(
                        suffix=".png", delete=False
                    )
                    handle.close()
                    image.save(handle.name)
                    path = handle.name
                    temporary_paths.append(path)
                content.append({
                    "type": "image",
                    "image": path,
                    "min_pixels": QWEN_MIN_PIXELS,
                    "max_pixels": QWEN_MAX_PIXELS,
                })
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=QWEN_MAX_NEW_TOKENS, do_sample=False
            )
            trimmed = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(
                    inputs.input_ids, generated_ids
                )
            ]
            return self.processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
        finally:
            for path in temporary_paths:
                try:
                    os.remove(path)
                except OSError:
                    pass


    @torch.inference_mode()
    def inference(self, instruction, image_path): 

        assert os.path.exists(image_path) and os.path.isfile(image_path), "Invalid input image path."

        prompt_origin = 'Output the bounding box in the image corresponding to the instruction "{}" with grounding. The output should be only [x1,y1,x2,y2].'
        full_prompt = prompt_origin.format(instruction)
        
        min_pixels = QWEN_MIN_PIXELS
        max_pixels = QWEN_MAX_PIXELS
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_path,
                        "min_pixels": min_pixels,
                        "max_pixels": max_pixels,
                    },
                    {"type": "text", "text": full_prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        # Inference: Generation of the output
        generated_ids = self.model.generate(
            **inputs, max_new_tokens=QWEN_MAX_NEW_TOKENS
        )
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
                
        try:
            box = eval(output_text[0])
        except:
            box = [0,0,0,0]


        try:
            input_height = inputs['image_grid_thw'][0][1] * 14
            input_width = inputs['image_grid_thw'][0][2] * 14

            abs_y1 = float(box[1]/input_height)
            abs_x1 = float(box[0]/input_width)
            abs_y2 = float(box[3]/input_height)
            abs_x2 = float(box[2]/input_width)
            box = [abs_x1,abs_y1,abs_x2,abs_y2]
        except:
            box = [0,0,0,0]
        print()
        point = [(box[0]+box[2])/2,(box[1]+box[3])/2]
        result_dict = {
            "result": "positive",
            "format": "x1y1x2y2",
            "raw_response": output_text,
            "bbox": box,
            "point": point
        }
        
        return result_dict
