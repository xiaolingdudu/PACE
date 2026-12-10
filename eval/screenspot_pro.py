import argparse
import copy
import json
import logging
import math
import os
import sys
import tempfile

from PIL import Image

# ==================== Config & Constants ====================
logging.basicConfig(level=logging.INFO)

GT_TYPES = ["positive", "negative"]
INSTRUCTION_STYLES = ["instruction", "action", "description"]
LANGUAGES = ["en", "cn"]

# Allow invoking this evaluator by path from the repository root.
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# ==================== Geometry & Image Utilities ====================
def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))

def _norm_to_pixel_point(p, img_size):
    x, y = p
    w, h = img_size
    return (int(round(x * w)), int(round(y * h)))

def _px_box_to_norm_box(px_box, img_size):
    x1, y1, x2, y2 = px_box
    w, h = img_size
    return (x1 / w, y1 / h, x2 / w, y2 / h)

def view_point_to_real_point(view_pt, viewport):
    vx1, vy1, vx2, vy2 = viewport
    vw, vh = max(1e-8, vx2 - vx1), max(1e-8, vy2 - vy1)
    px, py = view_pt
    rx = vx1 + vw * px
    ry = vy1 + vh * py
    return (_clamp(rx), _clamp(ry))

def view_box_to_real_box(view_box, viewport):
    vx1, vy1, vx2, vy2 = viewport
    vw, vh = max(1e-8, vx2 - vx1), max(1e-8, vy2 - vy1)
    x1, y1, x2, y2 = view_box
    rx1 = vx1 + vw * x1
    ry1 = vy1 + vh * y1
    rx2 = vx1 + vw * x2
    ry2 = vy1 + vh * y2
    rx1 = _clamp(rx1); ry1 = _clamp(ry1); rx2 = _clamp(rx2); ry2 = _clamp(ry2)
    if rx2 <= rx1: rx2 = min(1.0, rx1 + 1e-6)
    if ry2 <= ry1: ry2 = min(1.0, ry1 + 1e-6)
    return (rx1, ry1, rx2, ry2)

def crop_center_px(image, center_px, target_w_px, target_h_px, center_mode="shift"):
    W, H = image.size
    cx, cy = center_px
    tw = min(max(1, int(round(target_w_px))), W)
    th = min(max(1, int(round(target_h_px))), H)

    x1 = int(round(cx - tw / 2)); y1 = int(round(cy - th / 2))
    x2 = x1 + tw; y2 = y1 + th

    if center_mode == "clip":
        ix1 = max(0, x1); iy1 = max(0, y1)
        ix2 = min(W, x2); iy2 = min(H, y2)
        if ix2 <= ix1:
            ix1 = max(0, min(W - 1, int(round(cx))))
            ix2 = min(W, ix1 + 1)
        if iy2 <= iy1:
            iy1 = max(0, min(H - 1, int(round(cy))))
            iy2 = min(H, iy1 + 1)
        cropped = image.crop((ix1, iy1, ix2, iy2))
        return cropped, (ix1, iy1, ix2, iy2)

    if center_mode == "shrink":
        max_w = int(2 * min(cx, W - cx))
        max_h = int(2 * min(cy, H - cy))
        tw = max(1, min(tw, max_w))
        th = max(1, min(th, max_h))
        x1 = int(round(cx - tw / 2)); y1 = int(round(cy - th / 2))
        x2 = x1 + tw; y2 = y1 + th
        cropped = image.crop((x1, y1, x2, y2))
        return cropped, (x1, y1, x2, y2)

    # Default: shift behavior (keep window size, shift to stay inside bounds)
    if x1 < 0:
        x2 -= x1; x1 = 0
    if y1 < 0:
        y2 -= y1; y1 = 0
    if x2 > W:
        shift = x2 - W
        x1 -= shift; x2 = W
        if x1 < 0: x1 = 0
    if y2 > H:
        shift = y2 - H
        y1 -= shift; y2 = H
        if y1 < 0: y1 = 0
    if x2 <= x1: x2 = min(W, x1 + 1)
    if y2 <= y1: y2 = min(H, y1 + 1)
    cropped = image.crop((x1, y1, x2, y2))
    return cropped, (x1, y1, x2, y2)

def generate_patches(patch_size):
    if patch_size == 2:
        patches = [
            (0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5),
            (0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0),
        ]
    elif patch_size == 3:
        patches = [
            (0.0, 0.0, 1/3, 1/3), (1/3, 0.0, 2/3, 1/3), (2/3, 0.0, 1.0, 1/3),
            (0.0, 1/3, 1/3, 2/3), (1/3, 1/3, 2/3, 2/3), (2/3, 1/3, 1.0, 2/3),
            (0.0, 2/3, 1/3, 1.0), (1/3, 2/3, 2/3, 1.0), (2/3, 2/3, 1.0, 1.0),
        ]
    elif patch_size == 4:
        # Generate a 4x4 grid
        patches = []
        for r in range(4):
            for c in range(4):
                patches.append((c/4, r/4, (c+1)/4, (r+1)/4))
    else:
        raise ValueError(f"Unsupported patch_size: {patch_size}")
    return patches

def compute_pixel_distance(p1, p2, img_size):
    x1, y1 = p1
    x2, y2 = p2
    w, h = img_size
    px1 = x1 * w; py1 = y1 * h
    px2 = x2 * w; py2 = y2 * h
    return math.sqrt((px2 - px1) ** 2 + (py2 - py1) ** 2)

# ==================== Backend Adapter ====================

class BaseBackend:
    """Unified backend interface: given instruction and PIL Image, return (x_norm, y_norm) or None."""
    def infer_norm_point(self, instruction, pil_img):
        raise NotImplementedError

class Qwen3Backend(BaseBackend):
    def __init__(self, model):
        self.model = model

    @property
    def supports_guidance_hint(self):
        # Surface the model capability so DirectGroundingRunner (and the
        # ablation runtime above it) can route the red-box hint natively.
        return bool(getattr(self.model, "supports_guidance_hint", False))
    
    def _normalize_result(self, res, pil_img):
        from pace.backends.qwen_inference_budget import (
            QWEN_MAX_PIXELS,
            QWEN_MIN_PIXELS,
        )
        pt = res.get("point") if isinstance(res, dict) else None
        if not pt or len(pt) != 2:
            return None, res

        img_w, img_h = pil_img.size
        iproc = getattr(self.model, "processor", None)
        try:
            patch_size = iproc.image_processor.patch_size
            merge_size = iproc.image_processor.merge_size
            is_ui_vision_official = (
                getattr(self.model, "grounding_protocol", None)
                == "ui_vision_official"
                and getattr(self.model, "abs_coords", False)
            )
            min_pixels = (
                getattr(iproc.image_processor, "min_pixels", QWEN_MIN_PIXELS)
                if is_ui_vision_official else QWEN_MIN_PIXELS
            )
            max_pixels = (
                getattr(iproc.image_processor, "max_pixels", QWEN_MAX_PIXELS)
                if is_ui_vision_official else QWEN_MAX_PIXELS
            )
            from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize

            resized_h, resized_w = smart_resize(
                img_h,
                img_w,
                factor=patch_size * merge_size,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
        except Exception:
            resized_w, resized_h = max(1, img_w), max(1, img_h)

        norm_x = float(pt[0]) / float(resized_w)
        norm_y = float(pt[1]) / float(resized_h)
        return (norm_x, norm_y), res

    def infer_norm_point(self, instruction, pil_img, guidance_hint=None):
        kwargs = {}
        if guidance_hint and self.supports_guidance_hint:
            kwargs["guidance_hint"] = guidance_hint
        res = self.model.ground_only_positive(
            instruction=instruction, image=pil_img, **kwargs
        )
        return self._normalize_result(res, pil_img)

    def infer_norm_action(self, instruction, pil_img):
        res = self.model.ground_allow_negative(
            instruction=instruction, image=pil_img
        )
        return self._normalize_result(res, pil_img)

class UIVenusBackend(BaseBackend):
    def __init__(self, model):
        self.model = model
    
    def infer_norm_point(self, instruction, pil_img):
        # UI-Venus: inference expects an image path and returns normalized coordinates (x_norm, y_norm)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            pil_img.save(tmp.name)
            tmp_path = tmp.name
        
        try:
            res = self.model.inference(instruction=instruction, image_path=tmp_path)
        except Exception as e:
            error = {"error": f"{type(e).__name__}: {e}"}
            print(f"[UIVenusBackend] inference failed: {error['error']}")
            return None, error
        finally:
            try:
                os.remove(tmp_path)
            except:
                pass
        
        if res is None:
            return None, "Model returned None"
        
        pt = res.get("point") if isinstance(res, dict) else None
        if not pt or len(pt) != 2:
            return None, res
        
        # UI-Venus already returns normalized coordinates
        return (float(pt[0]), float(pt[1])), res

    def infer_norm_points(self, instruction, image, k=3):
        if isinstance(image, str):
            tmp_path = image
            owns_path = False
        else:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                image.save(tmp.name)
                tmp_path = tmp.name
            owns_path = True
        try:
            result = self.model.inference(
                instruction=instruction, image_path=tmp_path, use_top_k=False
            )
        except Exception as exc:
            print(f"[UIVenusBackend] top-k inference failed: {type(exc).__name__}: {exc}")
            return []
        finally:
            if owns_path:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        point = (result or {}).get("point")
        bbox = (result or {}).get("bbox")
        valid_bbox = (
            bbox is not None and len(bbox) == 4 and
            float(bbox[2]) > float(bbox[0]) and
            float(bbox[3]) > float(bbox[1])
        )
        if not valid_bbox or point is None or len(point) != 2:
            return []
        # A single native grounding proposal avoids the large KV cache of
        # num_beams=top_k. GroundingRegionScorer accepts fewer than top_k ids.
        return [(float(point[0]), float(point[1]))]

def build_backend(
    backend_type,
    model_type,
    model_name_or_path=None,
    *,
    grounding_protocol=None,
):
    """Load the model adapter for the selected backend."""
    print(f"Building backend: {backend_type}, model_type: {model_type}, path: {model_name_or_path}")
    
    def attach_protocol(model):
        if grounding_protocol:
            model.grounding_protocol = grounding_protocol
        return model

    if backend_type in {'qwen3', 'qwen_vllm'}:
        from pace.backends.qwen_coordinates import uses_absolute_coordinates
        if backend_type == 'qwen_vllm':
            from pace.backends.qwen_vllm import QwenVLLMModel
            model = attach_protocol(QwenVLLMModel())
        else:
            from pace.backends.qwen3vl import Qwen3VLModel
            model = attach_protocol(Qwen3VLModel())
        # Qwen2.5-VL emits resized-image pixels. Qwen2-VL and Qwen3-VL
        # use a relative [0, 1000] coordinate grid.
        model.abs_coords = uses_absolute_coordinates(model_type)
        if model_name_or_path:
            model.load_model(model_path=model_name_or_path)
        else:
            model.load_model()
        print(
            f"[{backend_type}] abs_coords={model.abs_coords} "
            f"(model_type={model_type})"
        )
        return Qwen3Backend(model)

    elif backend_type in {'uivenus', 'uivenus_vllm'}:
        if model_type not in {"ui_venus_ground_7b", "ui_venus_ground_72b"}:
            raise ValueError(f"Unsupported UI-Venus model type: {model_type}")
        if backend_type == 'uivenus_vllm':
            from pace.backends.specialized_qwen_vllm import UIVenusVLLMModel
            variant = "72b" if model_type.endswith("72b") else "7b"
            model = attach_protocol(UIVenusVLLMModel(variant=variant))
        elif model_type == "ui_venus_ground_7b":
            from pace.backends.ui_venus_ground_7b import UI_Venus_Ground_7B
            model = attach_protocol(UI_Venus_Ground_7B())
        else:
            from pace.backends.ui_venus_ground_72b import UI_Venus_Ground_72B
            model = attach_protocol(UI_Venus_Ground_72B())
        
        if model_name_or_path:
            if backend_type == 'uivenus_vllm':
                model.load_model(model_path=model_name_or_path)
            else:
                model.load_model(model_name_or_path=model_name_or_path)
        else:
            model.load_model()
        
        if hasattr(model, "set_generation_config"):
            model.set_generation_config(temperature=0, max_new_tokens=256)
        
        return UIVenusBackend(model)

    elif backend_type in {'gui_g2', 'gui_g2_vllm'}:
        from pace.backends.gui_g2_backend import GuiG2Backend

        if backend_type == 'gui_g2_vllm':
            from pace.backends.specialized_qwen_vllm import GuiG2VLLMModel
            model = attach_protocol(GuiG2VLLMModel())
        else:
            from pace.backends.gui_g2 import GuiG2Model
            model = attach_protocol(GuiG2Model())
        model.load_model(model_path=model_name_or_path or "inclusionAI/GUI-G2-7B")
        print(f"[{backend_type}] official bbox prompt; normalized bbox-center output")
        return GuiG2Backend(model)

    elif backend_type in {'uitars', 'uitars_vllm'}:
        if model_type != "ui_tars_1_5_7b":
            raise ValueError(f"Unsupported UI-TARS model type: {model_type}")
        from pace.backends.ui_tars_backend import UITarsBackend

        if backend_type == 'uitars_vllm':
            from pace.backends.specialized_qwen_vllm import UITarsVLLMModel
            model = attach_protocol(UITarsVLLMModel())
        else:
            from pace.backends.ui_tars_1_5_7b import UITars15Model
            model = attach_protocol(UITars15Model())
        model.load_model(
            model_path=model_name_or_path or "ByteDance-Seed/UI-TARS-1.5-7B"
        )
        print(
            "[ui_tars] official grounding action prompt; "
            "resized absolute coordinates"
        )
        return UITarsBackend(model)

    elif backend_type in {'uground', 'uground_vllm'}:
        defaults = {
            "uground_v1_2b": "osunlp/UGround-V1-2B",
            "uground_v1_7b": "osunlp/UGround-V1-7B",
        }
        if model_type not in defaults:
            raise ValueError(f"Unsupported UGround model type: {model_type}")
        from pace.backends.uground_backend import UGroundBackend

        if backend_type == 'uground_vllm':
            from pace.backends.specialized_qwen_vllm import UGroundVLLMModel
            model = attach_protocol(UGroundVLLMModel())
        else:
            from pace.backends.uground_v1 import UGroundV1Model
            model = attach_protocol(UGroundV1Model())
        model.load_model(model_path=model_name_or_path or defaults[model_type])
        print(
            "[uground] official point prompt; relative [0,1000) coordinates"
        )
        return UGroundBackend(model)

    elif backend_type in {'gta1', 'gta1_vllm'}:
        defaults = {
            "gta1_7b": "Salesforce/GTA1-7B",
            "gta1_32b": "Salesforce/GTA1-32B",
        }
        if model_type not in defaults:
            raise ValueError(f"Unsupported GTA1 model type: {model_type}")
        from pace.backends.gta1_backend import GTA1Backend

        if backend_type == 'gta1_vllm':
            from pace.backends.specialized_qwen_vllm import GTA1VLLMModel
            model = attach_protocol(GTA1VLLMModel())
        else:
            from pace.backends.gta1 import GTA1Model
            model = attach_protocol(GTA1Model())
        model.load_model(model_path=model_name_or_path or defaults[model_type])
        print(
            "[gta1] official pyautogui prompt; resized absolute coordinates"
        )
        return GTA1Backend(model)

    elif backend_type in {'internvl35', 'internvl35_vllm'}:
        defaults = {
            "internvl3_5_8b": "OpenGVLab/InternVL3_5-8B",
            "internvl3_5_14b": "OpenGVLab/InternVL3_5-14B",
            "internvl3_5_38b": "OpenGVLab/InternVL3_5-38B",
        }
        if model_type not in defaults:
            raise ValueError(f"Unsupported InternVL3.5 model type: {model_type}")

        from pace.backends.internvl35_backend import InternVL35Backend

        if backend_type == 'internvl35_vllm':
            from pace.backends.internvl35_vllm import InternVL35VLLMModel
            model = attach_protocol(InternVL35VLLMModel())
        else:
            from pace.backends.internvl35 import InternVL35Model
            model = attach_protocol(InternVL35Model())

        model.load_model(model_path=model_name_or_path or defaults[model_type])
        if hasattr(model, "set_generation_config"):
            model.set_generation_config(temperature=0, max_new_tokens=256)
        print(
            f"[{backend_type}] official InternVL custom-format bbox prompt; "
            "relative [0,1000] coordinates"
        )
        return InternVL35Backend(model)
    
    else:
        raise ValueError(f"Unknown backend type: {backend_type}")

# ==================== PACE / IN Logic ====================

def prezoom_first_iteration_distance(backend: BaseBackend,
                                     instruction,
                                     image: Image.Image,
                                     patch_size=2,
                                     prezoom_px_thresh=50.0):
    """
    Unified pre-zoom logic:
    1) run backend on full image to get a direct normalized point
    2) generate patches and run backend per patch (map back to original normalized coords)
    3) compute distances and choose patch vs direct using a pixel-distance threshold
    """
    original_size = image.size
    patches = generate_patches(patch_size)

    candidates = []
    point_direct_norm = None

    # 1) Full-image direct
    pt, _ = backend.infer_norm_point(instruction, image)
    if pt is not None:
        point_direct_norm = pt
        candidates.append([pt[0], pt[1], pt[0], pt[1]])
        print(f"[DEBUG] Direct point (norm): {point_direct_norm}")
    else:
        candidates.append([0.0, 0.0, 0.0, 0.0])
        print("[DEBUG] Direct point prediction failed")

    # 2) Patch points
    patch_points_norm = []
    for idx, (x1, y1, x2, y2) in enumerate(patches):
        patch_img = image.crop((
            int(x1 * original_size[0]),
            int(y1 * original_size[1]),
            int(x2 * original_size[0]),
            int(y2 * original_size[1])
        ))
        
        pt, _ = backend.infer_norm_point(instruction, patch_img)
        
        if pt is not None:
            # Patch-level normalized coords -> map back to original normalized coords
            px, py = pt
            orig_x_norm = x1 + px * (x2 - x1)
            orig_y_norm = y1 + py * (y2 - y1)
            patch_points_norm.append((orig_x_norm, orig_y_norm))
            candidates.append([orig_x_norm, orig_y_norm, orig_x_norm, orig_y_norm])
            print(f"[DEBUG] Patch {idx+1} point (norm in full image): ({orig_x_norm:.4f}, {orig_y_norm:.4f})")
        else:
            # Fallback: patch center
            center_x_norm = (x1 + x2) / 2
            center_y_norm = (y1 + y2) / 2
            patch_points_norm.append((center_x_norm, center_y_norm))
            candidates.append([center_x_norm, center_y_norm, center_x_norm, center_y_norm])
            print(f"[DEBUG] Patch {idx+1} prediction failed, use patch center: ({center_x_norm:.4f}, {center_y_norm:.4f})")

    # 3) Distance & Threshold Decision
    selected_candidate = None
    final_point = None
    point_type = None
    min_distance = None
    use_prezoom = True

    if point_direct_norm is not None and patch_points_norm:
        dists = []
        for i, pp in enumerate(patch_points_norm):
            d = compute_pixel_distance(point_direct_norm, pp, original_size)
            dists.append((d, i))
            print(f"[DEBUG] Distance from direct to patch {i+1}: {d:.1f}px")
        dists.sort(key=lambda x: x[0])
        min_distance, best_idx = dists[0]

        if min_distance < prezoom_px_thresh:
            selected_candidate = best_idx + 1
            final_point = patch_points_norm[best_idx]
            point_type = f"patch_{best_idx+1}"
            use_prezoom = True
            print(f"[DEBUG] Use prezoom: min_dist={min_distance:.1f}px < {prezoom_px_thresh}")
        else:
            selected_candidate = 0
            final_point = point_direct_norm
            point_type = "direct"
            use_prezoom = False
            print(f"[DEBUG] Drop prezoom: all dists >= {prezoom_px_thresh}px, use direct.")
    else:
        if point_direct_norm is not None:
            selected_candidate = 0
            final_point = point_direct_norm
            point_type = "direct"
            use_prezoom = False
            print("[DEBUG] Only direct point available, no patch points. Use direct (no prezoom).")
        elif patch_points_norm:
            selected_candidate = 1
            final_point = patch_points_norm[0]
            point_type = "patch_1"
            use_prezoom = True
            print("[DEBUG] No direct point, use first patch point as fallback (prezoom).")
        else:
            selected_candidate = 0
            final_point = (0.5, 0.5)
            point_type = "fallback_center"
            use_prezoom = False
            print("[DEBUG] No valid points at all, fallback to image center (no prezoom).")

    num_candidates = len(candidates)
    num_model_calls = 1 + len(patches)

    print(f"[DEBUG] prezoom_first_iteration_distance: num_candidates={num_candidates}, num_model_calls={num_model_calls}")
    if min_distance is not None:
        print(f"[DEBUG] Selected candidate={selected_candidate} ({point_type}), "
              f"point={final_point}, min_dist={min_distance:.1f}px, use_prezoom={use_prezoom}")
    else:
        print(f"[DEBUG] Selected candidate={selected_candidate} ({point_type}), "
              f"point={final_point}, use_prezoom={use_prezoom}")

    return {
        "point": final_point,
        "selected_candidate": selected_candidate,
        "point_type": point_type,
        "candidates": candidates,
        "num_candidates": num_candidates,
        "min_distance": min_distance,
        "use_prezoom": use_prezoom,
        "num_model_calls": num_model_calls
    }


class PrezoomIterativeNarrowingRunner:
    def __init__(self, backend: BaseBackend,
                 max_search_depth=3,
                 shrink_ratio=0.5,
                 min_crop_size=768,
                 debug=True,
                 patch_size=2,
                 center_mode='shift',
                 prezoom_px_thresh=50.0):
        self.backend = backend
        self.max_search_depth = max_search_depth
        self.shrink_ratio = shrink_ratio
        self.min_crop_size = min_crop_size
        self.debug = debug
        self.patch_size = patch_size
        self.center_mode = center_mode
        self.prezoom_px_thresh = float(prezoom_px_thresh)
        self.logs = []

    def _log(self, s):
        self.logs.append(s)
        if self.debug:
            print(s)

    def ground_only_positive(self, instruction: str, image):
        self.logs.clear()
        self.trace_steps = []
        if isinstance(image, str):
            assert os.path.exists(image) and os.path.isfile(image)
            image = Image.open(image).convert('RGB')
        assert isinstance(image, Image.Image)

        orig_W, orig_H = image.size
        viewport = (0.0, 0.0, 1.0, 1.0)
        curr_img = image
        last_pt_real = None

        for it in range(self.max_search_depth):
            self._log(f"[PIN] Iter {it+1}/{self.max_search_depth} viewport={viewport}, curr_size={curr_img.size}")

            if it == 0:
                self._log("[PIN] First iteration: prezoom")
                prezoom_result = prezoom_first_iteration_distance(
                    self.backend,
                    instruction,
                    curr_img,
                    patch_size=self.patch_size,
                    prezoom_px_thresh=self.prezoom_px_thresh,
                )
                
                # Check point
                if prezoom_result and prezoom_result.get("point") is not None:
                    pt_view = prezoom_result["point"]
                    self._log(
                        f"[PIN] Prezoom choice: {prezoom_result['point_type']}, "
                        f"use_prezoom={prezoom_result['use_prezoom']}, "
                        f"min_dist={prezoom_result.get('min_distance')}, "
                        f"num_candidates={prezoom_result.get('num_candidates')}, "
                        f"num_model_calls={prezoom_result.get('num_model_calls')}"
                    )
                else:
                    self._log("[PIN] Prezoom failed, fallback to direct.")
                    pt_view, _ = self.backend.infer_norm_point(instruction, curr_img)
                    if pt_view is None:
                        self._log("[PIN] Direct inference failed.")
                        break
            else:
                self._log(f"[PIN] Iteration {it+1}: direct inference")
                pt_view, _ = self.backend.infer_norm_point(instruction, curr_img)
                if pt_view is None:
                    self._log("[PIN] model returned None (no click).")
                    break

            # Map view point -> real point (normalized)
            # Clamp the predicted point into [0,1] first: models can emit
            # out-of-bounds coords (e.g. x=1.308), which under center_mode="clip"
            # collapse the next crop to a 1px sliver and crash smart_resize.
            pt_view = (_clamp(pt_view[0]), _clamp(pt_view[1]))
            pt_real = view_point_to_real_point(pt_view, viewport)
            last_pt_real = pt_real
            self._log(f"[PIN] pt_view={pt_view} -> pt_real={pt_real}")

            # Structured per-depth trace: the crop the model saw (view_box) and
            # its prediction, both in FULL-image pixels. Deterministic, so the
            # exact crop can be reconstructed offline from the source image.
            self.trace_steps.append({
                "depth": it + 1,
                "view_box_px": [int(round(viewport[0] * orig_W)),
                                int(round(viewport[1] * orig_H)),
                                int(round(viewport[2] * orig_W)),
                                int(round(viewport[3] * orig_H))],
                "point_px": list(_norm_to_pixel_point(pt_real, (orig_W, orig_H))),
            })

            if it == self.max_search_depth - 1:
                self._log("[PIN] reached max depth, stop.")
                break

            # Crop for next iteration
            curr_W, curr_H = curr_img.size
            target_w = max(int(round(curr_W * self.shrink_ratio)), self.min_crop_size)
            target_h = max(int(round(curr_H * self.shrink_ratio)), self.min_crop_size)
            target_w = min(target_w, curr_W)
            target_h = min(target_h, curr_H)
            
            if target_w == curr_W and target_h == curr_H:
                self._log("[PIN] window cannot shrink further; stop early.")
                break

            center_px = _norm_to_pixel_point(pt_view, (curr_W, curr_H))
            
            curr_img, crop_px = crop_center_px(curr_img, center_px, target_w, target_h, center_mode=self.center_mode)
            norm_box = _px_box_to_norm_box(crop_px, (curr_W, curr_H))
            viewport = view_box_to_real_box(norm_box, viewport)
            
            self._log(f"[PIN] next_viewport={viewport}, next_size={curr_img.size}")

            # Guard against degenerate crops (e.g. a 1px-wide sliver): a too-thin
            # or too-small window has no usable content and would crash the image
            # processor. Stop early and keep the best point so far.
            cw, ch = curr_img.size
            if min(cw, ch) < 4 or (max(cw, ch) / max(1, min(cw, ch))) > 180:
                self._log(f"[PIN] degenerate crop size={curr_img.size}; stop early.")
                break

        trace = {
            "backbone": "prezoom_iterative_narrowing",
            "max_depth": self.max_search_depth,
            "shrink_ratio": self.shrink_ratio,
            "steps": self.trace_steps,
        }
        if last_pt_real is None:
            return {"result": "negative", "point": None,
                    "raw_response": "\n".join(self.logs), "trace": trace}

        click_px = _norm_to_pixel_point(last_pt_real, (orig_W, orig_H))
        trace["final_point_px"] = [click_px[0], click_px[1]]
        return {"result": "positive", "point": [click_px[0], click_px[1]],
                "raw_response": "\n".join(self.logs), "trace": trace}

# ==================== Metrics & Evaluation ====================

def collect_results_to_eval(results, platform=None, group=None, application=None, language=None, gt_type=None, instruction_style=None, ui_type=None):
    filtered_results = []
    for sample in results:
        if (platform is None or sample.get("platform") == platform) and \
           (group is None or sample.get("group") == group) and \
           (application is None or sample.get("application") == application) and \
           (language is None or sample.get("language") == language) and \
           (gt_type is None or sample.get("gt_type") == gt_type) and \
           (instruction_style is None or sample.get("instruction_style") == instruction_style) and \
           (ui_type is None or sample.get("ui_type") == ui_type):
            filtered_results.append(sample)
    return filtered_results

def make_combinations(results, platform=False, group=None, application=False, language=False, gt_type=False, instruction_style=False, ui_type=False):
    import itertools
    unique_values = {"platform": set(), "group": set(), "application": set(), "language": set(), "gt_type": set(), "instruction_style": set(), "ui_type": set()}
    for sample in results:
        if platform: unique_values["platform"].add(sample.get("platform"))
        if group: unique_values["group"].add(sample.get("group"))
        if application: unique_values["application"].add(sample.get("application"))
        if language: unique_values["language"].add(sample.get("language"))
        if gt_type: unique_values["gt_type"].add(sample.get("gt_type"))
        if instruction_style: unique_values["instruction_style"].add(sample.get("instruction_style"))
        if ui_type: unique_values["ui_type"].add(sample.get("ui_type"))
    filtered_values = {k: list(v) for k, v in unique_values.items() if v}
    if not filtered_values: return []
    attribute_combinations = list(itertools.product(*filtered_values.values()))
    return [dict(zip(filtered_values.keys(), combo)) for combo in attribute_combinations]

def calc_metric_for_result_list(results):
    num_total = len(results)
    correct_num = sum(1 for r in results if r["correctness"] == "correct")
    wrong_format_num = sum(1 for r in results if r["correctness"] == "wrong_format")
    text_results = collect_results_to_eval(results, ui_type="text")
    icon_results = collect_results_to_eval(results, ui_type="icon")
    text_correct = sum(1 for r in text_results if r["correctness"] == "correct")
    text_total = len(text_results)
    icon_correct = sum(1 for r in icon_results if r["correctness"] == "correct")
    icon_total = len(icon_results)
    return {
        "num_correct_action": correct_num,
        "num_total": num_total,
        "wrong_format_num": wrong_format_num,
        "action_acc": correct_num / num_total if num_total > 0 else 0,
        "text_acc": text_correct / text_total if text_total > 0 else 0,
        "icon_acc": icon_correct / icon_total if icon_total > 0 else 0
    }

def eval_sample_positive_gt(sample, response):
    bbox = sample["bbox"]
    pt = response["point"]
    if pt is None: return "wrong_format"
    x, y = pt
    if bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]:
        print(f"[Correct] {pt} in {bbox}")
        return "correct"
    print(f"[Wrong] {pt} not in {bbox}")
    return "wrong"

def eval_sample_negative_gt(sample, response):
    if response["result"] == "negative": return "correct"
    elif response["result"] == "positive": return "wrong"
    else: return "wrong_format"

def evaluate_fine_grained(results):
    evaluation_result = {}
    for combo in make_combinations(results, platform=True, application=True, instruction_style=True, gt_type=True):
        filtered = collect_results_to_eval(results, platform=combo.get("platform"), application=combo.get("application"),
                                           instruction_style=combo.get("instruction_style"), gt_type=combo.get("gt_type"))
        metrics = calc_metric_for_result_list(filtered)
        if metrics['num_total'] == 0: continue
        key = f"plat:{combo.get('platform')} app:{combo.get('application')} inst_style:{combo.get('instruction_style')} gt_type:{combo.get('gt_type')}"
        evaluation_result[key] = metrics
    return evaluation_result

def evaluate_overall(results):
    return calc_metric_for_result_list(results)


def evaluate(results):
    metrics = {
        "fine_grained": evaluate_fine_grained(results),
        "overall": evaluate_overall(results),
    }
    if any(result.get("benchmark") == "ui_vision" for result in results):
        from eval.ui_vision import calculate_ui_vision_official_scores

        ui_vision_details = [
            result
            for result in results
            if result.get("benchmark") == "ui_vision"
        ]
        metrics["ui_vision_official"] = calculate_ui_vision_official_scores(
            ui_vision_details
        )
    return {
        "details": results,
        "metrics": metrics,
    }

# ==================== UI Cluster Search Inference ====================

def _run_cluster_search_for_sample(img_path, instruction, image,
                                   omni_weights, cluster_config, cluster_scorer,
                                   cluster_conf, sample_id, cluster_debug_dir):
    """Run UI cluster search for a single sample.

    Returns a dict with the same shape as PrezoomIterativeNarrowingRunner output:
        {"result": "positive"|"negative", "point": [x, y]|None, "raw_response": str}
    """
    from pace.guideposts.omni_detector import detect_ui_elements
    from pace.zoom.search import run_cluster_search

    img_w, img_h = image.size

    elements = detect_ui_elements(
        image_path=img_path,
        weights_dir=omni_weights,
        conf=cluster_conf,
        device="auto",
    )

    if not elements:
        return {"result": "negative", "point": None,
                "raw_response": "No UI elements detected by OmniParser."}

    debug_dir = None
    if cluster_debug_dir:
        debug_dir = os.path.join(cluster_debug_dir, f"sample_{sample_id}")
        os.makedirs(debug_dir, exist_ok=True)

    result = run_cluster_search(
        image_path=img_path,
        instruction=instruction,
        elements=elements,
        image_width=img_w,
        image_height=img_h,
        config=cluster_config,
        scorer=cluster_scorer,
        out_dir=debug_dir,
    )

    # Save debug trace if requested
    if debug_dir:
        trace_path = os.path.join(debug_dir, "search_trace.json")
        with open(trace_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    click_point = result.get("click_point")
    if click_point is not None:
        return {"result": "positive", "point": click_point,
                "raw_response": json.dumps(result.get("trace", []), default=str)}
    else:
        return {"result": "negative", "point": None,
                "raw_response": json.dumps(result.get("trace", []), default=str)}


def _run_region_guided_for_sample(img_path, instruction, image, runner,
                                  omni_weights, region_scorer, verifier,
                                  top_regions, cluster_k, cluster_conf,
                                  sample_id, cluster_debug_dir,
                                  guidance_mode="crop", soft_dim=False,
                                  soft_dim_factor=0.45):
    """Region-guided PACE for a single sample.

    Regions (OmniParser + KMeans) only propose "where to look"; the actual
    click is produced by the PACE runner regressing coordinates.
      - guidance_mode="crop": hard-crop the region and PACE inside it.
      - guidance_mode="soft": highlight regions on the FULL image (no crop),
        preserving page context; PACE regresses on the annotated image.
    Returns the standard runner-shaped dict.
    """
    from pace.guideposts.omni_detector import detect_ui_elements
    from pace.zoom.search import (
        run_region_guided_pace, run_soft_guided_pace)

    img_w, img_h = image.size

    debug_dir = None
    if cluster_debug_dir:
        debug_dir = os.path.join(cluster_debug_dir, f"sample_{sample_id}")
        os.makedirs(debug_dir, exist_ok=True)

    def _zc_predict(path, instr):
        # Both localization backbones return pixels relative to the image they
        # receive. EMZ additionally accepts a debug directory for its transient
        # parent-child evidence.
        if getattr(runner, "is_evidence_monotonic", False):
            emz_debug = os.path.join(debug_dir, "emz") if debug_dir else None
            return runner.ground_only_positive(instr, path, out_dir=emz_debug)
        return runner.ground_only_positive(instr, path)

    elements = detect_ui_elements(
        image_path=img_path, weights_dir=omni_weights,
        conf=cluster_conf, device="auto",
    )

    # No detections -> PACE on the full image directly (recall escape hatch).
    if not elements:
        r = _zc_predict(img_path, instruction)
        pt = r.get("point")
        return {"result": ("positive" if pt is not None else "negative"),
                "point": pt,
                "raw_response": "no elements detected; full-image PACE fallback."}

    result = run_region_guided_pace(
        image_path=img_path,
        instruction=instruction,
        elements=elements,
        image_width=img_w,
        image_height=img_h,
        pace_predict_fn=_zc_predict,
        region_scorer=region_scorer,
        verifier=verifier,
        fallback_predict_fn=_zc_predict,
        top_regions=top_regions,
        k=cluster_k,
        out_dir=debug_dir,
    ) if guidance_mode != "soft" else run_soft_guided_pace(
        image_path=img_path,
        instruction=instruction,
        elements=elements,
        image_width=img_w,
        image_height=img_h,
        pace_predict_fn=_zc_predict,
        region_scorer=region_scorer,
        fallback_predict_fn=_zc_predict,
        top_regions=top_regions,
        k=cluster_k,
        dim=soft_dim,
        dim_factor=soft_dim_factor,
        out_dir=debug_dir,
    )

    if debug_dir:
        with open(os.path.join(debug_dir, "region_guided_trace.json"), 'w',
                  encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    cp = result.get("click_point")
    compact_trace = {
        "region_selection": result.get("region_selection", {}),
        "attempts": result.get("attempts", []),
        "localization": result.get("localization", {}),
        "final": result.get("final", {}),
    }
    return {"result": ("positive" if cp is not None else "negative"),
            "point": cp,
            "raw_response": json.dumps(compact_trace, default=str)}


# ==================== Main ====================

def main():
    from pace.variants.variants import ABLATION_VARIANTS
    from pace.guideposts.region_selector import (
        DEFAULT_REGION_SELECTOR,
        REGION_SELECTORS,
        validate_region_selector,
    )

    parser = argparse.ArgumentParser()
    # Backend Selection (not required when --use_ui_cluster_search is set)
    parser.add_argument('--backend', type=str, required=False, default=None,
                        choices=['qwen3', 'qwen_vllm', 'uivenus', 'uivenus_vllm',
                                 'gui_g2', 'gui_g2_vllm', 'uitars', 'uitars_vllm',
                                 'uground', 'uground_vllm', 'gta1', 'gta1_vllm',
                                 'internvl35', 'internvl35_vllm'],
                        help="Backend family, with optional *_vllm engine variants. "
                             "Not required with --use_ui_cluster_search.")
    parser.add_argument('--model_type', type=str, required=False, default=None,
                        help="Specific model type, e.g. 'ui_venus_ground_7b', 'qwen3_ground_8b'. "
                             "Not required with --use_ui_cluster_search.")
    parser.add_argument('--model_name_or_path', type=str, required=False)
    
    # Dataset & Task
    parser.add_argument('--benchmark', type=str, default='screenspot_pro',
                        choices=['screenspot_pro', 'ui_vision', 'windeskground'],
                        help="Dataset schema used by the annotation loader.")
    parser.add_argument(
        '--prompt_profile',
        type=str,
        default='auto',
        choices=['auto', 'native', 'ui_vision_official'],
        help=(
            "Grounding prompt/parser protocol. auto selects the released "
            "UI-Vision protocol for --benchmark ui_vision and native "
            "behavior for other benchmarks."
        ),
    )
    parser.add_argument('--screenspot_imgs', type=str, required=True)
    parser.add_argument('--screenspot_test', type=str, required=True)
    parser.add_argument('--task', type=str, required=True)
    parser.add_argument('--log_path', type=str, required=True)
    
    # Filters
    parser.add_argument('--inst_style', type=str, default='all', choices=INSTRUCTION_STYLES + ['all'])
    parser.add_argument('--language', type=str, default='en', choices=LANGUAGES + ['all'])
    parser.add_argument('--gt_type', type=str, default='all', choices=GT_TYPES + ['all'])

    # Algorithm Hyperparams
    parser.add_argument('--in_depth', type=int, default=3)
    parser.add_argument('--in_ratio', type=float, default=0.5)
    parser.add_argument('--in_min_crop', type=int, default=768)
    parser.add_argument('--patch_size', type=int, default=2, choices=[2, 3, 4])
    parser.add_argument('--center_mode', type=str, default='shift', choices=['shift', 'clip', 'shrink'])
    parser.add_argument('--prezoom_px_thresh', type=float, default=50.0)
    parser.add_argument('--direct_vlm', action='store_true', default=False,
                        help="Run exactly one full-image VLM grounding call per "
                             "sample, without pre-zoom, iterative zoom, regions, "
                             "detectors, or verification.")
    parser.add_argument('--zoom_backbone', type=str, default='pace',
                        choices=['pace', 'evidence_monotonic'],
                        help="Localization backbone used after soft region guidance.")
    parser.add_argument('--emz_comparison_crop_size', type=int, default=384,
                        help="Matched crop size for parent-child EMZ arbitration.")
    parser.add_argument('--emz_context_max_side', type=int, default=1024,
                        help="Maximum overview side for EMZ arbitration.")
    parser.add_argument('--emz_decision_policy', type=str, default='evidence',
                        choices=['evidence', 'always_child'],
                        help="EMZ decision-policy ablation: evidence keeps the "
                             "parent-child arbitration; always_child removes it "
                             "(deeper crop always wins, no comparison calls).")

    # The shared evaluator uses the selected PACE variant for inference.
    parser.add_argument(
        '--ablation_variant',
        type=str,
        default=None,
        choices=list(ABLATION_VARIANTS),
        help="Run one isolated method ablation variant.",
    )
    parser.add_argument('--ablation_random_seed', type=int, default=42)

    # UI Cluster Search (alternative to PACE — no VLM needed)
    parser.add_argument('--use_ui_cluster_search', action='store_true', default=False,
                        help="Use UI cluster search (OmniParser + KMeans) instead of PACE. "
                             "Skips VLM backend loading entirely.")
    parser.add_argument('--omni_weights', type=str, default=None,
                        help="OmniParser weights root dir (required with --use_ui_cluster_search).")
    parser.add_argument('--cluster_k', type=int, default=5)
    parser.add_argument('--cluster_max_depth', type=int, default=2)
    parser.add_argument('--cluster_beam_size', type=int, default=2)
    parser.add_argument('--cluster_stop_num_elements', type=int, default=8)
    parser.add_argument('--cluster_conf', type=float, default=0.05)
    parser.add_argument('--cluster_scorer', type=str, default='heuristic',
                        choices=['heuristic', 'vlm'])
    parser.add_argument('--cluster_debug_dir', type=str, default=None,
                        help="Optional dir to save per-sample cluster search debug artifacts.")

    # Sample-level data-parallel sharding (balanced by sample count, not by task).
    # Each shard processes tasks_to_run[shard_id::num_shards], so every GPU gets
    # a near-equal number of samples regardless of per-task file sizes.
    parser.add_argument('--num_shards', type=int, default=1,
                        help="Total number of data-parallel shards.")
    parser.add_argument('--shard_id', type=int, default=0,
                        help="This shard's index in [0, num_shards).")

    # Figure/analysis helper: restrict the run to a hand-picked set of images
    # and print each sample's full trace. Purely additive -- when unset the
    # task list and behavior are exactly as before.
    parser.add_argument('--sample_allowlist', type=str, default=None,
                        help="Optional comma-separated image basenames, or a path "
                             "to a file with one basename per line. When set, only "
                             "samples whose image basename is in the list are run, "
                             "and each sample's full trace is printed to stdout.")

    # Region-guided PACE (insight 2+3+5): regions PROPOSE, PACE CLICKS.
    # Requires a real backend (--backend/--model_type) for coordinate regression.
    parser.add_argument('--use_cluster_guided_pace', action='store_true', default=False,
                        help="Use region-guided PACE: OmniParser+KMeans propose "
                             "regions, then PACE regresses the click inside the "
                             "chosen region, with optional verification + backtracking.")
    parser.add_argument('--region_guidance', choices=['crop', 'soft'], default='crop',
                        help="Region guidance mode: 'crop' (hard-crop the region, "
                             "original) or 'soft' (highlight regions on the full image "
                             "without cropping, preserving page context).")
    parser.add_argument('--soft_dim', action='store_true', default=False,
                        help="Soft mode only: darken non-selected regions to focus "
                             "attention (default: just draw borders).")
    parser.add_argument('--soft_dim_factor', type=float, default=0.45,
                        help="Soft mode brightness factor for non-selected areas.")
    parser.add_argument('--cluster_top_regions', type=int, default=2,
                        help="Number of top regions to try (region-guided PACE).")
    parser.add_argument('--cluster_use_verifier', action='store_true', default=False,
                        help="Enable VLM verification + backtracking. Needs a general "
                             "VLM wired into VLMVerifier; with none, verification is skipped.")
    parser.add_argument('--cluster_vlm_backend', type=str, default='none',
                        choices=['none', 'reuse', 'custom'],
                        help="VLM backend for region scorer/verifier. "
                             "none: no-op region guidance + skipped verification. "
                             "reuse: reuse the loaded model for the selected "
                             "region strategy (no extra memory). "
                             "custom: wire your own VLM in vlm_client.py.")
    parser.add_argument('--region_selector', type=str,
                        default=DEFAULT_REGION_SELECTOR,
                        choices=REGION_SELECTORS,
                        help="Region selection strategy. legacy_json restores "
                             "the pre-85d969b method; cyclic_action keeps the "
                             "action-native board-voting ablation.")
    parser.add_argument('--cluster_vlm_model', type=str, default=None)
    parser.add_argument('--cluster_vlm_api_url', type=str, default=None)
    parser.add_argument('--cluster_vlm_api_key', type=str, default=None)

    args = parser.parse_args()

    # Validate required args based on mode
    exclusive_modes = [
        args.ablation_variant is not None,
        args.direct_vlm,
        args.use_ui_cluster_search,
        args.use_cluster_guided_pace,
    ]
    if sum(bool(mode) for mode in exclusive_modes) > 1:
        parser.error("Select only one alternative grounding mode.")
    if not args.use_ui_cluster_search:
        if not args.backend:
            parser.error("--backend is required when not using --use_ui_cluster_search")
        if not args.model_type:
            parser.error("--model_type is required when not using --use_ui_cluster_search")
    if args.use_cluster_guided_pace:
        try:
            validate_region_selector(
                args.region_selector, args.cluster_vlm_backend
            )
        except ValueError as exc:
            parser.error(str(exc))
    prepared_benchmark_tasks = None
    if args.benchmark == 'ui_vision':
        from eval.ui_vision import (
            load_ui_vision_setting,
            resolve_ui_vision_settings,
            validate_ui_vision_modes,
        )
        try:
            validate_ui_vision_modes(
                args.inst_style, args.language, args.gt_type
            )
            selected_settings = resolve_ui_vision_settings(args.task)
            prepared_benchmark_tasks = []
            for setting in selected_settings:
                for sample in load_ui_vision_setting(
                    args.screenspot_test, setting
                ):
                    sample["task_filename"] = f"ui_vision_{setting}"
                    sample["gt_type"] = "positive"
                    sample["instruction_style"] = "instruction"
                    sample["language"] = "en"
                    prepared_benchmark_tasks.append(sample)
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
    elif args.benchmark == 'windeskground':
        from eval.windeskground import (
            load_windeskground,
            resolve_windeskground_levels,
            validate_windeskground_modes,
        )
        try:
            validate_windeskground_modes(
                args.inst_style, args.language, args.gt_type
            )
            wdg_levels = resolve_windeskground_levels(args.task)
            prepared_benchmark_tasks = load_windeskground(
                args.screenspot_test, wdg_levels
            )
            for sample in prepared_benchmark_tasks:
                sample["task_filename"] = (
                    f"windeskground_{sample['difficulty_level']}"
                )
                sample["instruction_style"] = "instruction"
                sample["language"] = "en"
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
    if args.zoom_backbone == 'evidence_monotonic':
        if not args.use_cluster_guided_pace or args.region_guidance != 'soft':
            parser.error(
                "--zoom_backbone evidence_monotonic currently requires "
                "--use_cluster_guided_pace --region_guidance soft."
            )
        if args.cluster_vlm_backend == 'none':
            parser.error(
                "Evidence-monotonic arbitration requires a general VLM; use "
                "--cluster_vlm_backend reuse (Qwen) or custom."
            )

    import torch
    from tqdm import tqdm

    torch.manual_seed(114514)

    # 1. Build Backend & Runner (or UI Cluster Search scorer)
    prompt_profile = "native"
    prompt_metadata = {
        "official_reproduction": False,
        "checkpoint_extension": False,
        "coordinate_frame": "model_native",
        "max_new_tokens": None,
        "official_source": None,
        "official_commit": None,
    }
    grounding_protocol = None
    if args.benchmark == "ui_vision":
        from eval.ui_vision import resolve_ui_vision_protocol

        grounding_protocol = resolve_ui_vision_protocol(args.prompt_profile)
        if grounding_protocol == "ui_vision_official":
            from pace.backends.ui_vision_prompt import ui_vision_model_metadata

            prompt_metadata = ui_vision_model_metadata(args.model_type)
            prompt_profile = prompt_metadata["name"]
        else:
            prompt_profile = "native"
    elif args.prompt_profile == "ui_vision_official":
        parser.error(
            "--prompt_profile ui_vision_official is only valid with "
            "--benchmark ui_vision"
        )
    if args.use_ui_cluster_search:
        if not args.omni_weights:
            print("[ERROR] --omni_weights is required with --use_ui_cluster_search", file=sys.stderr)
            sys.exit(1)
        model_pt = os.path.join(args.omni_weights, "icon_detect", "model.pt")
        if not os.path.isfile(model_pt):
            print(f"[ERROR] OmniParser weights not found at: {model_pt}", file=sys.stderr)
            sys.exit(1)
        # Lazy import to avoid loading sklearn/PIL extra when not using cluster search
        from pace.guideposts.omni_detector import detect_ui_elements
        from pace.zoom.search import run_cluster_search, ClusterSearchConfig
        from pace.guideposts.scorers import HeuristicClusterScorer, VLMClusterScorer

        _cluster_scorer = (VLMClusterScorer(vlm_call=None) if args.cluster_scorer == 'vlm'
                           else HeuristicClusterScorer())
        _cluster_config = ClusterSearchConfig(
            k=args.cluster_k,
            max_depth=args.cluster_max_depth,
            beam_size=args.cluster_beam_size,
            stop_num_elements=args.cluster_stop_num_elements,
        )
        runner = None  # not used in cluster search mode
        print(f"UI Cluster Search mode: scorer={args.cluster_scorer}, "
              f"k={args.cluster_k}, depth={args.cluster_max_depth}, "
              f"beam={args.cluster_beam_size}, conf={args.cluster_conf}")
    else:
        backend = build_backend(
            args.backend,
            args.model_type,
            args.model_name_or_path,
            grounding_protocol=grounding_protocol,
        )
        print(f"Backend {args.backend} built successfully.")
        if grounding_protocol == "ui_vision_official":
            print(
                "UI-Vision released protocol: "
                f"prompt_profile={prompt_profile}, "
                f"official_reproduction={prompt_metadata['official_reproduction']}, "
                f"checkpoint_extension={prompt_metadata['checkpoint_extension']}"
            )
        if args.ablation_variant:
            from pace.variants.integration import build_ablation_runtime

            try:
                _ablation_runtime = build_ablation_runtime(args, backend)
            except (ValueError, FileNotFoundError, NotImplementedError) as exc:
                parser.error(str(exc))
            runner = None
            ablation_variant = ABLATION_VARIANTS[args.ablation_variant]
            print(
                "Method ablation: "
                f"variant={ablation_variant.name}, proposal={ablation_variant.proposal}, "
                f"selection={ablation_variant.selection}, guidance={ablation_variant.guidance}, "
                f"localizer={ablation_variant.localizer}, k={args.cluster_k}, "
                f"top_regions={args.cluster_top_regions}"
            )
        elif args.direct_vlm:
            from eval.direct_grounding import DirectGroundingRunner
            runner = DirectGroundingRunner(backend)
            print("Direct VLM mode: one full-image grounding call per sample.")
        else:
            runner = PrezoomIterativeNarrowingRunner(
                backend=backend,
                max_search_depth=args.in_depth,
                shrink_ratio=args.in_ratio,
                min_crop_size=args.in_min_crop,
                debug=True,
                patch_size=args.patch_size,
                center_mode=args.center_mode,
                prezoom_px_thresh=args.prezoom_px_thresh
            )

            # Region-guided PACE setup (regions propose, PACE clicks).
            _region_scorer = None
            _verifier = None
            if args.use_cluster_guided_pace:
                if not args.omni_weights:
                    print("[ERROR] --omni_weights is required with "
                          "--use_cluster_guided_pace", file=sys.stderr)
                    sys.exit(1)
                model_pt = os.path.join(args.omni_weights, "icon_detect", "model.pt")
                if not os.path.isfile(model_pt):
                    print(f"[ERROR] OmniParser weights not found at: {model_pt}",
                          file=sys.stderr)
                    sys.exit(1)
                from pace.guideposts.region_selector import (
                    build_region_selector,
                )
                from pace.guideposts.scorers import VLMVerifier
                from pace.backends.vlm_client import (
                    VLMCallConfig, build_vlm_call, make_reuse_vlm_call)
                if args.cluster_vlm_backend == 'reuse':
                    _cluster_vlm_call = make_reuse_vlm_call(backend.model)
                else:
                    _cluster_vlm_call = build_vlm_call(VLMCallConfig(
                        backend=args.cluster_vlm_backend,
                        model=args.cluster_vlm_model,
                        api_url=args.cluster_vlm_api_url,
                        api_key=args.cluster_vlm_api_key,
                    ))
                _region_scorer = build_region_selector(
                    selector=args.region_selector,
                    cluster_vlm_backend=args.cluster_vlm_backend,
                    backend_name=args.backend,
                    backend=backend,
                    vlm_call=_cluster_vlm_call,
                )
                _verifier = (VLMVerifier(vlm_call=_cluster_vlm_call)
                             if args.cluster_use_verifier else None)
                if args.zoom_backbone == 'evidence_monotonic':
                    from pace.zoom.evidence_monotonic_zoom import (
                        EvidenceMonotonicZoomConfig,
                        EvidenceMonotonicZoomRunner,
                    )
                    runner = EvidenceMonotonicZoomRunner(
                        ground_fn=backend.infer_norm_point,
                        vlm_call=_cluster_vlm_call,
                        config=EvidenceMonotonicZoomConfig(
                            max_depth=args.in_depth,
                            shrink_ratio=args.in_ratio,
                            min_crop_size=args.in_min_crop,
                            comparison_crop_size=args.emz_comparison_crop_size,
                            context_max_side=args.emz_context_max_side,
                            center_mode=args.center_mode,
                        ),
                        debug=False,
                    )
                print(f"Region-guided PACE mode: top_regions={args.cluster_top_regions}, "
                      f"k={args.cluster_k}, conf={args.cluster_conf}, "
                      f"backbone={args.zoom_backbone}, "
                      f"vlm_backend={args.cluster_vlm_backend}, "
                      f"region_selector={args.region_selector}, "
                      f"verifier={'on' if args.cluster_use_verifier else 'off'}")

    # 2. Prepare Tasks
    if prepared_benchmark_tasks is not None:
        tasks_to_run = prepared_benchmark_tasks
    else:
        if args.task == "all":
            task_filenames = [
                os.path.splitext(f)[0]
                for f in os.listdir(args.screenspot_test)
                if f.endswith(".json")
            ]
        else:
            task_filenames = args.task.split(",")

        inst_styles = (INSTRUCTION_STYLES if args.inst_style == "all"
                       else args.inst_style.split(","))
        languages = (LANGUAGES if args.language == "all"
                     else args.language.split(","))
        gt_types = (GT_TYPES if args.gt_type == "all"
                    else args.gt_type.split(","))

        tasks_to_run = []
        for task_filename in task_filenames:
            path = os.path.join(args.screenspot_test, task_filename + ".json")
            if not os.path.exists(path):
                print(f"[Warn] Task file not found: {path}")
                continue

            with open(path, 'r') as f:
                task_data = json.load(f)

            for inst_style in inst_styles:
                for gt_type in gt_types:
                    for lang in languages:
                        for task_instance in task_data:
                            ti = copy.deepcopy(task_instance)
                            ti["task_filename"] = task_filename
                            ti["gt_type"] = gt_type
                            ti["instruction_style"] = inst_style
                            ti["language"] = lang

                            # CN support check
                            if lang == "cn":
                                if (inst_style != 'instruction'
                                        or gt_type != 'positive'):
                                    continue
                                ti["prompt_to_evaluate"] = ti.get(
                                    "instruction_cn", ""
                                )
                            else:
                                ti["prompt_to_evaluate"] = ti.get(
                                    "instruction", ""
                                )

                            tasks_to_run.append(ti)
    
    print(f"Total tasks to run: {len(tasks_to_run)}")

    # Optional image allowlist (figure/analysis helper): keep only samples whose
    # image basename is listed. Applied before sharding so a single-shard run
    # sees the full filtered set.
    if args.sample_allowlist:
        raw = args.sample_allowlist
        if os.path.isfile(raw):
            with open(raw, 'r', encoding='utf-8') as f:
                names = set()
                for ln in f:
                    ln = ln.split('#', 1)[0].strip()
                    if ln:
                        names.add(ln)
        else:
            names = {s.strip() for s in raw.split(',') if s.strip()}
        names = {os.path.basename(n) for n in names}
        before = len(tasks_to_run)
        tasks_to_run = [
            t for t in tasks_to_run
            if os.path.basename(t.get("img_filename", "")) in names
        ]
        matched = {os.path.basename(t.get("img_filename", "")) for t in tasks_to_run}
        print(f"[allowlist] filtered {before} -> {len(tasks_to_run)} samples "
              f"across {len(names)} image name(s)")
        missing = names - matched
        if missing:
            print(f"[allowlist] WARNING: {len(missing)} name(s) not matched: "
                  f"{sorted(missing)}")

    # Sample-level sharding: balanced split across GPUs by sample count.
    if args.num_shards > 1:
        if not (0 <= args.shard_id < args.num_shards):
            parser.error(f"--shard_id must be in [0, {args.num_shards})")
        tasks_to_run = tasks_to_run[args.shard_id::args.num_shards]
        print(f"[shard {args.shard_id}/{args.num_shards}] running {len(tasks_to_run)} samples")

    # 3. Run Inference
    results = []
    for sample in tqdm(tasks_to_run):
        img_path = os.path.join(args.screenspot_imgs, sample["img_filename"])
        if not os.path.exists(img_path):
            print(f"[Error] Image not found: {img_path}")
            continue
            
        image = Image.open(img_path).convert('RGB')

        if args.ablation_variant:
            response = _ablation_runtime.run_sample(
                image_path=img_path,
                instruction=sample["prompt_to_evaluate"],
                sample_id=sample.get("id") or sample.get("img_filename", "unknown"),
            )
        elif args.use_ui_cluster_search:
            r = _run_cluster_search_for_sample(
                img_path=img_path,
                instruction=sample["prompt_to_evaluate"],
                image=image,
                omni_weights=args.omni_weights,
                cluster_config=_cluster_config,
                cluster_scorer=_cluster_scorer,
                cluster_conf=args.cluster_conf,
                sample_id=sample.get("id", "unknown"),
                cluster_debug_dir=args.cluster_debug_dir,
            )
            if sample["gt_type"] == "positive":
                response = r
            else:
                response = {"result": ("negative" if r["point"] is None else "positive"),
                            "point": r["point"],
                            "raw_response": r.get("raw_response", "")}
        elif args.use_cluster_guided_pace:
            r = _run_region_guided_for_sample(
                img_path=img_path,
                instruction=sample["prompt_to_evaluate"],
                image=image,
                runner=runner,
                omni_weights=args.omni_weights,
                region_scorer=_region_scorer,
                verifier=_verifier,
                top_regions=args.cluster_top_regions,
                cluster_k=args.cluster_k,
                cluster_conf=args.cluster_conf,
                sample_id=sample.get("id", "unknown"),
                cluster_debug_dir=args.cluster_debug_dir,
                guidance_mode=args.region_guidance,
                soft_dim=args.soft_dim,
                soft_dim_factor=args.soft_dim_factor,
            )
            if sample["gt_type"] == "positive":
                response = r
            else:
                response = {"result": ("negative" if r["point"] is None else "positive"),
                            "point": r["point"],
                            "raw_response": r.get("raw_response", "")}
        else:
            # Grounding
            if sample["gt_type"] == "positive":
                response = runner.ground_only_positive(sample["prompt_to_evaluate"], image)
            else:
                r = runner.ground_only_positive(sample["prompt_to_evaluate"], image)
                # For negative sample: result is correct if point is None (negative)
                # But here we just return what we got, evaluation logic handles correctness
                response = {"result": ("negative" if r["point"] is None else "positive"),
                            "point": r["point"],
                            "raw_response": r.get("raw_response","")}

        if response is None:
            continue

        point_px = response["point"]
        
        sample_result = {
            "id": sample.get("id"),
            "img_path": img_path,
            "benchmark": args.benchmark,
            "group": sample.get("group"),
            "grounding_type": sample.get("grounding_type"),
            "setting": sample.get("setting"),
            "platform": sample.get("platform"),
            "application": sample.get("application"),
            "app_name": sample.get("app_name"),
            "category": sample.get("category"),
            "task_type": sample.get("task_type"),
            "box_type": sample.get("box_type"),
            "capability_groups": sample.get("capability_groups", []),
            "gui_types": sample.get("gui_types", []),
            "instruction_variant": sample.get("instruction_variant"),
            "language": sample.get("language"),
            "instruction_style": sample.get("instruction_style"),
            "prompt_to_evaluate": sample.get("prompt_to_evaluate"),
            "gt_type": sample.get("gt_type"),
            "ui_type": sample.get("ui_type"),
            "data_type": sample.get("data_type"),
            "image_size": sample.get("image_size"),
            "prompt_profile": prompt_profile,
            "grounding_protocol": grounding_protocol or "native",
            "official_reproduction": prompt_metadata["official_reproduction"],
            "checkpoint_extension": prompt_metadata["checkpoint_extension"],
            "coordinate_frame": prompt_metadata["coordinate_frame"],
            "max_new_tokens": prompt_metadata["max_new_tokens"],
            "official_source": prompt_metadata["official_source"],
            "official_commit": prompt_metadata["official_commit"],
            "task_filename": sample["task_filename"],
            "pred": point_px,
            "raw_response": response.get("raw_response", ""),
            "explicit_refusal": bool(response.get("explicit_refusal", False)),
        }
        # 4. Correctness Check (On-the-fly)
        if args.benchmark == "ui_vision":
            from eval.ui_vision import evaluate_ui_vision_sample

            official_result = evaluate_ui_vision_sample(sample, response)
            correctness = official_result["correctness"]
            sample_result["bbox"] = sample.get("bbox")
            sample_result.update(official_result)
        elif sample["gt_type"] == "positive":
            correctness = eval_sample_positive_gt(sample, response)
            sample_result["bbox"] = sample.get("bbox")
        else:
            correctness = eval_sample_negative_gt(sample, response)

        sample_result["correctness"] = correctness
        results.append(sample_result)

        # Allowlist mode: emit each sample's full trace for figure authoring.
        if args.sample_allowlist:
            print("\n" + "=" * 78)
            print(f"[TRACE] img={os.path.basename(img_path)} "
                  f"gt_type={sample.get('gt_type')} correctness={correctness}")
            print(f"[TRACE] instruction={sample.get('prompt_to_evaluate')}")
            print(f"[TRACE] pred={point_px} bbox={sample.get('bbox')}")
            _raw = sample_result.get("raw_response", "")
            try:
                _parsed = json.loads(_raw)
                print("[TRACE] raw_response(parsed):")
                print(json.dumps(_parsed, indent=2, ensure_ascii=False, default=str))
            except (ValueError, TypeError):
                print(f"[TRACE] raw_response: {_raw}")
            print("=" * 78 + "\n")

    # 5. Evaluate & Dump
    report = evaluate(results)
    os.makedirs(os.path.dirname(args.log_path), exist_ok=True)
    with open(args.log_path, 'w') as f:
        json.dump(report, f, indent=4)
    
    print(f"Evaluation finished. Results saved to {args.log_path}")

if __name__ == "__main__":
    main()
