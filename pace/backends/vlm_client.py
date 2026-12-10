"""Pluggable VLM caller interface for region-guided PACE.

Fixes the calling contract WITHOUT binding to any concrete service. Both
VLMRegionScorer and VLMVerifier consume a callable of the form:

    vlm_call(prompt: str, image_paths: list[str]) -> str

`build_vlm_call(config)` returns such a callable (or None). The first version
only implements the "none" backend (returns None -> no-op region guidance /
skipped verification). Other backends raise a clear
NotImplementedError so the wiring points are obvious. Later you can implement
Qwen3-VL / UI-Venus / an internal HTTP API under the "custom" branch.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class VLMCallConfig:
    """Configuration for constructing a VLM caller.

    Attributes:
        backend: "none" (no VLM; no-op/skipped) or "custom" (to be wired).
        model: Model name/identifier (backend-specific).
        api_url: Endpoint URL for HTTP-based backends.
        api_key: Credential for HTTP-based backends.
        temperature: Sampling temperature.
        max_tokens: Max new tokens to generate.
    """
    backend: str = "none"
    model: Optional[str] = None
    api_url: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 512


def build_vlm_call(config: VLMCallConfig) -> Optional[Callable[[str, List[str]], str]]:
    """Build a vlm_call callable from config.

    Args:
        config: VLMCallConfig describing the desired backend.

    Returns:
        A callable vlm_call(prompt, image_paths) -> str, or None when
        backend == "none" (callers must treat None as "no VLM available").

    Raises:
        NotImplementedError: for backends that are not implemented yet.
    """
    backend = (config.backend or "none").lower()

    if backend == "none":
        # No VLM: region guidance is skipped and verification is unavailable.
        return None

    if backend == "custom":
        raise NotImplementedError(
            "The 'custom' VLM backend is not implemented yet. Wire your "
            "Qwen3-VL / UI-Venus / internal API here and return a callable "
            "with signature vlm_call(prompt: str, image_paths: list[str]) -> str. "
            f"(model={config.model!r}, api_url={config.api_url!r})"
        )

    raise NotImplementedError(
        f"Unknown VLM backend: {config.backend!r}. Supported: 'none', 'reuse', 'custom'."
    )


def make_reuse_vlm_call(model) -> Callable[[str, List[str]], str]:
    """Reuse an already-loaded grounding model as a general VLM.

    Lets the same model that does PACE coordinate regression also serve as
    the region scorer / verifier VLM, with zero extra memory or downloads. The
    model must expose ``chat_text(prompt: str, image_paths: list[str]) -> str``
    (implemented by Qwen3VLModel).

    Args:
        model: The loaded grounding model instance (e.g. backend.model).

    Returns:
        A callable vlm_call(prompt, image_paths) -> str.

    Raises:
        NotImplementedError: if the model lacks a general chat interface.
    """
    if not hasattr(model, "chat_text"):
        raise NotImplementedError(
            "The loaded backend model does not support general text chat "
            "(missing `chat_text`). Reuse is currently supported for the "
            "'qwen3' backend (Qwen3VLModel) only."
        )

    def _call(prompt: str, image_paths: List[str]) -> str:
        return model.chat_text(prompt, image_paths)

    return _call
