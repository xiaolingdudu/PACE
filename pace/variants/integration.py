"""Thin adapter between ablation variants and the shared evaluator."""

from __future__ import annotations

import os

from eval.direct_grounding import DirectGroundingRunner
from pace.zoom.evidence_monotonic_zoom import (
    EvidenceMonotonicZoomConfig,
    EvidenceMonotonicZoomRunner,
)
from pace.guideposts.omni_detector import (
    detect_ui_elements,
    load_omni_icon_detector,
)
from pace.guideposts.region_selector import build_region_selector
from pace.backends.vlm_client import (
    VLMCallConfig,
    build_vlm_call,
    make_reuse_vlm_call,
)

from .runtime import AblationConfig, AblationRuntime
from .standard_zoom import StandardIterativeZoomRunner
from .variants import get_ablation_variant


def build_ablation_runtime(args, backend):
    """Build exactly the components needed by one registered variant."""
    variant = get_ablation_variant(args.ablation_variant)
    localizers = {}
    if variant.localizer == "direct":
        localizers["direct"] = DirectGroundingRunner(backend)
    elif variant.localizer == "standard_zoom":
        localizers["standard_zoom"] = StandardIterativeZoomRunner(
            ground_fn=backend.infer_norm_point,
            config=EvidenceMonotonicZoomConfig(
                max_depth=args.in_depth,
                shrink_ratio=args.in_ratio,
                min_crop_size=args.in_min_crop,
                comparison_crop_size=args.emz_comparison_crop_size,
                context_max_side=args.emz_context_max_side,
                center_mode=args.center_mode,
            ),
        )

    needs_vlm = variant.localizer == "emz" or variant.selection == "query"
    vlm_call = None
    if needs_vlm:
        if args.cluster_vlm_backend == "reuse":
            vlm_call = make_reuse_vlm_call(backend.model)
        else:
            vlm_call = build_vlm_call(VLMCallConfig(
                backend=args.cluster_vlm_backend,
                model=args.cluster_vlm_model,
                api_url=args.cluster_vlm_api_url,
                api_key=args.cluster_vlm_api_key,
            ))
        if vlm_call is None:
            raise ValueError(
                f"Ablation variant {variant.name!r} needs a general VLM; "
                "set --cluster_vlm_backend reuse."
            )

    if variant.localizer == "emz":
        localizers["emz"] = EvidenceMonotonicZoomRunner(
            ground_fn=backend.infer_norm_point,
            vlm_call=vlm_call,
            config=EvidenceMonotonicZoomConfig(
                max_depth=args.in_depth,
                shrink_ratio=args.in_ratio,
                min_crop_size=args.in_min_crop,
                comparison_crop_size=args.emz_comparison_crop_size,
                context_max_side=args.emz_context_max_side,
                center_mode=args.center_mode,
                decision_policy=getattr(args, "emz_decision_policy", "evidence"),
            ),
            debug=bool(args.cluster_debug_dir),
        )

    detector_fn = None
    if variant.proposal == "ui":
        if not args.omni_weights:
            raise ValueError(
                f"Ablation variant {variant.name!r} requires --omni_weights."
            )
        model_path = os.path.join(
            args.omni_weights, "icon_detect", "model.pt"
        )
        if not os.path.isfile(model_path):
            raise ValueError(f"OmniParser weights not found at: {model_path}")
        detector = load_omni_icon_detector(args.omni_weights, device="auto")

        def detector_fn(image_path):
            return detect_ui_elements(
                image_path,
                weights_dir=args.omni_weights,
                conf=args.cluster_conf,
                device="auto",
                detector=detector,
            )

    query_scorer = None
    if variant.selection == "query":
        query_scorer = build_region_selector(
            selector="json_coordinate",
            cluster_vlm_backend=args.cluster_vlm_backend,
            backend_name=args.backend,
            backend=backend,
            vlm_call=vlm_call,
        )

    return AblationRuntime(
        variant=variant,
        config=AblationConfig(
            cluster_k=args.cluster_k,
            top_regions=args.cluster_top_regions,
            random_seed=args.ablation_random_seed,
            soft_dim=args.soft_dim,
            soft_dim_factor=args.soft_dim_factor,
            debug_dir=args.cluster_debug_dir,
        ),
        localizers=localizers,
        detector_fn=detector_fn,
        query_scorer=query_scorer,
    )
