# PACE: Progressive Arbitration of Clicks with Evidence for Training-Free GUI Grounding

Training-free GUI grounding: **Canvas Guideposts** mark instruction-relevant
regions on the intact screenshot, then **Winner-Stays Refinement** accepts a
zoomed-in prediction only when matched-scale visual evidence supports it.

<p align="center">
  <img src="assets/fig1_teaser.png" width="62%" alt="PACE teaser">
</p>

![PACE framework](assets/pace_framework.png)

## Installation

```bash
git clone https://github.com/xiaolingdudu/PACE.git && cd PACE
conda create -n pace python=3.10 -y && conda activate pace
pip install -r requirements.txt vllm
```

OmniParser `icon_detect` weights (for Canvas Guideposts):

```bash
hf download microsoft/OmniParser-v2.0 icon_detect/model.pt \
    --local-dir external/omniparser/weights
```

Benchmark data preparation: [`docs/DATA.md`](docs/DATA.md).

## Quickstart

Run these commands from the repository root with the required weights and benchmark data in place. Set `NUM_GPUS` to the number of data-parallel replicas (one model replica per GPU).

```bash
MODEL_TYPE=qwen2_5_vl_7b MODEL_DIR=Qwen/Qwen2.5-VL-7B-Instruct NUM_GPUS=1 \
    bash scripts/run_screenspot_pro.sh
MODEL_TYPE=qwen3_vl_32b  MODEL_DIR=Qwen/Qwen3-VL-32B-Instruct  NUM_GPUS=1 \
    bash scripts/run_ui_vision.sh
MODEL_TYPE=qwen2_5_vl_7b MODEL_DIR=Qwen/Qwen2.5-VL-7B-Instruct NUM_GPUS=1 \
    bash scripts/run_windeskground.sh
```

The launchers write per-sample predictions and aggregate metrics to `outputs/`.
UI-Vision reports the mean across Basic, Functional, and Spatial. The
WinDeskGround launcher evaluates L3–L5 by default.

## 📁 Project Structure

```
PACE/
├── pace/                              # Method implementation
│   ├── guideposts/                    # Stage 1: Canvas Guideposts
│   │   ├── omni_detector.py           # OmniParser V2 icon_detect wrapper
│   │   ├── clusterer.py               # K-Means spatial regions
│   │   ├── region_selector.py         # Instruction-conditioned region selection
│   │   └── scorers.py                 # Region scoring utilities
│   ├── zoom/                          # Stage 2: Winner-Stays Refinement
│   │   ├── evidence_monotonic_zoom.py # Evidence-gated zoom loop (core)
│   │   ├── evidence_views.py          # Overview + matched-scale crops
│   │   ├── spatial_grounding.py       # Viewport shrink and coordinate map-back
│   │   ├── local_pace.py              # Local grounding calls
│   │   ├── search.py                  # Guideposts + zoom orchestration
│   │   └── visualize.py               # Trace rendering
│   ├── variants/                      # Pipeline runtime and configurations
│   │   ├── runtime.py                 # Per-sample execution
│   │   ├── variants.py                # Variant registry (direct / zoom / full)
│   │   ├── standard_zoom.py           # Unconditional-update zoom
│   │   ├── regions.py, selectors.py   # Region plumbing
│   │   └── integration.py             # Evaluator hook
│   └── backends/                      # 12 open-source VLM backbones
│       ├── qwen_vllm.py               # Qwen2.5-VL / Qwen3-VL (vLLM)
│       ├── internvl35_vllm.py         # InternVL3.5 (vLLM)
│       ├── ui_venus_ground_*.py       # UI-Venus-7B / 72B
│       ├── ui_tars_*.py               # UI-TARS-1.5-7B
│       ├── gui_g2_*.py                # GUI-G2-7B
│       ├── *_parsing.py               # Backbone-native coordinate parsers
│       └── vlm_client.py              # Shared VLM call interface
├── eval/                              # Evaluation entries
│   ├── screenspot_pro.py              # Main entry (--benchmark selects the set)
│   ├── ui_vision.py                   # UI-Vision loader + official metric
│   ├── windeskground.py               # WinDeskGround L1-L5 loader
│   └── direct_grounding.py            # Direct baseline runner
├── scripts/                           # Multi-GPU launchers (one shard per GPU)
│   ├── run_screenspot_pro.sh          # ScreenSpot-Pro
│   ├── run_ui_vision.sh               # UI-Vision
│   ├── run_windeskground.sh           # WinDeskGround L3-L5
│   └── merge_shards.py                # Shard merge and metric aggregation
├── docs/DATA.md                       # Benchmark data preparation
├── assets/                            # Figures
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT ([LICENSE](LICENSE)). OmniParser weights and benchmark datasets follow
their own licenses.
