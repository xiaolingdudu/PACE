# Benchmark Data Preparation

All evaluation entries read benchmark data from local directories. The
default layout used throughout the scripts is:

```
PACE/
└── data/
    ├── ScreenSpot-Pro/
    ├── UI-Vision/
    └── WinDeskGround/
```

Any location works — every entry accepts explicit path arguments.

## ScreenSpot-Pro

1. Download from the official release:
   [likaixin/ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro).
2. Expected layout:

```
data/ScreenSpot-Pro/
├── images/           # <application>/<image>.png
└── annotations/      # <application>.json (one file per application)
```

3. Pass `--screenspot_imgs data/ScreenSpot-Pro/images
   --screenspot_test data/ScreenSpot-Pro/annotations --task all` to
   `eval/screenspot_pro.py`, or run `bash scripts/run_screenspot_pro.sh`.

## UI-Vision

1. Request/download the dataset from the official site:
   [uivision.github.io](https://uivision.github.io/) (element grounding split).
2. Expected layout:

```
data/UI-Vision/
├── images/                       # <software>/<screenshot>.png
└── annotations/element_grounding/
    ├── element_grounding_basic.json
    ├── element_grounding_functional.json
    └── element_grounding_spatial.json
```

3. Run `eval/screenspot_pro.py --benchmark ui_vision` with
   `--screenspot_imgs data/UI-Vision/images --screenspot_test data/UI-Vision`.
   The reported headline metric is the **Final Avg**: the unweighted mean of
   Basic / Functional / Spatial accuracy.

## WinDeskGround (L1–L5)

WinDeskGround is a simulated multi-window Windows-desktop grounding benchmark
organised by difficulty level. Expected layout:

```
data/WinDeskGround/simulation/
├── L1/ ... L5/
│   ├── images/           # rendered desktop screenshots
│   └── test.json         # instructions + boxes (+ target_visible_ratio)
```

The launcher evaluates L3–L5 by default. Use `LEVELS=L3 bash scripts/run_windeskground.sh` to evaluate a single level.

## OmniParser weights (Canvas Guideposts)

```bash
hf download microsoft/OmniParser-v2.0 icon_detect/model.pt \
    --local-dir external/omniparser/weights
```

The detector loader expects `external/omniparser/weights/icon_detect/model.pt`
(override with `OMNI_WEIGHTS` in the launch scripts or `--omni_weights` in the evaluator).
