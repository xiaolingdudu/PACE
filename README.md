# PACE: Progressive Arbitration of Clicks with Evidence for Training-Free GUI Grounding

[![arXiv:2612.17984](https://img.shields.io/badge/arXiv-2612.17984-b31b1b)](https://arxiv.org/abs/2612.17984)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-475569)](https://arxiv.org/pdf/2612.17984)
[![Results](https://img.shields.io/badge/Results-GitHub_Release-3B82A0)](https://github.com/xiaolingdudu/PACE/releases)
[![License: MIT](https://img.shields.io/badge/Code_license-MIT-blue)](LICENSE)

**Yi Zou, Shun Zou, Jinming Yao, Zhengyang Zhou, and Xu Wang**

**AAAI-27 Main Technical Track**

PACE improves instruction-to-click grounding with frozen vision-language models. It proposes new clicks from closer views and checks each proposed update using the full screenshot and local views at the same scale.

[![Figure 1. PACE compares clicks using matched-scale views and improves grounding on ScreenSpot-Pro and WinDeskGround.](assets/fig1_teaser.png)](https://arxiv.org/pdf/2612.17984)

*Figure 1. The two stages of PACE and selected results on ScreenSpot-Pro and WinDeskGround.*

---

## 📑 Contents

- [Results](#-results)
- [Quick start](#-quick-start)
- [Method and project structure](#-method-and-project-structure)
- [Evaluation](#-evaluation)
- [Citation](#-citation) · [License](#license)

## 📊 Results

The paper evaluates general-purpose and GUI-specialized models from 3B to 72B parameters. Mean accuracy gains over the base models are in percentage points (pp). [Paper](https://arxiv.org/abs/2612.17984)

| Benchmark | Coverage of the PACE prediction archive | Mean gain | Release asset |
|---|---|---:|---|
| ScreenSpot-Pro | 12 backbones | **+11.2 pp** | `pace-results-screenspot-pro.zip` |
| UI-Vision | 12 backbones across Basic, Functional, and Spatial | **+3.3 pp** | `pace-results-ui-vision.zip` |
| WinDeskGround | 10 backbones evaluated at L3, L4, and L5 | **+4.6 pp** | `pace-results-windeskground.zip` |

The three ZIPs contain 54 per-run JSON reports with per-sample predictions and evaluation results. Look for the named assets on [GitHub Releases](https://github.com/xiaolingdudu/PACE/releases). Extract each ZIP from the repository root to populate `results/<benchmark>/`. The [CPU scoring example](#recompute-scores-from-the-archives) reads those files directly.

## 🚀 Quick start

Use Python 3.10 and a CUDA environment suitable for your VLM.

```bash
git clone https://github.com/xiaolingdudu/PACE.git
cd PACE
conda create -n pace python=3.10 -y
conda activate pace
python -m pip install -r requirements.txt vllm
```

Download OmniParser V2's UI-element detector for Canvas Guideposts.

```bash
hf download microsoft/OmniParser-v2.0 icon_detect/model.pt \
  --local-dir external/omniparser/weights
```

Prepare the ScreenSpot-Pro images and annotations, then run PACE with Qwen2.5-VL-7B. The default paths are listed in the [data preparation guide](docs/DATA.md).

```bash
NUM_GPUS=1 bash scripts/run_screenspot_pro.sh
```

The launcher writes the merged predictions and metrics to `outputs/screenspot_pro_qwen2_5_vl_7b/`.

## 🧭 Method and project structure

1. **Canvas Guideposts** marks instruction-relevant groups of detected UI elements on the full screenshot.
2. **Winner-Stays Refinement** proposes a click from a closer view and compares it with the current click using the screenshot and matched-scale crops. The decision determines whether to update the click and continue refining.

![Figure 2. Canvas Guideposts and Winner-Stays Refinement.](assets/pace_framework.png)

```text
PACE/
├── pace/
│   ├── guideposts/      UI detection, spatial clustering, and region selection
│   ├── zoom/            Candidate grounding and matched-scale comparison
│   ├── variants/        Pipeline variants and evaluator integration
│   └── backends/        VLM adapters and coordinate parsing
├── eval/               Benchmark loading and scoring
├── scripts/            Benchmark launchers and shard merging
├── docs/DATA.md        Dataset layouts and detector weights
└── assets/             Paper figures
```

## 🧪 Evaluation

All three launchers run the full PACE pipeline. The following uses Qwen2.5-VL-7B. Set `MODEL_TYPE` and `MODEL_DIR` together to use a different backbone. `NUM_GPUS` sets the number of data-parallel replicas, with one model replica per GPU. [Data preparation](docs/DATA.md)

```bash
NUM_GPUS=1 bash scripts/run_screenspot_pro.sh
NUM_GPUS=1 bash scripts/run_ui_vision.sh
NUM_GPUS=1 LEVELS=L3,L4,L5 bash scripts/run_windeskground.sh
```

### Recompute scores from the archives

After extracting the ZIPs, run this from the repository root. It reports click accuracy from the stored correctness labels. UI-Vision gives equal weight to Basic, Functional, and Spatial. WinDeskGround reports an accuracy for each model and difficulty level.

```bash
python - <<'PY'
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json

for path in sorted(Path("results").glob("*/*.json")):
    scores = defaultdict(list)
    for sample in json.loads(path.read_text(encoding="utf-8"))["details"]:
        group = sample["group"] if path.parent.name == "ui_vision" else "overall"
        scores[group].append(sample["correctness"] == "correct")
    accuracy = 100 * mean(mean(group) for group in scores.values())
    print(f"{path.parent.name:15s} {path.stem:48s} {accuracy:6.2f}%")
PY
```

## 📚 Citation

```bibtex
@misc{zou2026pace,
  title         = {{PACE}: Progressive Arbitration of Clicks with Evidence for Training-Free {GUI} Grounding},
  author        = {Zou, Yi and Zou, Shun and Yao, Jinming and Zhou, Zhengyang and Wang, Xu},
  year          = {2026},
  eprint        = {2612.17984},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.17984}
}
```

## License

The code is released under the [MIT License](LICENSE). OmniParser weights and the benchmark datasets follow their respective licenses.
