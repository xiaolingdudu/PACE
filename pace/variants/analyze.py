#!/usr/bin/env python3
"""Summarize mechanism-level ablation diagnostics from result JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pace.variants.diagnostics import summarize_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--json-out")
    args = parser.parse_args()

    summaries = {}
    for report_path in args.reports:
        with open(report_path, encoding="utf-8") as handle:
            report = json.load(handle)
        summary = summarize_report(report)
        summaries[report_path] = summary
        hit = summary["selected_region_hit_rate"]
        area = summary["mean_selected_area_ratio"]
        print(f"=== {Path(report_path).stem} ===")
        print(f"samples={summary['samples']}  accuracy={summary['accuracy']:.2%}")
        if hit is not None:
            print(
                f"region_hit={hit:.2%}  selected_area={area:.2%}  "
                f"region_samples={summary['region_examples']}"
            )
        print(
            "viewport complete/fragmented/lost="
            f"{summary.get('complete_viewports', 0)}/"
            f"{summary.get('fragmented_viewports', 0)}/"
            f"{summary.get('lost_viewports', 0)}"
        )
        print(
            "EMZ rescue/harm/safe-preserve="
            f"{summary.get('accepted_child_rescue', 0)}/"
            f"{summary.get('accepted_child_harm', 0)}/"
            f"{summary.get('safe_parent_preservation', 0)}  "
            f"calls grounding/comparison="
            f"{summary.get('grounding_calls', 0)}/"
            f"{summary.get('comparison_calls', 0)}"
        )

    if args.json_out:
        output = Path(args.json_out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
