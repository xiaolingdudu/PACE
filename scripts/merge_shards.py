#!/usr/bin/env python
"""Merge per-GPU shard result files into a single benchmark report.

Each shard file is produced by eval/screenspot_pro.py and has the
shape {"details": [...per-sample...], "metrics": {...}}. This script
concatenates all shards' `details` and recomputes the official metrics using
the same `evaluate` function, so the merged report matches a single full run.

Usage:
    python scripts/merge_shards.py \
        --shards "results/sspro/region_guided_shard_*.json" \
        --out    "results/sspro/region_guided_qwen25vl3b.json"
"""
import argparse
import glob
import json
import os
import sys

# Make the evaluator importable when called as a script.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _CODE_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", required=True,
                        help="Shard JSON paths or glob patterns.")
    parser.add_argument("--out", required=True,
                        help="Output path for the merged report.")
    args = parser.parse_args()

    from eval.screenspot_pro import evaluate

    shard_files = sorted({path for pattern in args.shards for path in glob.glob(pattern)})
    if not shard_files:
        print(f"[ERR] No shard files matched: {args.shards}", file=sys.stderr)
        sys.exit(1)

    all_details = []
    for f in shard_files:
        with open(f, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        details = data.get("details", [])
        print(f"  {f}: {len(details)} samples")
        all_details.extend(details)

    print(f"Merged {len(shard_files)} shards -> {len(all_details)} samples total")

    report = evaluate(all_details)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=4, ensure_ascii=False)

    overall = report.get("metrics", {}).get("overall", {})
    print(f"Merged report saved to {args.out}")
    print(f"Overall metrics: {json.dumps(overall, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
