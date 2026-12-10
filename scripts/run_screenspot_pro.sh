#!/usr/bin/env bash
# PACE on ScreenSpot-Pro: data-parallel evaluation, one model replica per GPU.
#
#   MODEL_TYPE=qwen2_5_vl_7b MODEL_DIR=Qwen/Qwen2.5-VL-7B-Instruct \
#       bash scripts/run_screenspot_pro.sh
set -euo pipefail

MODEL_TYPE=${MODEL_TYPE:-qwen2_5_vl_7b}
MODEL_DIR=${MODEL_DIR:-Qwen/Qwen2.5-VL-7B-Instruct}
BACKEND=${BACKEND:-qwen_vllm}
DATA_ROOT=${DATA_ROOT:-./data/ScreenSpot-Pro}
NUM_GPUS=${NUM_GPUS:-8}
OMNI_WEIGHTS=${OMNI_WEIGHTS:-./external/omniparser/weights}
OUT_DIR=${OUT_DIR:-./outputs/screenspot_pro_${MODEL_TYPE}}
mkdir -p "${OUT_DIR}"

pids=()
shard_paths=()
for ((i = 0; i < NUM_GPUS; i++)); do
    CUDA_VISIBLE_DEVICES=${i} python eval/screenspot_pro.py \
        --benchmark screenspot_pro \
        --backend "${BACKEND}" \
        --model_type "${MODEL_TYPE}" \
        --model_name_or_path "${MODEL_DIR}" \
        --screenspot_imgs "${DATA_ROOT}/images" \
        --screenspot_test "${DATA_ROOT}/annotations" \
        --task all \
        --ablation_variant full \
        --omni_weights "${OMNI_WEIGHTS}" \
        --cluster_vlm_backend reuse \
        --cluster_top_regions 3 \
        --region_selector json_coordinate \
        --num_shards "${NUM_GPUS}" --shard_id "${i}" \
        --log_path "${OUT_DIR}/shard_${i}.json" \
        > "${OUT_DIR}/shard_${i}.log" 2>&1 &
    pids+=($!)
    shard_paths+=("${OUT_DIR}/shard_${i}.json")
done
for p in "${pids[@]}"; do wait "${p}"; done

python scripts/merge_shards.py \
    --shards "${shard_paths[@]}" \
    --out "${OUT_DIR}/pace_${MODEL_TYPE}_screenspot_pro.json"
echo "[done] merged results: ${OUT_DIR}/pace_${MODEL_TYPE}_screenspot_pro.json"
