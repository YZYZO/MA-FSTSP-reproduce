#!/usr/bin/env bash
set -euo pipefail

# 一次完成 E2 首轮：准备 50 客户训练/验证数据，并校准一个实例的真实 Phase 2+3 奖励耗时。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"
RUN_NAME="${1:-261208-phase1-e2-pilot}"
E1_RUN_NAME="${2:-261207-phase1-e1-smoke}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
E1_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${E1_RUN_NAME}"

export PYTHONUNBUFFERED=1
mkdir -p "${RUN_ROOT}"

if [[ ! -s "${E1_ROOT}/e1_validation.json" || ! -s "${E1_ROOT}/runnable_methods.txt" ]]; then
    echo "找不到完整 E1 结果：${E1_ROOT}" >&2
    exit 2
fi

# 只有 E1 总体验证通过才继续，避免在非法或不可复现划分上消耗真实求解时间。
"${MAIN_PYTHON}" -c \
    'import json,sys; d=json.load(open(sys.argv[1], encoding="utf-8")); raise SystemExit(0 if all(x["pass"] for x in d["method_summary"].values()) else 1)' \
    "${E1_ROOT}/e1_validation.json"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/prepare_phase1_e2_data.py" \
    --output-dir "${RUN_ROOT}/data" \
    --customer-sizes 50 \
    --train-instances-per-size 200 \
    --validation-instances-per-size 50 \
    --depot-count 5 \
    --seed 261208 \
    --resume \
    2>&1 | tee "${RUN_ROOT}/data_preparation.log"

# 先算通常较均衡的方法，极端单仓划分放在最后；顺序只影响完成先后，不改变评价值。
read -r -a E1_METHODS < "${E1_ROOT}/runnable_methods.txt"
PREFERRED_ORDER=(ncc glop hlgp parco rrnco filmmed deepmdv)
PILOT_METHODS=()
for candidate in "${PREFERRED_ORDER[@]}"; do
    for available in "${E1_METHODS[@]}"; do
        if [[ "${candidate}" == "${available}" ]]; then
            PILOT_METHODS+=("${candidate}")
        fi
    done
done

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/evaluate_phase1_partition_predictions.py" \
    --dataset-dir "${E1_ROOT}/dataset" \
    --prediction-dir "${E1_ROOT}/first" \
    --output-dir "${RUN_ROOT}/exact_reward_pilot" \
    --methods "${PILOT_METHODS[@]}" \
    --instance-limit 1 \
    --set-tsp-time-limit 600 \
    --relative-gap 1e-4 \
    --solver-seed 261208 \
    --solver-workers 8 \
    --solver-memory-mb 10000 \
    --resume \
    2>&1 | tee "${RUN_ROOT}/exact_reward_pilot.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/summarize_phase1_e2_exact_pilot.py" \
    --evaluation-dir "${RUN_ROOT}/exact_reward_pilot" \
    --output-json "${RUN_ROOT}/e2_exact_pilot_summary.json" \
    --output-csv "${RUN_ROOT}/e2_exact_pilot_summary.csv"

echo "E2 首轮完成：${RUN_ROOT}"
echo "下一步依据 exact_reward_pilot.log 的真实耗时，确定十种方法训练时的真实奖励采样预算。"
