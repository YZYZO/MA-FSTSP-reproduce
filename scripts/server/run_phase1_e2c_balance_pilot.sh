#!/usr/bin/env bash
set -euo pipefail

# 一次完成 E2c 平衡约束候选生成、真实 Phase 2+3 审计与结果汇总。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"

RUN_NAME="${1:-261211-phase1-e2c-balance-pilot}"
DATA_RUN_NAME="${2:-261208-phase1-e2-pilot}"
TARGET_RUN_NAME="${3:-261209-phase1-e2-target-training}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
DATASET_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${DATA_RUN_NAME}/data/validation"
TARGET_RUN_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${TARGET_RUN_NAME}"
SURROGATE_CHECKPOINT="${PROJECT_ROOT}/assets/phase1_e2/proposed_multi_no_sum_seed_261202.pt"

# 前五个验证实例已用于 E2b；本轮固定使用 i0005--i0009，防止验证泄漏。
INSTANCE_START="${PHASE1_E2C_INSTANCE_START:-5}"
INSTANCE_COUNT="${PHASE1_E2C_INSTANCE_COUNT:-5}"
PARALLEL_INSTANCES="${PHASE1_E2C_PARALLEL:-5}"
SOLVER_WORKERS="${PHASE1_E2C_SOLVER_WORKERS:-8}"
TIME_LIMIT="${PHASE1_E2C_TIME_LIMIT:-600}"
MEMORY_MB="${PHASE1_E2C_MEMORY_MB:-10000}"
SOLVER_SEED="${PHASE1_E2C_SOLVER_SEED:-261211}"
BALANCE_TOLERANCE="${PHASE1_E2C_BALANCE_TOLERANCE:-0.5}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/summary"

if [[ ! -x "${MAIN_PYTHON}" ]]; then
    echo "找不到主环境 Python：${MAIN_PYTHON}" >&2
    exit 2
fi
if ! compgen -G "${DATASET_DIR}/instances/*.npz" >/dev/null; then
    echo "找不到 E2 验证数据：${DATASET_DIR}" >&2
    exit 2
fi
if [[ ! -s "${TARGET_RUN_DIR}/summary/experiment_report.json" ]]; then
    echo "找不到完整 E2 目标训练结果：${TARGET_RUN_DIR}" >&2
    exit 2
fi
if [[ ! -s "${SURROGATE_CHECKPOINT}" ]]; then
    echo "找不到冻结成本代理：${SURROGATE_CHECKPOINT}" >&2
    exit 2
fi

echo "[E2c配置] 输出=${RUN_ROOT}"
echo "[E2c配置] 验证切片=${INSTANCE_START}..$((INSTANCE_START + INSTANCE_COUNT - 1))"
echo "[E2c配置] 平衡偏差=±${BALANCE_TOLERANCE}，并行实例=${PARALLEL_INSTANCES}"
echo "[E2c配置] 每组时限=${TIME_LIMIT}s，线程=${SOLVER_WORKERS}，内存=${MEMORY_MB}MB"

# 使用本阶段独立测试文件，先验证边界、最小费用流和汇总口径。
"${MAIN_PYTHON}" -m unittest tests.test_phase1_e2c_balance_pilot -v \
    2>&1 | tee "${RUN_ROOT}/logs/unit_tests.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_phase1_e2c_balance_pilot.py" \
    --dataset-dir "${DATASET_DIR}" \
    --target-run-dir "${TARGET_RUN_DIR}" \
    --surrogate-checkpoint "${SURROGATE_CHECKPOINT}" \
    --output-dir "${RUN_ROOT}" \
    --instance-start "${INSTANCE_START}" \
    --instance-count "${INSTANCE_COUNT}" \
    --balance-tolerance "${BALANCE_TOLERANCE}" \
    --parallel-instances "${PARALLEL_INSTANCES}" \
    --set-tsp-time-limit "${TIME_LIMIT}" \
    --relative-gap 1e-4 \
    --solver-seed "${SOLVER_SEED}" \
    --solver-workers "${SOLVER_WORKERS}" \
    --solver-memory-mb "${MEMORY_MB}" \
    --resume \
    2>&1 | tee "${RUN_ROOT}/logs/balance_pilot.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/summarize_phase1_e2c_balance_pilot.py" \
    --audit-dir "${RUN_ROOT}" \
    --output-dir "${RUN_ROOT}/summary" \
    2>&1 | tee "${RUN_ROOT}/logs/summary.log"

echo "E2c 平衡约束试验完成：${RUN_ROOT}"
echo "摘要：${RUN_ROOT}/summary/README.md"
echo "逐算法结果：${RUN_ROOT}/summary/balance_pilot_sources.csv"
echo "注意：本轮十种方法只经过共同投影，没有进行约束感知重训练。"
