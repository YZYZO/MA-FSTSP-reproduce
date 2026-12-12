#!/usr/bin/env bash
set -euo pipefail

# 一次完成原始无平衡约束下的 E3a 单种子真实诊断与统计汇总。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"

RUN_NAME="${1:-261212-phase1-e3a-unconstrained-diagnostic}"
DATA_RUN_NAME="${2:-261208-phase1-e2-pilot}"
TARGET_RUN_NAME="${3:-261209-phase1-e2-target-training}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
DATASET_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${DATA_RUN_NAME}/data/validation"
TARGET_RUN_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${TARGET_RUN_NAME}"
SURROGATE_CHECKPOINT="${PROJECT_ROOT}/assets/phase1_e2/proposed_multi_no_sum_seed_261202.pt"

# i0000--i0009 已用于真实奖励和平衡协议校准；E3a 只使用 i0010--i0049。
INSTANCE_START="${PHASE1_E3A_INSTANCE_START:-10}"
INSTANCE_COUNT="${PHASE1_E3A_INSTANCE_COUNT:-40}"
PARALLEL_INSTANCES="${PHASE1_E3A_PARALLEL:-8}"
SOLVER_WORKERS="${PHASE1_E3A_SOLVER_WORKERS:-8}"
TIME_LIMIT="${PHASE1_E3A_TIME_LIMIT:-600}"
MEMORY_MB="${PHASE1_E3A_MEMORY_MB:-10000}"
SOLVER_SEED="${PHASE1_E3A_SOLVER_SEED:-261212}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/summary"

if [[ ! -x "${MAIN_PYTHON}" ]]; then
    echo "找不到主环境 Python：${MAIN_PYTHON}" >&2
    exit 2
fi
if ! compgen -G "${DATASET_DIR}/instances/*.npz" >/dev/null; then
    echo "找不到 E2 策略验证数据：${DATASET_DIR}" >&2
    exit 2
fi
if [[ ! -s "${TARGET_RUN_DIR}/summary/experiment_report.json" ]]; then
    echo "找不到 E2 目标训练结果：${TARGET_RUN_DIR}" >&2
    exit 2
fi
if [[ ! -s "${SURROGATE_CHECKPOINT}" ]]; then
    echo "找不到冻结成本代理：${SURROGATE_CHECKPOINT}" >&2
    exit 2
fi

echo "[E3a配置] 输出=${RUN_ROOT}"
echo "[E3a配置] 实例切片=${INSTANCE_START}..$((INSTANCE_START + INSTANCE_COUNT - 1))"
echo "[E3a配置] 无客户数平衡、单训练种子、十种结构+MST+最近仓库"
echo "[E3a配置] 实例并行=${PARALLEL_INSTANCES}，每组线程=${SOLVER_WORKERS}，时限=${TIME_LIMIT}s"

# 使用本阶段独立测试，先验证来源去重和诊断统计口径。
"${MAIN_PYTHON}" -m unittest tests.test_phase1_e3a_unconstrained_diagnostic -v \
    2>&1 | tee "${RUN_ROOT}/logs/unit_tests.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_phase1_e3a_unconstrained_diagnostic.py" \
    --dataset-dir "${DATASET_DIR}" \
    --target-run-dir "${TARGET_RUN_DIR}" \
    --surrogate-checkpoint "${SURROGATE_CHECKPOINT}" \
    --output-dir "${RUN_ROOT}" \
    --instance-start "${INSTANCE_START}" \
    --instance-count "${INSTANCE_COUNT}" \
    --parallel-instances "${PARALLEL_INSTANCES}" \
    --set-tsp-time-limit "${TIME_LIMIT}" \
    --relative-gap 1e-4 \
    --solver-seed "${SOLVER_SEED}" \
    --solver-workers "${SOLVER_WORKERS}" \
    --solver-memory-mb "${MEMORY_MB}" \
    --resume \
    2>&1 | tee "${RUN_ROOT}/logs/exact_diagnostic.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/summarize_phase1_e3a_unconstrained_diagnostic.py" \
    --audit-dir "${RUN_ROOT}" \
    --output-dir "${RUN_ROOT}/summary" \
    --bootstrap-samples 5000 \
    --bootstrap-seed 261212 \
    2>&1 | tee "${RUN_ROOT}/logs/summary.log"

echo "E3a 无约束诊断完成：${RUN_ROOT}"
echo "摘要：${RUN_ROOT}/summary/README.md"
echo "逐来源统计：${RUN_ROOT}/summary/e3a_diagnostic_source_summary.csv"
echo "重复执行同一命令会跳过已完成候选，并恢复实例内仓库组缓存。"
