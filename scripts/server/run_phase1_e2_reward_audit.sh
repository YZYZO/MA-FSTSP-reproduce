#!/usr/bin/env bash
set -euo pipefail

# 一次完成 E2 真实奖励审计、排序反转汇总和成本代理硬负样本导出。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"

RUN_NAME="${1:-261210-phase1-e2-reward-audit}"
DATA_RUN_NAME="${2:-261208-phase1-e2-pilot}"
TARGET_RUN_NAME="${3:-261209-phase1-e2-target-training}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
DATASET_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${DATA_RUN_NAME}/data/validation"
TARGET_RUN_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${TARGET_RUN_NAME}"
SURROGATE_CHECKPOINT="${PROJECT_ROOT}/assets/phase1_e2/proposed_multi_no_sum_seed_261202.pt"

# 五个实例并行、每个 Set-TSP 使用八个线程，总计最多约四十个求解线程。
INSTANCE_LIMIT="${PHASE1_E2_AUDIT_INSTANCES:-5}"
PARALLEL_INSTANCES="${PHASE1_E2_AUDIT_PARALLEL:-5}"
SOLVER_WORKERS="${PHASE1_E2_AUDIT_SOLVER_WORKERS:-8}"
TIME_LIMIT="${PHASE1_E2_AUDIT_TIME_LIMIT:-600}"
MEMORY_MB="${PHASE1_E2_AUDIT_MEMORY_MB:-10000}"
SOLVER_SEED="${PHASE1_E2_AUDIT_SOLVER_SEED:-261210}"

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

echo "[奖励审计配置] 输出=${RUN_ROOT}"
echo "[奖励审计配置] 实例=${INSTANCE_LIMIT}，并行=${PARALLEL_INSTANCES}"
echo "[奖励审计配置] 每组时限=${TIME_LIMIT}s，线程=${SOLVER_WORKERS}，内存=${MEMORY_MB}MB"

# 使用本阶段新建测试文件，先验证候选去重、硬负样本格式和排序汇总。
"${MAIN_PYTHON}" -m unittest tests.test_phase1_e2_reward_audit -v \
    2>&1 | tee "${RUN_ROOT}/logs/unit_tests.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_phase1_e2_reward_audit.py" \
    --dataset-dir "${DATASET_DIR}" \
    --target-run-dir "${TARGET_RUN_DIR}" \
    --surrogate-checkpoint "${SURROGATE_CHECKPOINT}" \
    --output-dir "${RUN_ROOT}" \
    --instance-limit "${INSTANCE_LIMIT}" \
    --paper-methods glop ncc \
    --parallel-instances "${PARALLEL_INSTANCES}" \
    --set-tsp-time-limit "${TIME_LIMIT}" \
    --relative-gap 1e-4 \
    --solver-seed "${SOLVER_SEED}" \
    --solver-workers "${SOLVER_WORKERS}" \
    --solver-memory-mb "${MEMORY_MB}" \
    --resume \
    2>&1 | tee "${RUN_ROOT}/logs/reward_audit.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/summarize_phase1_e2_reward_audit.py" \
    --audit-dir "${RUN_ROOT}" \
    --output-dir "${RUN_ROOT}/summary" \
    2>&1 | tee "${RUN_ROOT}/logs/summary.log"

echo "E2 真实奖励审计完成：${RUN_ROOT}"
echo "审计汇总：${RUN_ROOT}/summary/README.md"
echo "硬负样本：${RUN_ROOT}/hard_negative_dataset/"
echo "注意：audit_instance_ids.txt 中的实例进入代理重训后必须从策略验证集排除。"
