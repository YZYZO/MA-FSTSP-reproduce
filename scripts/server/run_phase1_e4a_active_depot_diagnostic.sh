#!/usr/bin/env bash
set -euo pipefail

# 一次完成活跃仓库数1--5候选生成、真实审计和成本曲线汇总。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"

RUN_NAME="${1:-261212-phase1-e4a-active-depot-diagnostic}"
DATA_RUN_NAME="${2:-261208-phase1-e2-pilot}"
TARGET_RUN_NAME="${3:-261209-phase1-e2-target-training}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
DATASET_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${DATA_RUN_NAME}/data/validation"
TARGET_RUN_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${TARGET_RUN_NAME}"
SURROGATE_CHECKPOINT="${PROJECT_ROOT}/assets/phase1_e2/proposed_multi_no_sum_seed_261202.pt"

# 固定使用E3a的前10个诊断实例，不根据E3a结果挑选实例。
INSTANCE_START="${PHASE1_E4A_INSTANCE_START:-10}"
INSTANCE_COUNT="${PHASE1_E4A_INSTANCE_COUNT:-10}"
PARALLEL_INSTANCES="${PHASE1_E4A_PARALLEL:-5}"
SOLVER_WORKERS="${PHASE1_E4A_SOLVER_WORKERS:-8}"
TIME_LIMIT="${PHASE1_E4A_TIME_LIMIT:-600}"
MEMORY_MB="${PHASE1_E4A_MEMORY_MB:-10000}"
SOLVER_SEED="${PHASE1_E4A_SOLVER_SEED:-261212}"
PROXY_TOP_SUBSETS="${PHASE1_E4A_PROXY_TOP_SUBSETS:-2}"
LOCAL_ROUNDS="${PHASE1_E4A_LOCAL_ROUNDS:-4}"
NEIGHBORS_PER_ROUND="${PHASE1_E4A_NEIGHBORS:-16}"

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

echo "[E4a配置] 输出=${RUN_ROOT}"
echo "[E4a配置] 实例切片=${INSTANCE_START}..$((INSTANCE_START + INSTANCE_COUNT - 1))"
echo "[E4a配置] 活跃仓库数=1..5，代理前${PROXY_TOP_SUBSETS}子集+道路最佳子集"
echo "[E4a配置] 局部搜索=${LOCAL_ROUNDS}轮×${NEIGHBORS_PER_ROUND}邻域"
echo "[E4a配置] 实例并行=${PARALLEL_INSTANCES}，每组线程=${SOLVER_WORKERS}，时限=${TIME_LIMIT}s"

"${MAIN_PYTHON}" -m unittest tests.test_phase1_e4a_active_depot_diagnostic -v \
    2>&1 | tee "${RUN_ROOT}/logs/unit_tests.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_phase1_e4a_active_depot_diagnostic.py" \
    --dataset-dir "${DATASET_DIR}" \
    --target-run-dir "${TARGET_RUN_DIR}" \
    --surrogate-checkpoint "${SURROGATE_CHECKPOINT}" \
    --output-dir "${RUN_ROOT}" \
    --instance-start "${INSTANCE_START}" \
    --instance-count "${INSTANCE_COUNT}" \
    --proxy-top-subsets "${PROXY_TOP_SUBSETS}" \
    --local-rounds "${LOCAL_ROUNDS}" \
    --neighbors-per-round "${NEIGHBORS_PER_ROUND}" \
    --parallel-instances "${PARALLEL_INSTANCES}" \
    --set-tsp-time-limit "${TIME_LIMIT}" \
    --relative-gap 1e-4 \
    --solver-seed "${SOLVER_SEED}" \
    --solver-workers "${SOLVER_WORKERS}" \
    --solver-memory-mb "${MEMORY_MB}" \
    --resume \
    2>&1 | tee "${RUN_ROOT}/logs/active_depot_diagnostic.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/summarize_phase1_e4a_active_depot_diagnostic.py" \
    --audit-dir "${RUN_ROOT}" \
    --output-dir "${RUN_ROOT}/summary" \
    2>&1 | tee "${RUN_ROOT}/logs/summary.log"

echo "E4a 活跃仓库数诊断完成：${RUN_ROOT}"
echo "摘要：${RUN_ROOT}/summary/README.md"
echo "成本曲线：${RUN_ROOT}/summary/active_depot_cost_curves.csv"
echo "重复执行同一命令会跳过已完成候选。"
