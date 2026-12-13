#!/usr/bin/env bash
set -euo pipefail

# 一次完成E4a修正汇总和E4b等额仓库激活确认实验。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"

RUN_NAME="${1:-261213-phase1-e4b-active-depot-confirmation}"
DATA_RUN_NAME="${2:-261208-phase1-e2-pilot}"
TARGET_RUN_NAME="${3:-261209-phase1-e2-target-training}"
E4A_RUN_NAME="${4:-261212-phase1-e4a-active-depot-diagnostic}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
E4A_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${E4A_RUN_NAME}"
DATASET_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${DATA_RUN_NAME}/data/validation"
TARGET_RUN_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${TARGET_RUN_NAME}"
SURROGATE_CHECKPOINT="${PROJECT_ROOT}/assets/phase1_e2/proposed_multi_no_sum_seed_261202.pt"

# E4b固定使用E4a之后的20个实例，每个k含MST在内恰好评价5个唯一划分。
INSTANCE_START="${PHASE1_E4B_INSTANCE_START:-20}"
INSTANCE_COUNT="${PHASE1_E4B_INSTANCE_COUNT:-20}"
CANDIDATE_BUDGET="${PHASE1_E4B_CANDIDATES_PER_K:-5}"
SEARCH_RESTARTS="${PHASE1_E4B_SEARCH_RESTARTS:-4}"
LOCAL_ROUNDS="${PHASE1_E4B_LOCAL_ROUNDS:-4}"
NEIGHBORS_PER_ROUND="${PHASE1_E4B_NEIGHBORS:-16}"
PARALLEL_INSTANCES="${PHASE1_E4B_PARALLEL:-5}"
SOLVER_WORKERS="${PHASE1_E4B_SOLVER_WORKERS:-8}"
TIME_LIMIT="${PHASE1_E4B_TIME_LIMIT:-600}"
MEMORY_MB="${PHASE1_E4B_MEMORY_MB:-10000}"
SOLVER_SEED="${PHASE1_E4B_SOLVER_SEED:-261213}"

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

echo "[E4b配置] 输出=${RUN_ROOT}"
echo "[E4b配置] 实例切片=${INSTANCE_START}..$((INSTANCE_START + INSTANCE_COUNT - 1))"
echo "[E4b配置] 每个k候选=${CANDIDATE_BUDGET}，MST计入其实际k预算"
echo "[E4b配置] 实例并行=${PARALLEL_INSTANCES}，每组线程=${SOLVER_WORKERS}，时限=${TIME_LIMIT}s"

"${MAIN_PYTHON}" -m unittest \
    tests.test_phase1_e4b_active_depot_confirmation -v \
    2>&1 | tee "${RUN_ROOT}/logs/unit_tests.log"

# 如果服务器保留E4a原始结果，先生成不覆盖原报告的修正版汇总。
if [[ -s "${E4A_ROOT}/active_depot_manifest.json" ]]; then
    "${MAIN_PYTHON}" \
        "${PROJECT_ROOT}/scripts/summarize_phase1_e4a_active_depot_diagnostic.py" \
        --audit-dir "${E4A_ROOT}" \
        --output-dir "${E4A_ROOT}/summary_corrected" \
        2>&1 | tee "${RUN_ROOT}/logs/e4a_corrected_summary.log"
else
    echo "[提示] 服务器没有E4a目录，跳过修正汇总；不影响E4b运行。"
fi

"${MAIN_PYTHON}" \
    "${PROJECT_ROOT}/scripts/run_phase1_e4b_active_depot_confirmation.py" \
    --dataset-dir "${DATASET_DIR}" \
    --target-run-dir "${TARGET_RUN_DIR}" \
    --surrogate-checkpoint "${SURROGATE_CHECKPOINT}" \
    --output-dir "${RUN_ROOT}" \
    --instance-start "${INSTANCE_START}" \
    --instance-count "${INSTANCE_COUNT}" \
    --candidate-budget-per-k "${CANDIDATE_BUDGET}" \
    --search-restarts "${SEARCH_RESTARTS}" \
    --local-rounds "${LOCAL_ROUNDS}" \
    --neighbors-per-round "${NEIGHBORS_PER_ROUND}" \
    --parallel-instances "${PARALLEL_INSTANCES}" \
    --set-tsp-time-limit "${TIME_LIMIT}" \
    --relative-gap 1e-4 \
    --solver-seed "${SOLVER_SEED}" \
    --solver-workers "${SOLVER_WORKERS}" \
    --solver-memory-mb "${MEMORY_MB}" \
    --resume \
    2>&1 | tee "${RUN_ROOT}/logs/active_depot_confirmation.log"

"${MAIN_PYTHON}" \
    "${PROJECT_ROOT}/scripts/summarize_phase1_e4a_active_depot_diagnostic.py" \
    --audit-dir "${RUN_ROOT}" \
    --output-dir "${RUN_ROOT}/summary" \
    2>&1 | tee "${RUN_ROOT}/logs/summary.log"

echo "E4b等额仓库激活确认完成：${RUN_ROOT}"
echo "摘要：${RUN_ROOT}/summary/README.md"
echo "成本曲线：${RUN_ROOT}/summary/active_depot_cost_curves.csv"
echo "重复执行同一命令会跳过已完成候选。"
