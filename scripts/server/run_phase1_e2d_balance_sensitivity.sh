#!/usr/bin/env bash
set -euo pipefail

# 一次完成 3--17 放宽边界真实审计，并与既有 5--15 结果做配对汇总。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"

RUN_NAME="${1:-261212-phase1-e2d-balance-sensitivity}"
STRICT_RUN_NAME="${2:-261211-phase1-e2c-balance-pilot}"
DATA_RUN_NAME="${3:-261208-phase1-e2-pilot}"
TARGET_RUN_NAME="${4:-261209-phase1-e2-target-training}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
RELAXED_ROOT="${RUN_ROOT}/relaxed_3_17"
STRICT_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${STRICT_RUN_NAME}"
DATASET_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${DATA_RUN_NAME}/data/validation"
TARGET_RUN_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${TARGET_RUN_NAME}"
SURROGATE_CHECKPOINT="${PROJECT_ROOT}/assets/phase1_e2/proposed_multi_no_sum_seed_261202.pt"

# tolerance=0.7 在 5 仓、50 客户时对应每仓 3--17 人。
BALANCE_TOLERANCE="${PHASE1_E2D_BALANCE_TOLERANCE:-0.7}"
PARALLEL_INSTANCES="${PHASE1_E2D_PARALLEL:-5}"
SOLVER_WORKERS="${PHASE1_E2D_SOLVER_WORKERS:-8}"
TIME_LIMIT="${PHASE1_E2D_TIME_LIMIT:-600}"
MEMORY_MB="${PHASE1_E2D_MEMORY_MB:-10000}"
SOLVER_SEED="${PHASE1_E2D_SOLVER_SEED:-261212}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/summary" "${RELAXED_ROOT}"

if [[ ! -x "${MAIN_PYTHON}" ]]; then
    echo "找不到主环境 Python：${MAIN_PYTHON}" >&2
    exit 2
fi
if [[ ! -s "${STRICT_ROOT}/balance_pilot_manifest.json" ]]; then
    echo "找不到既有 5--15 结果：${STRICT_ROOT}" >&2
    exit 2
fi
if ! compgen -G "${STRICT_ROOT}/instances/*.json" >/dev/null; then
    echo "5--15 实例报告不完整：${STRICT_ROOT}/instances" >&2
    exit 2
fi
if ! compgen -G "${DATASET_DIR}/instances/*.npz" >/dev/null; then
    echo "找不到 E2 验证数据：${DATASET_DIR}" >&2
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

echo "[E2d配置] 输出=${RUN_ROOT}"
echo "[E2d配置] 严格协议=${STRICT_ROOT}"
echo "[E2d配置] 放宽协议=3--17，代表方法=NCC/GLOP"
echo "[E2d配置] 每组时限=${TIME_LIMIT}s，实例并行=${PARALLEL_INSTANCES}，每组线程=${SOLVER_WORKERS}"

# 本阶段使用独立测试，验证协议边界、代表候选过滤和配对汇总口径。
"${MAIN_PYTHON}" -m unittest tests.test_phase1_e2d_balance_sensitivity -v \
    2>&1 | tee "${RUN_ROOT}/logs/unit_tests.log"

# Original-MST 已在严格协议中精确求解，本轮省略以节约真实求解时间。
"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_phase1_e2c_balance_pilot.py" \
    --dataset-dir "${DATASET_DIR}" \
    --target-run-dir "${TARGET_RUN_DIR}" \
    --surrogate-checkpoint "${SURROGATE_CHECKPOINT}" \
    --output-dir "${RELAXED_ROOT}" \
    --stage-name E2d-relaxed-balance-audit \
    --instance-start 5 \
    --instance-count 5 \
    --balance-tolerance "${BALANCE_TOLERANCE}" \
    --methods ncc glop \
    --omit-original-mst \
    --parallel-instances "${PARALLEL_INSTANCES}" \
    --set-tsp-time-limit "${TIME_LIMIT}" \
    --relative-gap 1e-4 \
    --solver-seed "${SOLVER_SEED}" \
    --solver-workers "${SOLVER_WORKERS}" \
    --solver-memory-mb "${MEMORY_MB}" \
    --resume \
    2>&1 | tee "${RUN_ROOT}/logs/relaxed_3_17.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/summarize_phase1_e2d_balance_sensitivity.py" \
    --strict-audit-dir "${STRICT_ROOT}" \
    --relaxed-audit-dir "${RELAXED_ROOT}" \
    --output-dir "${RUN_ROOT}/summary" \
    2>&1 | tee "${RUN_ROOT}/logs/summary.log"

echo "E2d 平衡边界敏感性试验完成：${RUN_ROOT}"
echo "摘要：${RUN_ROOT}/summary/README.md"
echo "配对明细：${RUN_ROOT}/summary/balance_sensitivity_instances.csv"
echo "重复执行同一命令会按候选续跑 3--17 审计。"
