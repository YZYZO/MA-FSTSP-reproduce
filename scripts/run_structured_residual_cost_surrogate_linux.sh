#!/usr/bin/env bash
# 一次完成：多分区真实标签、七方法新基准、E5-E7 残差模型实验和结果打包。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

RUN_ID="${1:-261202-structured-residual-cost-surrogate}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cpu}"
RUN_TESTS="${RUN_TESTS:-1}"
GENERATE_TRAINING="${GENERATE_TRAINING:-1}"
GENERATE_HELDOUT="${GENERATE_HELDOUT:-1}"
TRAIN_INSTANCES_PER_SIZE="${TRAIN_INSTANCES_PER_SIZE:-50}"
TEST_INSTANCES_PER_SIZE="${TEST_INSTANCES_PER_SIZE:-50}"
SEED="${SEED:-261202}"
TEST_SEED="${TEST_SEED:-$((SEED + 1000000))}"
SOLVER_SEED="${SOLVER_SEED:-261123}"
SOLVER_TIME_LIMIT_SECONDS="${SOLVER_TIME_LIMIT_SECONDS:-300}"
PROCESS_MEMORY_LIMIT_MB="${PROCESS_MEMORY_LIMIT_MB:-1000000}"
PARALLEL_INSTANCES="${PARALLEL_INSTANCES:-16}"
VISIBLE_CPUS="$(nproc)"
DEFAULT_WORKERS_PER_JOB=$((VISIBLE_CPUS / PARALLEL_INSTANCES))
if (( DEFAULT_WORKERS_PER_JOB < 1 )); then
  DEFAULT_WORKERS_PER_JOB=1
fi
SOLVER_WORKERS_PER_JOB="${SOLVER_WORKERS_PER_JOB:-${DEFAULT_WORKERS_PER_JOB}}"
MEMORY_PER_JOB_MB=$((PROCESS_MEMORY_LIMIT_MB / PARALLEL_INSTANCES))
PARTITION_STRATEGIES="${PARTITION_STRATEGIES:-mst nearest balanced perturb random_balanced}"
read -r -a PARTITION_STRATEGY_ARGS <<< "${PARTITION_STRATEGIES}"
GRAPH_PATH="${GRAPH_PATH:-${PROJECT_ROOT}/datasets/nyc_1024.graphml}"

OUTPUT_DIR="${PROJECT_ROOT}/results/${RUN_ID}"
TRAINING_DIR="${OUTPUT_DIR}/multi_partition_training_data"
HELDOUT_DIR="${OUTPUT_DIR}/multi_partition_heldout_data"
SEVEN_DIR="${OUTPUT_DIR}/seven_method_multi_partition_benchmark"
RESIDUAL_DIR="${OUTPUT_DIR}/structured_residual_experiments"
LOG_PATH="${OUTPUT_DIR}/run.log"
ARCHIVE_PATH="${PROJECT_ROOT}/results/${RUN_ID}.tar.gz"

mkdir -p "${OUTPUT_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

# 父进程保留约 1 TB 地址空间上限；每个真实求解子进程还有更严格的独立上限。
REQUESTED_MEMORY_LIMIT_KB=$((PROCESS_MEMORY_LIMIT_MB * 1024))
CURRENT_MEMORY_LIMIT_KB="$(ulimit -v)"
if [[ "${CURRENT_MEMORY_LIMIT_KB}" == "unlimited" ]]; then
  ulimit -v "${REQUESTED_MEMORY_LIMIT_KB}"
elif (( CURRENT_MEMORY_LIMIT_KB > REQUESTED_MEMORY_LIMIT_KB )); then
  ulimit -v "${REQUESTED_MEMORY_LIMIT_KB}"
fi

echo "[$(date --iso-8601=seconds)] 开始 ${RUN_ID}"
echo "并行协议: ${PARALLEL_INSTANCES} 个实例进程 × ${SOLVER_WORKERS_PER_JOB} 个 CP-SAT worker"
echo "内存协议: 总上限 ${PROCESS_MEMORY_LIMIT_MB} MB，每实例进程 ${MEMORY_PER_JOB_MB} MB"
echo "分区策略: ${PARTITION_STRATEGIES}"

if [[ ! -f "${GRAPH_PATH}" ]]; then
  echo "缺少路网文件: ${GRAPH_PATH}" >&2
  exit 2
fi

"${PYTHON_BIN}" - <<'PY'
import joblib
import networkx
import numpy
import ortools
import scipy
import sklearn
import torch

print('核心依赖检查通过')
print('torch =', torch.__version__)
print('cuda_available =', torch.cuda.is_available())
PY

if [[ "${RUN_TESTS}" == "1" ]]; then
  "${PYTHON_BIN}" -m unittest \
    tests.test_multi_partition_cost_surrogate_dataset \
    tests.test_residual_cost_surrogate \
    tests.test_cost_surrogate_server_pipeline \
    tests.test_aligned_cost_surrogate
fi

if [[ "${GENERATE_TRAINING}" == "1" ]]; then
  "${PYTHON_BIN}" -u scripts/generate_multi_partition_cost_surrogate_dataset.py \
    --output-dir "${TRAINING_DIR}" \
    --graph-path "${GRAPH_PATH}" \
    --customer-sizes 50 100 150 \
    --instances-per-size "${TRAIN_INSTANCES_PER_SIZE}" \
    --seed "${SEED}" \
    --solver-seed "${SOLVER_SEED}" \
    --run-prefix "${RUN_ID}-train" \
    --partition-strategies "${PARTITION_STRATEGY_ARGS[@]}" \
    --parallel-instances "${PARALLEL_INSTANCES}" \
    --num-search-workers "${SOLVER_WORKERS_PER_JOB}" \
    --max-memory-mb-per-process "${MEMORY_PER_JOB_MB}" \
    --set-tsp-time-limit "${SOLVER_TIME_LIMIT_SECONDS}" \
    --resume
fi

if [[ "${GENERATE_HELDOUT}" == "1" ]]; then
  "${PYTHON_BIN}" -u scripts/generate_multi_partition_cost_surrogate_dataset.py \
    --output-dir "${HELDOUT_DIR}" \
    --graph-path "${GRAPH_PATH}" \
    --customer-sizes 50 100 150 \
    --instances-per-size "${TEST_INSTANCES_PER_SIZE}" \
    --seed "${TEST_SEED}" \
    --solver-seed "${SOLVER_SEED}" \
    --run-prefix "${RUN_ID}-test" \
    --partition-strategies "${PARTITION_STRATEGY_ARGS[@]}" \
    --parallel-instances "${PARALLEL_INSTANCES}" \
    --num-search-workers "${SOLVER_WORKERS_PER_JOB}" \
    --max-memory-mb-per-process "${MEMORY_PER_JOB_MB}" \
    --set-tsp-time-limit "${SOLVER_TIME_LIMIT_SECONDS}" \
    --resume
fi

if ! compgen -G "${TRAINING_DIR}/*-manhattan_1k-50.npz" >/dev/null; then
  echo "训练目录缺少多分区 NPZ: ${TRAINING_DIR}" >&2
  exit 2
fi
if ! compgen -G "${HELDOUT_DIR}/*-manhattan_1k-50.npz" >/dev/null; then
  echo "测试目录缺少多分区 NPZ: ${HELDOUT_DIR}" >&2
  exit 2
fi

"${PYTHON_BIN}" -u scripts/run_seven_cost_surrogate_benchmark.py \
  --history-dir "${TRAINING_DIR}" \
  --test-history-dir "${HELDOUT_DIR}" \
  --graph-path "${GRAPH_PATH}" \
  --output-dir "${SEVEN_DIR}" \
  --customer-sizes 50 100 150 \
  --minimum-test-instances-per-size "${TEST_INSTANCES_PER_SIZE}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  --process-memory-limit-mb "${PROCESS_MEMORY_LIMIT_MB}" \
  --resume

"${PYTHON_BIN}" -u scripts/run_residual_cost_surrogate_experiments.py \
  --history-dir "${TRAINING_DIR}" \
  --test-history-dir "${HELDOUT_DIR}" \
  --graph-path "${GRAPH_PATH}" \
  --output-dir "${RESIDUAL_DIR}" \
  --stage all \
  --pilot-seed "${SEED}" \
  --device "${DEVICE}" \
  --torch-threads "${SOLVER_WORKERS_PER_JOB}" \
  --resume

tar -czf "${ARCHIVE_PATH}" -C "${PROJECT_ROOT}/results" "${RUN_ID}"

echo "[$(date --iso-8601=seconds)] 全部完成"
echo "结果目录: ${OUTPUT_DIR}"
echo "下载文件: ${ARCHIVE_PATH}"
