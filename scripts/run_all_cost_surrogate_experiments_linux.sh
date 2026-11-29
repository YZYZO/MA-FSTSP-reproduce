#!/usr/bin/env bash
# 一次完成：环境检查、独立测试、统一协议训练/测试数据生成、七方法评价和结果打包。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# 第一个位置参数固定运行身份；中断后使用同一身份重跑即可自动续跑。
RUN_ID="${1:-261129-seven-cost-surrogate-128c}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cpu}"
RUN_TESTS="${RUN_TESTS:-1}"
GENERATE_TRAINING="${GENERATE_TRAINING:-1}"
GENERATE_HELDOUT="${GENERATE_HELDOUT:-1}"
TRAIN_INSTANCES_PER_SIZE="${TRAIN_INSTANCES_PER_SIZE:-50}"
TEST_INSTANCES_PER_SIZE="${TEST_INSTANCES_PER_SIZE:-50}"
SEED="${SEED:-261128}"
TEST_SEED="${TEST_SEED:-$((SEED + 1000000))}"
SOLVER_SEED="${SOLVER_SEED:-261123}"
SOLVER_WORKERS="${SOLVER_WORKERS:-$(nproc)}"
SOLVER_TIME_LIMIT_SECONDS="${SOLVER_TIME_LIMIT_SECONDS:-300}"
# 服务器总内存为 2 TB；默认只允许本流水线单进程使用约 1 TB。
PROCESS_MEMORY_LIMIT_MB="${PROCESS_MEMORY_LIMIT_MB:-1000000}"
GRAPH_PATH="${GRAPH_PATH:-${PROJECT_ROOT}/datasets/nyc_1024.graphml}"
OUTPUT_DIR="${PROJECT_ROOT}/results/${RUN_ID}"
TRAINING_DIR="${OUTPUT_DIR}/training_data"
HELDOUT_DIR="${OUTPUT_DIR}/heldout_data"
HISTORY_DIR="${HISTORY_DIR:-${TRAINING_DIR}}"
BENCHMARK_DIR="${OUTPUT_DIR}/cost_surrogate_benchmark"
LOG_PATH="${OUTPUT_DIR}/run.log"
ARCHIVE_PATH="${PROJECT_ROOT}/results/${RUN_ID}.tar.gz"

mkdir -p "${OUTPUT_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

# RLIMIT_AS 覆盖 Python、OR-Tools、PyTorch 和本进程创建的全部内存映射。
REQUESTED_MEMORY_LIMIT_KB=$((PROCESS_MEMORY_LIMIT_MB * 1024))
CURRENT_MEMORY_LIMIT_KB="$(ulimit -v)"
if [[ "${CURRENT_MEMORY_LIMIT_KB}" == "unlimited" ]]; then
  ulimit -v "${REQUESTED_MEMORY_LIMIT_KB}"
  EFFECTIVE_MEMORY_LIMIT_MB="${PROCESS_MEMORY_LIMIT_MB}"
elif (( CURRENT_MEMORY_LIMIT_KB > REQUESTED_MEMORY_LIMIT_KB )); then
  ulimit -v "${REQUESTED_MEMORY_LIMIT_KB}"
  EFFECTIVE_MEMORY_LIMIT_MB="${PROCESS_MEMORY_LIMIT_MB}"
else
  EFFECTIVE_MEMORY_LIMIT_MB=$((CURRENT_MEMORY_LIMIT_KB / 1024))
fi

echo "[$(date --iso-8601=seconds)] 开始运行 ${RUN_ID}"
echo "Python: ${PYTHON_BIN}"
echo "训练历史: ${HISTORY_DIR}"
echo "输出目录: ${OUTPUT_DIR}"
echo "内存策略: 进程与 CP-SAT 上限均为 ${EFFECTIVE_MEMORY_LIMIT_MB} MB，并记录峰值内存。"
echo "求解协议: ${SOLVER_WORKERS} 个 CP-SAT worker，每仓库组最多 ${SOLVER_TIME_LIMIT_SECONDS} 秒。"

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
    tests.test_cost_surrogate_server_pipeline \
    tests.test_phase2_isolated_diagnostic
fi

if [[ "${GENERATE_TRAINING}" == "1" ]]; then
  "${PYTHON_BIN}" -u scripts/generate_cost_surrogate_dataset.py \
    --output-dir "${TRAINING_DIR}" \
    --graph-path "${GRAPH_PATH}" \
    --customer-sizes 50 100 150 \
    --instances-per-size "${TRAIN_INSTANCES_PER_SIZE}" \
    --seed "${SEED}" \
    --solver-seed "${SOLVER_SEED}" \
    --run-prefix "${RUN_ID}-train" \
    --set-tsp-time-limit "${SOLVER_TIME_LIMIT_SECONDS}" \
    --max-memory-mb "${EFFECTIVE_MEMORY_LIMIT_MB}" \
    --num-search-workers "${SOLVER_WORKERS}" \
    --resume
fi

if ! compgen -G "${HISTORY_DIR}/*-manhattan_1k-50.npz" >/dev/null; then
  echo "训练目录中没有 Manhattan 1K NPZ: ${HISTORY_DIR}" >&2
  echo "若设置 GENERATE_TRAINING=0，请通过 HISTORY_DIR 指向已有训练目录。" >&2
  exit 2
fi

if [[ "${GENERATE_HELDOUT}" == "1" ]]; then
  "${PYTHON_BIN}" -u scripts/generate_cost_surrogate_dataset.py \
    --output-dir "${HELDOUT_DIR}" \
    --graph-path "${GRAPH_PATH}" \
    --customer-sizes 50 100 150 \
    --instances-per-size "${TEST_INSTANCES_PER_SIZE}" \
    --seed "${TEST_SEED}" \
    --solver-seed "${SOLVER_SEED}" \
    --run-prefix "${RUN_ID}-test" \
    --set-tsp-time-limit "${SOLVER_TIME_LIMIT_SECONDS}" \
    --max-memory-mb "${EFFECTIVE_MEMORY_LIMIT_MB}" \
    --num-search-workers "${SOLVER_WORKERS}" \
    --resume
fi

if ! compgen -G "${HELDOUT_DIR}/*-manhattan_1k-50.npz" >/dev/null; then
  echo "缺少外部测试数据: ${HELDOUT_DIR}" >&2
  echo "若设置 GENERATE_HELDOUT=0，请先把完整 heldout_data 放到该目录。" >&2
  exit 2
fi

"${PYTHON_BIN}" -u scripts/run_seven_cost_surrogate_benchmark.py \
  --history-dir "${HISTORY_DIR}" \
  --test-history-dir "${HELDOUT_DIR}" \
  --graph-path "${GRAPH_PATH}" \
  --output-dir "${BENCHMARK_DIR}" \
  --customer-sizes 50 100 150 \
  --minimum-test-instances-per-size "${TEST_INSTANCES_PER_SIZE}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  --process-memory-limit-mb "${EFFECTIVE_MEMORY_LIMIT_MB}" \
  --resume

tar -czf "${ARCHIVE_PATH}" -C "${PROJECT_ROOT}/results" "${RUN_ID}"

echo "[$(date --iso-8601=seconds)] 全部完成"
echo "结果目录: ${OUTPUT_DIR}"
echo "打包文件: ${ARCHIVE_PATH}"
echo "下载后建议放到本地 results/服务器运行结果下载/${RUN_ID}/"
