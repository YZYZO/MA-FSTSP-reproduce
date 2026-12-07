#!/usr/bin/env bash
set -euo pipefail

# 一次完成 E1：资源预检、五实例生成、两次推理和可复现性验证。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"
RUN_NAME="${1:-261206-phase1-e1-smoke}"
GPU_LIST="${2:-0}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
DATASET_DIR="${RUN_ROOT}/dataset"
RUNNABLE_FILE="${RUN_ROOT}/runnable_methods.txt"

# 只向论文子进程暴露用户指定显卡；各环境内部统一使用本地 cuda:0。
export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export PYTHONUNBUFFERED=1

# 先创建结果父目录，确保资源下载阶段的日志可以立即写入。
mkdir -p "$(dirname "${RUN_ROOT}")"
bash "${SCRIPT_DIR}/prepare_phase1_e1_assets.sh" \
    2>&1 | tee "${RUN_ROOT}.asset_setup.log"

mkdir -p "${RUN_ROOT}"
"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/preflight_phase1_e1.py" \
    --dev-root "${DEV_ROOT}" \
    --conda-root "${CONDA_ROOT}" \
    --output "${RUN_ROOT}/preflight.json" \
    --runnable-file "${RUNNABLE_FILE}"

if [[ -s "${RUN_ROOT}/preflight.json" ]] && \
   "${MAIN_PYTHON}" -c \
       'import json,sys; d=json.load(open(sys.argv[1], encoding="utf-8")); raise SystemExit(0 if d["missing_asset_methods"] else 1)' \
       "${RUN_ROOT}/preflight.json"; then
    echo "E1 仍有可运行方法缺少权重，请查看 ${RUN_ROOT}/preflight.json" >&2
    exit 2
fi

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/build_phase1_partition_benchmark.py" \
    --output-dir "${DATASET_DIR}" \
    --run-name "${RUN_NAME}" \
    --customer-sizes 50 \
    --instances-per-size 5 \
    --depot-count 5 \
    --seed 261206 \
    --resume

read -r -a METHODS < "${RUNNABLE_FILE}"
for REPEAT in first second; do
    "${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_phase1_partition_adapters.py" \
        --dataset-dir "${DATASET_DIR}" \
        --output-dir "${RUN_ROOT}/${REPEAT}" \
        --dev-root "${DEV_ROOT}" \
        --conda-root "${CONDA_ROOT}" \
        --methods "${METHODS[@]}" \
        --seed 261206 \
        --resume
done

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/validate_phase1_e1_smoke.py" \
    --dataset-dir "${DATASET_DIR}" \
    --first-run "${RUN_ROOT}/first" \
    --second-run "${RUN_ROOT}/second" \
    --methods-file "${RUNNABLE_FILE}" \
    --output "${RUN_ROOT}/e1_validation.json"

echo "E1 结果目录：${RUN_ROOT}"
