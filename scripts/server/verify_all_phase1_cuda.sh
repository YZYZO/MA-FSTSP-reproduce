#!/usr/bin/env bash
set -euo pipefail

# 在一张用户指定的空闲 GPU 上依次验证十套论文环境，不启动训练。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
CONDA_EXE_PATH="${CONDA_EXE:-${CONDA_ROOT}/bin/conda}"
GPU_ID="${1:-0}"

# 方法、环境和仓库采用相同下标，便于逐项输出失败位置。
METHODS=(deepmdv filmmed glop hlgp md_mta ncc dpn udc parco rrnco)
ENVIRONMENTS=(DeepMDV filmmed glop hlgp_env md_mta ncc dpn-minmaxvrp udc parco real-routing-nco)
REPOSITORIES=(DeepMDV FiLMMeD GLOP hlgp_cvrp MD_MTA NCC NCO_code NCO_code parco real-routing-nco)


# 功能：构造指定 Conda 环境的原生库搜索路径。
# 输入：环境名；输出：环境 lib、PyTorch lib 和拆分式 NVIDIA wheel 的 lib 目录。
environment_library_path() {
    local environment_name="$1"
    local environment_prefix="${CONDA_ROOT}/envs/${environment_name}"
    local candidate
    local paths=("${environment_prefix}/lib")

    for candidate in \
        "${environment_prefix}"/lib/python*/site-packages/torch/lib \
        "${environment_prefix}"/lib/python*/site-packages/nvidia/*/lib; do
        if [[ -d "${candidate}" ]]; then
            paths+=("${candidate}")
        fi
    done
    local IFS=:
    printf '%s\n' "${paths[*]}"
}


# 功能：在指定环境执行真实 CUDA 小矩阵运算。
# 输入：方法、Conda 环境和仓库目录名。
# 输出：检查器 JSON，失败时保留对应方法名。
# 逻辑：CUDA_VISIBLE_DEVICES 将物理卡映射为环境内的 cuda:0，避免论文代码抢占其他卡。
verify_one() {
    local method_key="$1"
    local environment_name="$2"
    local repository_name="$3"
    local library_path
    library_path="$(environment_library_path "${environment_name}")"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" \
    LD_LIBRARY_PATH="${library_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
        "${CONDA_EXE_PATH}" run --no-capture-output \
        --name "${environment_name}" \
        python "${SCRIPT_DIR}/verify_phase1_environment.py" \
        --method "${method_key}" \
        --repository "${DEV_ROOT}/${repository_name}" \
        --cuda-smoke
}


failures=()
for index in "${!METHODS[@]}"; do
    method_key="${METHODS[${index}]}"
    echo "[开始] ${method_key}，物理 GPU=${GPU_ID}"
    if verify_one \
        "${method_key}" \
        "${ENVIRONMENTS[${index}]}" \
        "${REPOSITORIES[${index}]}"; then
        echo "[完成] ${method_key}"
    else
        failures+=("${method_key}")
        echo "[失败] ${method_key}" >&2
    fi
done

if [[ "${#failures[@]}" -gt 0 ]]; then
    echo "CUDA 实算失败方法：${failures[*]}" >&2
    exit 1
fi

echo "十套论文环境均已通过 CUDA 实算。"
