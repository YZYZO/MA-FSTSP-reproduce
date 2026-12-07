#!/usr/bin/env bash
set -euo pipefail

# 下载或补充 E1 可运行方法的官方预训练权重。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"


# 功能：只在当前 Git 子进程关闭失效代理。
# 输入：Git 参数。
# 输出：Git 命令输出与退出码。
run_git() {
    git -c http.proxy= -c https.proxy= "$@"
}


# 功能：只在当前下载子进程中移除服务器上失效的本地代理。
# 输入：需要执行的下载命令及参数。
# 输出：原命令的输出和退出码，不修改其他用户或全局环境。
run_without_proxy() {
    env \
        -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
        -u http_proxy -u https_proxy -u all_proxy \
        PIP_NO_CACHE_DIR=1 \
        PIP_DISABLE_PIP_VERSION_CHECK=1 \
        "$@"
}


# 功能：给非 cone 稀疏仓库追加一个权重目录。
# 输入：仓库路径和稀疏模式。
# 输出：工作树中新增的官方权重文件。
add_sparse_path() {
    local repository="$1"
    local pattern="$2"
    if [[ -d "${repository}/.git" ]]; then
        run_git -C "${repository}" sparse-checkout add "${pattern}"
    fi
}


echo "[E1 资源] 补充 Git 仓库内已跟踪权重"
add_sparse_path "${DEV_ROOT}/DeepMDV" '/pretrained/'
add_sparse_path "${DEV_ROOT}/FiLMMeD" '/MTPOMO/checkpoints/'
add_sparse_path "${DEV_ROOT}/hlgp_cvrp" '/pretrained/'
add_sparse_path "${DEV_ROOT}/NCC" '/outputs/final/ccp_200/'

GLOP_CHECKPOINT="${DEV_ROOT}/GLOP/pretrained/Partitioner/cvrp/cvrp-1000.pt"
if [[ ! -f "${GLOP_CHECKPOINT}" ]]; then
    echo "[E1 资源] 下载 GLOP 官方权重"
    run_without_proxy "${CONDA_ROOT}/envs/glop/bin/python" -m pip install --quiet gdown
    run_without_proxy "${CONDA_ROOT}/envs/glop/bin/python" -m gdown \
        --fuzzy 'https://drive.google.com/file/d/1u9-GVTMRux3rWGcbipSqyTyBx_V8pm9G/view?usp=sharing' \
        --output "${DEV_ROOT}/GLOP/pretrained.zip"
    unzip -n "${DEV_ROOT}/GLOP/pretrained.zip" -d "${DEV_ROOT}/GLOP"
fi

PARCO_CHECKPOINT="${DEV_ROOT}/parco/checkpoints/hcvrp/parco.ckpt"
if [[ ! -f "${PARCO_CHECKPOINT}" ]]; then
    echo "[E1 资源] 下载 PARCO 官方权重"
    (
        cd "${DEV_ROOT}/parco"
        run_without_proxy \
            "${CONDA_ROOT}/envs/parco/bin/python" scripts/download_hf.py --no-data
    )
fi

RRNCO_CHECKPOINT="${DEV_ROOT}/real-routing-nco/checkpoints/atsp/epoch_199.ckpt"
if [[ ! -f "${RRNCO_CHECKPOINT}" ]]; then
    echo "[E1 资源] 下载 RRNCO 官方权重"
    (
        cd "${DEV_ROOT}/real-routing-nco"
        run_without_proxy \
            "${CONDA_ROOT}/envs/real-routing-nco/bin/python" scripts/download_hf.py --no-data
    )
fi

echo "E1 官方权重准备完成。"
