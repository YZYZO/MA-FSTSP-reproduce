#!/usr/bin/env bash
set -euo pipefail

# 下载或补充 E1 可运行方法的官方预训练权重。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"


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


# 功能：对容易受网络波动影响的下载命令进行有限次数重试。
# 输入：任务名称，以及需要原样执行的命令和参数。
# 输出：任一次成功即返回成功；四次均失败时返回最后一次退出码。
retry_command() {
    local label="$1"
    shift
    local attempt
    for attempt in 1 2 3 4; do
        if "$@"; then
            return 0
        fi
        echo "[重试] ${label} 第 ${attempt}/4 次失败" >&2
        if [[ "${attempt}" -lt 4 ]]; then
            sleep $((attempt * 5))
        fi
    done
    return 1
}


# 功能：从 GitHub Raw 断点下载一个确切的官方权重，避免稀疏仓库拉取整目录。
# 输入：资源名称、下载地址和目标文件。
# 输出：目标路径上的完整权重；未完成内容保留为 .part 供下次续传。
download_exact_weight() {
    local label="$1"
    local url="$2"
    local target="$3"
    if [[ -s "${target}" ]]; then
        echo "[跳过] ${label} 权重已存在"
        return 0
    fi
    mkdir -p "$(dirname "${target}")"
    retry_command \
        "${label}" \
        wget --no-proxy --continue --tries=3 --timeout=60 --read-timeout=60 \
        --output-document="${target}.part" "${url}"
    mv "${target}.part" "${target}"
}


echo "[E1 资源] 下载四种方法所需的确切 GitHub 官方权重"
download_exact_weight \
    DeepMDV \
    'https://raw.githubusercontent.com/YZYZO/DeepMDV/261206-mafstsp-adaptation/pretrained/vrp_4_100/epoch-98.pt' \
    "${DEV_ROOT}/DeepMDV/pretrained/vrp_4_100/epoch-98.pt"
download_exact_weight \
    DeepMDV-TSP-args \
    'https://raw.githubusercontent.com/YZYZO/DeepMDV/261206-mafstsp-adaptation/tsp_solver/pre_trained/tsp_10/args.json' \
    "${DEV_ROOT}/DeepMDV/tsp_solver/pre_trained/tsp_10/args.json"
download_exact_weight \
    DeepMDV-TSP-model \
    'https://raw.githubusercontent.com/YZYZO/DeepMDV/261206-mafstsp-adaptation/tsp_solver/pre_trained/tsp_10/epoch-99.pt' \
    "${DEV_ROOT}/DeepMDV/tsp_solver/pre_trained/tsp_10/epoch-99.pt"
download_exact_weight \
    FiLMMeD \
    'https://raw.githubusercontent.com/YZYZO/FiLMMeD/261206-mafstsp-adaptation/MTPOMO/checkpoints/MDVRP50/checkpoint-300.pt' \
    "${DEV_ROOT}/FiLMMeD/MTPOMO/checkpoints/MDVRP50/checkpoint-300.pt"
download_exact_weight \
    HLGP \
    'https://raw.githubusercontent.com/YZYZO/hlgp_cvrp/261206-mafstsp-adaptation/pretrained/hlgp_rl/best-model.pth' \
    "${DEV_ROOT}/hlgp_cvrp/pretrained/hlgp_rl/best-model.pth"
download_exact_weight \
    NCC \
    'https://raw.githubusercontent.com/jokofa/NCC/master/outputs/final/ccp_200/gnn_pool_pointwise/2023-01-09_11-19-49_057495/checkpoints/epoch=198_val_acc=0.9858.ckpt' \
    "${DEV_ROOT}/NCC/outputs/final/ccp_200/gnn_pool_pointwise/2023-01-09_11-19-49_057495/checkpoints/epoch=198_val_acc=0.9858.ckpt"

GLOP_CHECKPOINT="${DEV_ROOT}/GLOP/pretrained/Partitioner/cvrp/cvrp-1000.pt"
if [[ ! -f "${GLOP_CHECKPOINT}" ]]; then
    echo "[E1 资源] 下载 GLOP 官方权重"
    retry_command GLOP-gdown-install \
        run_without_proxy "${CONDA_ROOT}/envs/glop/bin/python" -m pip install --quiet gdown
    retry_command GLOP-weight \
        run_without_proxy "${CONDA_ROOT}/envs/glop/bin/python" -m gdown \
        'https://drive.google.com/uc?id=1u9-GVTMRux3rWGcbipSqyTyBx_V8pm9G' \
        -O "${DEV_ROOT}/GLOP/pretrained.zip"
    "${CONDA_ROOT}/envs/glop/bin/python" -m zipfile -e \
        "${DEV_ROOT}/GLOP/pretrained.zip" "${DEV_ROOT}/GLOP"
fi

PARCO_CHECKPOINT="${DEV_ROOT}/parco/checkpoints/hcvrp/parco.ckpt"
if [[ ! -f "${PARCO_CHECKPOINT}" ]]; then
    echo "[E1 资源] 下载 PARCO 官方权重"
    (
        cd "${DEV_ROOT}/parco"
        retry_command PARCO-weight run_without_proxy \
            "${CONDA_ROOT}/envs/parco/bin/python" scripts/download_hf.py --no-data
    )
fi

RRNCO_CHECKPOINT="${DEV_ROOT}/real-routing-nco/checkpoints/atsp/epoch_199.ckpt"
if [[ ! -f "${RRNCO_CHECKPOINT}" ]]; then
    echo "[E1 资源] 下载 RRNCO 官方权重"
    (
        cd "${DEV_ROOT}/real-routing-nco"
        retry_command RRNCO-weight run_without_proxy \
            "${CONDA_ROOT}/envs/real-routing-nco/bin/python" scripts/download_hf.py --no-data
    )
fi

echo "E1 官方权重准备完成。"
