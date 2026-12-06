#!/usr/bin/env bash
set -euo pipefail

# 在主仓库的同级目录保存九个论文仓库；也可通过第一个参数显式覆盖。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TARGET_ROOT="${1:-$(dirname "${PROJECT_ROOT}")}"
ADAPTATION_BRANCH="261206-mafstsp-adaptation"


# 功能：执行一次忽略失效代理的 Git 命令。
# 输入：原样传给 git 的全部参数。
# 输出：git 的标准输出与退出码。
# 逻辑：仅覆盖当前子进程的代理配置，不修改用户或系统级 Git 设置。
run_git() {
    git -c http.proxy= -c https.proxy= "$@"
}


# 功能：浅克隆当前实验所需的完整小型仓库。
# 输入：目录名、远端地址和目标分支。
# 输出：目标根目录下的可运行 Git 工作树。
# 逻辑：已有目录直接跳过，避免覆盖服务器上的人工修改。
clone_full_repository() {
    local name="$1"
    local url="$2"
    local branch="$3"
    local destination="${TARGET_ROOT}/${name}"

    if [[ -d "${destination}/.git" ]]; then
        echo "[跳过] ${name} 已存在"
        return
    fi
    if [[ -e "${destination}" ]]; then
        echo "[错误] ${destination} 已存在但不是 Git 仓库" >&2
        return 1
    fi

    run_git clone \
        --depth 1 \
        --single-branch \
        --branch "${branch}" \
        "${url}" \
        "${destination}"
    echo "[完成] ${name}"
}


# 功能：浅克隆大型仓库，同时排除当前环境配置不需要的权重和结果目录。
# 输入：目录名、远端地址、目标分支，随后是非 cone 稀疏检出模式。
# 输出：保留代码与环境文件、暂不下载大模型权重的 Git 工作树。
# 逻辑：先做无 blob 克隆，再按模式检出；权重稍后通过独立制品流程同步。
clone_sparse_repository() {
    local name="$1"
    local url="$2"
    local branch="$3"
    shift 3
    local destination="${TARGET_ROOT}/${name}"

    if [[ -d "${destination}/.git" ]]; then
        echo "[跳过] ${name} 已存在"
        return
    fi
    if [[ -e "${destination}" ]]; then
        echo "[错误] ${destination} 已存在但不是 Git 仓库" >&2
        return 1
    fi

    run_git clone \
        --filter=blob:none \
        --no-checkout \
        --depth 1 \
        --single-branch \
        --branch "${branch}" \
        "${url}" \
        "${destination}"
    run_git -C "${destination}" sparse-checkout init --no-cone
    run_git -C "${destination}" sparse-checkout set --no-cone "$@"
    run_git -C "${destination}" checkout "${branch}"
    echo "[完成] ${name}（代码检出，权重暂未下载）"
}


# 功能：只检出 NCO_code 中 DPN 与 UDC 两个目标项目。
# 输入：目录名、远端地址和目标分支。
# 输出：不包含其他无关 NCO 论文项目的稀疏工作树。
# 逻辑：使用 cone 模式按目录选择，显著减少服务器下载量。
clone_nco_repository() {
    local name="$1"
    local url="$2"
    local branch="$3"
    local destination="${TARGET_ROOT}/${name}"

    if [[ -d "${destination}/.git" ]]; then
        echo "[跳过] ${name} 已存在"
        return
    fi
    if [[ -e "${destination}" ]]; then
        echo "[错误] ${destination} 已存在但不是 Git 仓库" >&2
        return 1
    fi

    run_git clone \
        --filter=blob:none \
        --sparse \
        --depth 1 \
        --single-branch \
        --branch "${branch}" \
        "${url}" \
        "${destination}"
    run_git -C "${destination}" sparse-checkout set \
        single_objective/DPN-minmaxVRP-master \
        single_objective/UDC-Large-scale-CO-master
    echo "[完成] ${name}（仅 DPN 与 UDC）"
}


mkdir -p "${TARGET_ROOT}"
echo "论文仓库目录：${TARGET_ROOT}"

clone_sparse_repository \
    DeepMDV \
    https://github.com/YZYZO/DeepMDV.git \
    "${ADAPTATION_BRANCH}" \
    '/*' '!/pretrained/' '!/tsp_solver/pre_trained/' '!/outputs/' '!/results/'

clone_sparse_repository \
    FiLMMeD \
    https://github.com/YZYZO/FiLMMeD.git \
    "${ADAPTATION_BRANCH}" \
    '/*' '!/**/checkpoints/' '!/data/'

clone_full_repository \
    GLOP \
    https://github.com/YZYZO/GLOP.git \
    "${ADAPTATION_BRANCH}"

clone_sparse_repository \
    hlgp_cvrp \
    https://github.com/YZYZO/hlgp_cvrp.git \
    "${ADAPTATION_BRANCH}" \
    '/*' '!/pretrained/' '!/results/'

clone_full_repository \
    MD_MTA \
    https://github.com/YZYZO/MD_MTA.git \
    "${ADAPTATION_BRANCH}"

clone_sparse_repository \
    NCC \
    https://github.com/jokofa/NCC.git \
    master \
    '/*' '!/outputs/' '!/outputs_eval/' '!/data/' '!/data.zip'

clone_nco_repository \
    NCO_code \
    https://github.com/YZYZO/NCO_code.git \
    "${ADAPTATION_BRANCH}"

clone_full_repository \
    parco \
    https://github.com/YZYZO/parco.git \
    "${ADAPTATION_BRANCH}"

clone_full_repository \
    real-routing-nco \
    https://github.com/YZYZO/real-routing-nco.git \
    "${ADAPTATION_BRANCH}"

echo "九个论文仓库代码同步完成。模型权重和实验数据将在环境验证后单独同步。"
