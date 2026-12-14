#!/usr/bin/env bash
set -uo pipefail

# 功能：在新 Linux 服务器上同步九个外部仓库，并创建十套相互隔离的论文环境。
# 逻辑：按“仓库、环境、CUDA 验证”三个阶段执行；每个环境独立记录日志，失败后继续其他方法。
# 输入：第一参数为 all、repositories、environments 或 verify；第二参数为 CUDA 验证使用的 GPU 编号。
# 输出：代码仓库、十套 Conda 环境、逐方法日志，以及最终成功/失败汇总。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-/root/miniconda3}"
CONDA_EXE_PATH="${CONDA_EXE:-${CONDA_ROOT}/bin/conda}"
STAGE="${1:-all}"
GPU_ID="${2:-0}"

# 关键目录：缓存保留大体积轮子，日志和任务级 Conda 配置保存在主仓库结果目录。
RUN_ROOT="${PROJECT_ROOT}/results/server_setup/phase1_independent_environments"
LOG_ROOT="${RUN_ROOT}/logs"
TASK_CONDARC="${RUN_ROOT}/condarc.yml"
PIP_CACHE_ROOT="${PHASE1_PIP_CACHE_DIR:-${DEV_ROOT}/.cache/pip-phase1}"
METHODS=(deepmdv filmmed glop hlgp md_mta ncc dpn udc parco rrnco)


# 功能：输出脚本支持的调用方式。
# 输入：无。
# 输出：标准输出中的简短帮助信息。
show_usage() {
    echo "用法：bash scripts/server/migrate_phase1_independent_environments.sh [all|repositories|environments|verify] [GPU编号]"
}


# 功能：写入仅对本次迁移生效的 Conda 源配置。
# 逻辑：绕开服务器用户目录中已经失效的镜像，同时保留论文 YAML 使用 defaults、conda-forge 和 pytorch 的能力。
# 输入：无。
# 输出：任务目录下的 condarc.yml，不修改 /root/.condarc 或其他用户配置。
prepare_task_condarc() {
    mkdir -p "${LOG_ROOT}" "${PIP_CACHE_ROOT}"
    cat > "${TASK_CONDARC}" <<'EOF'
channels:
  - defaults
channel_alias: https://conda.anaconda.org
default_channels:
  - https://repo.anaconda.com/pkgs/main
  - https://repo.anaconda.com/pkgs/r
show_channel_urls: true
channel_priority: flexible
repodata_fns:
  - current_repodata.json
  - repodata.json
EOF
}


# 功能：确认迁移所需的 Conda 入口与主仓库位置可用。
# 输入：无。
# 输出：检查失败时给出明确错误并返回非零状态。
check_prerequisites() {
    if [[ ! -x "${CONDA_EXE_PATH}" ]]; then
        echo "[错误] 找不到 Conda：${CONDA_EXE_PATH}" >&2
        return 1
    fi
    if [[ ! -f "${PROJECT_ROOT}/src/phase1_partition_benchmark.py" ]]; then
        echo "[错误] 当前目录不是完整的 MA-FSTSP 主仓库：${PROJECT_ROOT}" >&2
        return 1
    fi
}


# 功能：同步十种方法对应的九个外部代码仓库。
# 逻辑：复用非破坏式克隆脚本；已有 Git 工作树直接跳过，不覆盖服务器文件。
# 输入：无。
# 输出：同级目录中的九个仓库与 repositories.log。
sync_repositories() {
    echo "[阶段] 同步九个外部论文仓库"
    bash "${SCRIPT_DIR}/clone_phase1_repositories.sh" "${DEV_ROOT}" \
        2>&1 | tee "${LOG_ROOT}/repositories.log"
    return "${PIPESTATUS[0]}"
}


# 功能：逐一创建并验证十套独立 Conda 环境。
# 逻辑：一个方法失败后继续下一个；安装器的完成标记使重复运行只修复失败项。
# 输入：无。
# 输出：每种方法一份安装日志，以及包含失败方法的 environments.failed.txt。
install_environments() {
    local method_key
    local method_status
    local failures=()

    echo "[阶段] 创建十套独立论文环境"
    for method_key in "${METHODS[@]}"; do
        echo "[开始] ${method_key}"
        PHASE1_DEV_ROOT="${DEV_ROOT}" \
        PHASE1_CONDA_ROOT="${CONDA_ROOT}" \
        PHASE1_PIP_CACHE_DIR="${PIP_CACHE_ROOT}" \
        CONDARC="${TASK_CONDARC}" \
            bash "${SCRIPT_DIR}/create_phase1_environments.sh" "${method_key}" \
            2>&1 | tee "${LOG_ROOT}/${method_key}.log"
        method_status="${PIPESTATUS[0]}"

        if [[ "${method_status}" -eq 0 ]]; then
            echo "[完成] ${method_key}"
        else
            failures+=("${method_key}")
            echo "[失败] ${method_key}，详见 ${LOG_ROOT}/${method_key}.log" >&2
        fi
        df -h / | tail -n 1
    done

    if [[ "${#failures[@]}" -gt 0 ]]; then
        printf '%s\n' "${failures[@]}" > "${RUN_ROOT}/environments.failed.txt"
        echo "[汇总] 安装失败：${failures[*]}" >&2
        return 1
    fi

    : > "${RUN_ROOT}/environments.failed.txt"
    echo "[汇总] 十套独立论文环境均已完成导入检查"
}


# 功能：在指定物理 GPU 上逐环境执行一次真实 CUDA 张量运算。
# 输入：脚本第二参数指定的 GPU 编号。
# 输出：cuda_verification.log 与十种方法的 CUDA 验证结论。
verify_cuda() {
    echo "[阶段] 验证十套环境的 CUDA 实算，物理 GPU=${GPU_ID}"
    PHASE1_DEV_ROOT="${DEV_ROOT}" \
    PHASE1_CONDA_ROOT="${CONDA_ROOT}" \
    CONDARC="${TASK_CONDARC}" \
        bash "${SCRIPT_DIR}/verify_all_phase1_cuda.sh" "${GPU_ID}" \
        2>&1 | tee "${LOG_ROOT}/cuda_verification.log"
    return "${PIPESTATUS[0]}"
}


check_prerequisites || exit 1
prepare_task_condarc

case "${STAGE}" in
    repositories)
        sync_repositories
        ;;
    environments)
        install_environments
        ;;
    verify)
        verify_cuda
        ;;
    all)
        sync_repositories || exit 1
        install_environments || exit 1
        verify_cuda
        ;;
    *)
        show_usage >&2
        exit 2
        ;;
esac
