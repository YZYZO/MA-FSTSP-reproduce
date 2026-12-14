#!/usr/bin/env bash
set -euo pipefail

# 功能：在无法访问 GitHub 的 Linux 服务器上恢复主仓库更新和九个外部论文源码快照。
# 逻辑：先校验离线包，再快进主仓库分支，最后逐个解压不含权重与实验输出的源码归档。
# 输入：第一参数为服务器工作根目录，默认 /root/yangziheng。
# 输出：更新后的 MA-FSTSP-reproduce，以及供十套独立环境使用的九个同级源码目录。

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_ROOT="${1:-/root/yangziheng}"
MAIN_REPOSITORY="${TARGET_ROOT}/MA-FSTSP-reproduce"
MAIN_BRANCH="261214-phase1-research-handoff"
MAIN_BUNDLE="${PACKAGE_ROOT}/MA-FSTSP-reproduce-261214-ten-env.bundle"
ARCHIVE_ROOT="${PACKAGE_ROOT}/repositories"
CHECKSUM_FILE="${PACKAGE_ROOT}/SHA256SUMS"

# 关键列表：十种方法对应九个外部仓库，其中 DPN 与 UDC 共用 NCO_code 源码目录。
REPOSITORIES=(DeepMDV FiLMMeD GLOP hlgp_cvrp MD_MTA NCC NCO_code parco real-routing-nco)


# 功能：校验传输后的离线文件是否完整。
# 输入：离线包根目录中的 SHA256SUMS。
# 输出：sha256sum 的逐文件校验结果。
verify_package() {
    local checksum_name

    if [[ ! -f "${CHECKSUM_FILE}" ]]; then
        echo "[错误] 找不到校验文件：${CHECKSUM_FILE}" >&2
        return 1
    fi

    # Windows 打包工具可能写入 CRLF；去除行尾回车，避免 Linux 将 \r 当成文件名字符。
    checksum_name="$(basename "${CHECKSUM_FILE}")"
    if grep -q $'\r$' "${CHECKSUM_FILE}"; then
        checksum_name=".SHA256SUMS.linux"
        tr -d '\r' < "${CHECKSUM_FILE}" > "${PACKAGE_ROOT}/${checksum_name}"
    fi
    (
        cd "${PACKAGE_ROOT}"
        sha256sum --check "${checksum_name}"
    )
}


# 功能：从本地 Git bundle 快进主仓库到包含离线迁移入口的提交。
# 输入：主仓库路径、目标分支和 bundle 文件。
# 输出：更新后的主仓库工作树。
update_main_repository() {
    if [[ ! -d "${MAIN_REPOSITORY}/.git" ]]; then
        echo "[错误] 找不到主仓库：${MAIN_REPOSITORY}" >&2
        return 1
    fi

    git -C "${MAIN_REPOSITORY}" fetch "${MAIN_BUNDLE}" \
        "+refs/heads/${MAIN_BRANCH}:refs/remotes/offline/${MAIN_BRANCH}"
    git -C "${MAIN_REPOSITORY}" switch "${MAIN_BRANCH}"
    git -C "${MAIN_REPOSITORY}" merge --ff-only \
        "refs/remotes/offline/${MAIN_BRANCH}"
}


# 功能：恢复一个不包含 Git 历史、模型权重和旧实验输出的论文源码快照。
# 输入：仓库目录名。
# 输出：目标工作根目录中的同名源码目录与完成标记。
# 逻辑：已有完成标记时跳过；遇到未知非空目录时停止，避免覆盖用户文件。
restore_repository() {
    local repository_name="$1"
    local archive_path="${ARCHIVE_ROOT}/${repository_name}.tar.gz"
    local destination="${TARGET_ROOT}/${repository_name}"
    local ready_marker="${destination}/.phase1_offline_source_ready"

    if [[ -f "${ready_marker}" ]]; then
        echo "[跳过] ${repository_name} 已由离线包恢复"
        return
    fi
    if [[ ! -f "${archive_path}" ]]; then
        echo "[错误] 缺少源码归档：${archive_path}" >&2
        return 1
    fi
    if [[ -d "${destination}" ]] && \
       [[ -n "$(find "${destination}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "[错误] 目标目录非空且并非本离线包恢复：${destination}" >&2
        return 1
    fi

    mkdir -p "${destination}"
    tar -xzf "${archive_path}" -C "${destination}"
    printf '%s\n' "261214-phase1-ten-sources-offline" > "${ready_marker}"
    echo "[完成] ${repository_name}"
}


verify_package
update_main_repository
for repository_name in "${REPOSITORIES[@]}"; do
    restore_repository "${repository_name}"
done

echo "主仓库与九个外部论文源码均已离线恢复。"
echo "下一步：bash ${MAIN_REPOSITORY}/scripts/server/migrate_phase1_independent_environments.sh environments 0"
