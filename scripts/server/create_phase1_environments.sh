#!/usr/bin/env bash
set -euo pipefail

# 第一阶段十种论文方法的 Linux 环境安装器。
# 用法：bash scripts/server/create_phase1_environments.sh all
# 也可把 all 换成单个方法标识，例如 deepmdv、ncc 或 rrnco。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
CONDA_EXE_PATH="${CONDA_EXE:-${CONDA_ROOT}/bin/conda}"
REQUESTED_METHOD="${1:-all}"
SETUP_VERSION="1"
NCC_SETUP_VERSION="3"

# 方法顺序与主仓库注册表一致；DPN 和 UDC 共用 NCO_code 仓库，但环境独立。
METHODS=(deepmdv filmmed glop hlgp md_mta ncc dpn udc parco rrnco)

# 关键配置：使用完整官方 URL 并强制覆盖服务器已有频道，避免失效的用户级镜像继续参与求解。
CONDA_CHANNEL_ARGS=(
    --override-channels
    --channel https://repo.anaconda.com/pkgs/main
    --channel https://conda.anaconda.org/conda-forge
    --channel https://conda.anaconda.org/pytorch
)


# 功能：在当前子进程中关闭失效代理，并禁止 pip 保存重复下载缓存。
# 输入：需要执行的命令及其参数。
# 输出：被调用命令的标准输出和退出码。
# 逻辑：只修改本次子进程环境，不改变服务器或其他用户的代理设置。
run_without_proxy() {
    # 可选共享缓存用于服务器迁移：相同 PyTorch 轮子只下载一次；未设置时保持原来的无缓存行为。
    if [[ -n "${PHASE1_PIP_CACHE_DIR:-}" ]]; then
        mkdir -p "${PHASE1_PIP_CACHE_DIR}"
        env \
            -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
            -u http_proxy -u https_proxy -u all_proxy \
            -u PIP_NO_CACHE_DIR \
            PIP_CACHE_DIR="${PHASE1_PIP_CACHE_DIR}" \
            PIP_DISABLE_PIP_VERSION_CHECK=1 \
            "$@"
    else
        env \
            -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
            -u http_proxy -u https_proxy -u all_proxy \
            PIP_NO_CACHE_DIR=1 \
            PIP_DISABLE_PIP_VERSION_CHECK=1 \
            "$@"
    fi
}


# 功能：判断指定方法是否已经由当前版本安装器完整验证。
# 输入：Conda 环境名。
# 输出：标记匹配时返回成功，否则返回失败。
# 逻辑：失败或中断的环境没有完成标记，重新运行时会继续安装与验证。
environment_is_ready() {
    local environment_name="$1"
    local expected_version="${2:-${SETUP_VERSION}}"
    local marker="${CONDA_ROOT}/envs/${environment_name}/.mafstsp_phase1_ready"
    [[ -f "${marker}" ]] && [[ "$(<"${marker}")" == "${expected_version}" ]]
}


# 功能：为已经通过导入检查的环境写入断点续跑标记。
# 输入：Conda 环境名。
# 输出：环境目录中的版本标记文件。
# 逻辑：只有全部安装和检查完成后才调用，避免把半成品环境当成成功结果。
mark_environment_ready() {
    local environment_name="$1"
    local completed_version="${2:-${SETUP_VERSION}}"
    printf '%s\n' "${completed_version}" > \
        "${CONDA_ROOT}/envs/${environment_name}/.mafstsp_phase1_ready"
}


# 功能：为旧版 PyTorch 扩展安装与其编译版本一致的 CUDA 运行库。
# 输入：环境名和 Conda 包规格；输出：安装到目标环境的运行库。
install_conda_runtime() {
    local environment_name="$1"
    local package_spec="$2"
    run_without_proxy "${CONDA_EXE_PATH}" install \
        --name "${environment_name}" \
        "${package_spec}" \
        "${CONDA_CHANNEL_ARGS[@]}" \
        --yes
}


# 功能：构造目标环境原生库搜索路径。
# 输入：环境名；输出：以冒号分隔的 Conda、PyTorch 和 NVIDIA 动态库目录。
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


# 功能：创建只包含 Python、pip 和基础打包工具的轻量环境。
# 输入：环境名和 Python 版本。
# 输出：可继续用 pip 安装论文依赖的 Conda 环境。
# 逻辑：已有解释器时不重复创建，后续 pip 命令负责补全或修复依赖。
create_python_environment() {
    local environment_name="$1"
    local python_version="$2"
    local python_path="${CONDA_ROOT}/envs/${environment_name}/bin/python"

    if [[ ! -x "${python_path}" ]]; then
        run_without_proxy "${CONDA_EXE_PATH}" create \
            --name "${environment_name}" \
            "python=${python_version}" \
            pip setuptools wheel \
            "${CONDA_CHANNEL_ARGS[@]}" \
            --yes
    fi
}


# 功能：在指定 Conda 环境中执行 pip 安装。
# 输入：环境名和全部 pip 参数。
# 输出：安装到该环境 site-packages 的依赖。
# 逻辑：通过绝对 Conda 入口执行，避免依赖当前 shell 是否已激活某个环境。
pip_install() {
    local environment_name="$1"
    shift
    run_without_proxy "${CONDA_EXE_PATH}" run --no-capture-output \
        --name "${environment_name}" \
        python -m pip install "$@"
}


# 功能：判断 NCC 环境是否已经具有支持 RTX 4090 的目标 PyTorch/CUDA 组合。
# 输入：Conda 环境名。
# 输出：PyTorch 2.1.2、torchvision 0.16.2 和 CUDA 12.1 全部匹配时返回成功。
# 逻辑：修复 PyG 版本时避免重复下载约 2 GB 的 PyTorch CUDA 轮子。
ncc_modern_torch_ready() {
    local environment_name="$1"
    run_without_proxy "${CONDA_EXE_PATH}" run --no-capture-output \
        --name "${environment_name}" \
        python -c \
        'import torch, torchvision; raise SystemExit(0 if torch.__version__.startswith("2.1.2") and torchvision.__version__.startswith("0.16.2") and torch.version.cuda == "12.1" else 1)'
}


# 功能：调用独立 Python 检查器验证环境的核心包能够导入。
# 输入：方法标识、环境名和论文仓库路径。
# 输出：包含版本、CUDA 构建和导入状态的单行 JSON。
# 逻辑：安装阶段只检查导入，不申请共享 GPU 显存；CUDA 实算在环境全部完成后单独执行。
verify_environment() {
    local method_key="$1"
    local environment_name="$2"
    local repository_path="$3"
    local library_path
    library_path="$(environment_library_path "${environment_name}")"
    run_without_proxy env \
        LD_LIBRARY_PATH="${library_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
        "${CONDA_EXE_PATH}" run --no-capture-output \
        --name "${environment_name}" \
        python "${SCRIPT_DIR}/verify_phase1_environment.py" \
        --method "${method_key}" \
        --repository "${repository_path}"
}


# 功能：安装 PARCO 与 RRNCO 共用的现代 RL4CO/CUDA 12.4 基础栈。
# 输入：目标环境名。
# 输出：适配 RTX 4090 和服务器 550 驱动的 PyTorch/RL4CO 运行环境。
# 逻辑：先固定 PyTorch，再固定与其兼容的 TensorDict/TorchRL，防止解析器升级到 CUDA 13。
install_modern_rl4co_stack() {
    local environment_name="$1"
    create_python_environment "${environment_name}" 3.11
    pip_install "${environment_name}" \
        --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
    pip_install "${environment_name}" \
        numpy==1.26.4 \
        scipy==1.14.1 \
        tensordict==0.7.2 \
        torchrl==0.7.2 \
        lightning==2.5.1.post0 \
        rl4co==0.5.2
}


# 功能：安装一个论文方法的完整独立环境。
# 输入：统一方法标识。
# 输出：与主仓库注册表同名的 Conda 环境及成功标记。
# 逻辑：优先复用本地已最低限度跑通的原始版本；现代 RL4CO 方法固定在驱动支持的 CUDA 12.4。
install_method() {
    local method_key="$1"
    local environment_name
    local repository_path
    local required_setup_version="${SETUP_VERSION}"

    case "${method_key}" in
        deepmdv)
            environment_name="DeepMDV"
            repository_path="${DEV_ROOT}/DeepMDV"
            ;;
        filmmed)
            environment_name="filmmed"
            repository_path="${DEV_ROOT}/FiLMMeD"
            ;;
        glop)
            environment_name="glop"
            repository_path="${DEV_ROOT}/GLOP"
            ;;
        hlgp)
            environment_name="hlgp_env"
            repository_path="${DEV_ROOT}/hlgp_cvrp"
            ;;
        md_mta)
            environment_name="md_mta"
            repository_path="${DEV_ROOT}/MD_MTA"
            ;;
        ncc)
            environment_name="ncc"
            repository_path="${DEV_ROOT}/NCC"
            required_setup_version="${NCC_SETUP_VERSION}"
            ;;
        dpn)
            environment_name="dpn-minmaxvrp"
            repository_path="${DEV_ROOT}/NCO_code"
            ;;
        udc)
            environment_name="udc"
            repository_path="${DEV_ROOT}/NCO_code"
            ;;
        parco)
            environment_name="parco"
            repository_path="${DEV_ROOT}/parco"
            ;;
        rrnco)
            environment_name="real-routing-nco"
            repository_path="${DEV_ROOT}/real-routing-nco"
            ;;
        *)
            echo "[错误] 未知方法：${method_key}" >&2
            return 2
            ;;
    esac

    if environment_is_ready "${environment_name}" "${required_setup_version}"; then
        # 完成标记只能说明过去成功过；先复核，防止后续包操作造成环境状态漂移。
        if verify_environment "${method_key}" "${environment_name}" "${repository_path}"; then
            echo "[跳过] ${method_key}：环境已经安装并再次验证"
            return
        fi
        echo "[修复] ${method_key}：完成标记存在，但当前导入检查失败"
    fi

    echo "[开始] ${method_key} -> ${environment_name}"
    case "${method_key}" in
        deepmdv)
            create_python_environment "${environment_name}" 3.10
            pip_install "${environment_name}" \
                --extra-index-url https://download.pytorch.org/whl/cu124 \
                torch==2.6.0+cu124 numpy==1.26.4 scipy==1.14.1 \
                tqdm==4.67.1 tensorboard==2.18.0 \
                tensorboard_logger==0.1.0 protobuf==3.20.3
            ;;
        filmmed)
            create_python_environment "${environment_name}" 3.10
            pip_install "${environment_name}" \
                --extra-index-url https://download.pytorch.org/whl/cu118 \
                torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
                torchaudio==2.0.2+cu118 tensordict==0.1.2 torchrl==0.1.1 \
                setuptools==80.9.0 numpy==1.24.4 pandas==2.0.3 \
                openpyxl==3.1.2 PyYAML==6.0.1 wandb==0.15.8 \
                einops==0.6.1 rich==13.5.2 vrplib==1.3.0 \
                matplotlib==3.7.2 scipy==1.10.0 tqdm==4.66.1 \
                pytz==2023.3.post1
            ;;
        glop)
            create_python_environment "${environment_name}" 3.10
            install_conda_runtime "${environment_name}" "cudatoolkit=11.7.1"
            pip_install "${environment_name}" -r "${repository_path}/requirements.txt"
            ;;
        hlgp)
            create_python_environment "${environment_name}" 3.8
            pip_install "${environment_name}" \
                --extra-index-url https://download.pytorch.org/whl/cu113 \
                torch==1.11.0+cu113 numpy==1.23.5 scipy tqdm matplotlib \
                tensorboardX entmax pytz==2024.1
            ;;
        md_mta)
            create_python_environment "${environment_name}" 3.9
            pip_install "${environment_name}" \
                --extra-index-url https://download.pytorch.org/whl/cu113 \
                torch==1.10.2+cu113 numpy==1.23.5 pandas==1.5.3 \
                matplotlib==3.6.3 pytz
            ;;
        ncc)
            create_python_environment "${environment_name}" 3.9
            # PyTorch 2.1/CUDA 12.1 原生支持 RTX 4090；NCC 其余历史依赖保持不变。
            pip_install "${environment_name}" \
                pip==24.0 setuptools==63.4.1 wheel==0.37.1
            if ncc_modern_torch_ready "${environment_name}"; then
                echo "[跳过] ncc：PyTorch 2.1.2/CUDA 12.1 已安装"
            else
                pip_install "${environment_name}" \
                    --upgrade --force-reinstall \
                    --index-url https://download.pytorch.org/whl/cu121 \
                    torch==2.1.2 torchvision==0.16.2
            fi
            pip_install "${environment_name}" \
                --upgrade --force-reinstall --no-deps \
                --find-links https://data.pyg.org/whl/torch-2.1.0+cu121.html \
                torch-scatter==2.1.2 \
                torch-sparse==0.6.18 \
                torch-cluster==1.6.3 \
                torch-spline-conv==1.2.2
            pip_install "${environment_name}" \
                --upgrade --force-reinstall --no-deps \
                torch-geometric==2.1.0.post1
            pip_install "${environment_name}" \
                numpy==1.22.3 scipy==1.8.1 pandas==1.4.2 \
                scikit-learn==1.0.2 matplotlib==3.5.2 seaborn==0.11.2 \
                psutil==5.9.8 tqdm==4.64.1 tensorboard==2.10.1 \
                torch-kmeans==0.2.0 hydra-core==1.2.0 omegaconf==2.2.3 \
                pytorch-lightning==1.8.3.post1 torchmetrics==0.11.0 \
                tensorboardX==2.5.1 protobuf==3.19.6 \
                importlib-metadata==4.11.4 zipp==3.8.0
            ;;
        dpn)
            create_python_environment "${environment_name}" 3.9
            pip_install "${environment_name}" \
                --extra-index-url https://download.pytorch.org/whl/cu117 \
                torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
                numpy==1.24.4 scipy==1.10.1 matplotlib==3.7.5 \
                pyparsing==3.1.4 seaborn==0.12.2 tqdm==4.66.5 \
                tsplib95==0.7.1 pytest==7.4.4 packaging==24.2 \
                psutil==6.1.1 colorama==0.4.6
            ;;
        udc)
            create_python_environment "${environment_name}" 3.9
            pip_install "${environment_name}" pip==22.1.2
            pip_install "${environment_name}" \
                --extra-index-url https://download.pytorch.org/whl/cu116 \
                torch==1.12.1+cu116 torch-geometric==2.4.0 \
                numpy==1.22.4 networkx==2.6.3 matplotlib==3.7.5 \
                pandas==1.5.3 seaborn==0.12.2 pytz tqdm
            ;;
        parco)
            install_modern_rl4co_stack "${environment_name}"
            pip_install "${environment_name}" \
                ipykernel "ortools>=9.11.4210,<10" \
                "huggingface-hub[cli]>=0.30.2"
            pip_install "${environment_name}" --no-deps --editable "${repository_path}"
            ;;
        rrnco)
            install_modern_rl4co_stack "${environment_name}"
            pip_install "${environment_name}" \
                polyline geopy folium scikit-learn matplotlib pandas \
                "huggingface-hub[cli]>=0.31.2" hf_xet \
                "pyvrp>=0.9.1,<0.10" "ortools>=9.10.4067,<10" \
                "elkai>=2.0.1,<3"
            pip_install "${environment_name}" --no-deps --editable "${repository_path}"
            ;;
    esac

    verify_environment "${method_key}" "${environment_name}" "${repository_path}"
    mark_environment_ready "${environment_name}" "${required_setup_version}"
    du -sh "${CONDA_ROOT}/envs/${environment_name}"
    echo "[完成] ${method_key}"
}


if [[ ! -x "${CONDA_EXE_PATH}" ]]; then
    echo "[错误] 找不到 Conda：${CONDA_EXE_PATH}" >&2
    exit 1
fi

if [[ "${REQUESTED_METHOD}" == "all" ]]; then
    for method_key in "${METHODS[@]}"; do
        install_method "${method_key}"
    done
else
    install_method "${REQUESTED_METHOD}"
fi

echo "十种论文方法的 Conda 环境安装与导入检查完成。"
