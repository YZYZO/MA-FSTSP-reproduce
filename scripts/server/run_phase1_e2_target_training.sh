#!/usr/bin/env bash
set -euo pipefail

# 一次完成 E2 50 客户单种子实验：共享特征、代理教师、十种受控结构训练与统一汇总。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEV_ROOT="${PHASE1_DEV_ROOT:-$(dirname "${PROJECT_ROOT}")}"
CONDA_ROOT="${PHASE1_CONDA_ROOT:-${DEV_ROOT}/miniforge3}"
MAIN_PYTHON="${CONDA_ROOT}/envs/MA-FSTSP/bin/python"

RUN_NAME="${1:-261209-phase1-e2-target-training}"
DATA_RUN_NAME="${2:-261208-phase1-e2-pilot}"
RUN_ROOT="${PROJECT_ROOT}/results/phase1_partition_benchmark/${RUN_NAME}"
DATASET_DIR="${PROJECT_ROOT}/results/phase1_partition_benchmark/${DATA_RUN_NAME}/data"
FEATURE_DIR="${RUN_ROOT}/feature_cache"
TEACHER_DIR="${RUN_ROOT}/teacher_labels"
METHODS_DIR="${RUN_ROOT}/methods"
SUMMARY_DIR="${RUN_ROOT}/summary"
SURROGATE_CHECKPOINT="${PROJECT_ROOT}/assets/phase1_e2/proposed_multi_no_sum_seed_261202.pt"

# 默认只占一张卡，避免误抢共享服务器资源；确认空闲后可通过环境变量并行使用多卡。
GPU_LIST_TEXT="${PHASE1_GPU_LIST:-0}"
IFS=',' read -r -a GPU_LIST <<< "${GPU_LIST_TEXT}"
METHODS=(deepmdv filmmed glop hlgp md_mta ncc dpn udc parco rrnco)

# 训练预算均可由环境变量覆盖，方便首次运行和中断续跑复用同一脚本。
EPOCHS="${PHASE1_E2_EPOCHS:-40}"
PATIENCE="${PHASE1_E2_PATIENCE:-8}"
BATCH_SIZE="${PHASE1_E2_BATCH_SIZE:-8}"
SAMPLES_PER_INSTANCE="${PHASE1_E2_SAMPLES_PER_INSTANCE:-4}"
TORCH_THREADS="${PHASE1_E2_TORCH_THREADS:-4}"
SEED="${PHASE1_E2_SEED:-261209}"

export PYTHONUNBUFFERED=1
mkdir -p "${RUN_ROOT}/logs" "${METHODS_DIR}" "${SUMMARY_DIR}"

if [[ ! -x "${MAIN_PYTHON}" ]]; then
    echo "找不到主环境 Python：${MAIN_PYTHON}" >&2
    exit 2
fi
if [[ ! -s "${DATASET_DIR}/manifest.json" ]]; then
    echo "找不到 E2 数据：${DATASET_DIR}" >&2
    exit 2
fi
if [[ ! -s "${SURROGATE_CHECKPOINT}" ]]; then
    echo "找不到冻结成本代理：${SURROGATE_CHECKPOINT}" >&2
    exit 2
fi
if [[ "${#GPU_LIST[@]}" -eq 0 ]]; then
    echo "PHASE1_GPU_LIST 至少要包含一个 GPU 编号。" >&2
    exit 2
fi

echo "[E2 配置] 结果=${RUN_ROOT}"
echo "[E2 配置] 数据=${DATASET_DIR}"
echo "[E2 配置] GPU=${GPU_LIST_TEXT}，轮数=${EPOCHS}，早停=${PATIENCE}"

# 使用本阶段新建的测试文件，先阻止结构或冻结代理接口错误进入长时间训练。
"${MAIN_PYTHON}" -m unittest tests.test_phase1_e2_target_training -v \
    2>&1 | tee "${RUN_ROOT}/logs/unit_tests.log"

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/prepare_phase1_e2_feature_cache.py" \
    --dataset-dir "${DATASET_DIR}" \
    --output-dir "${FEATURE_DIR}" \
    --resume \
    2>&1 | tee "${RUN_ROOT}/logs/feature_cache.log"

# 教师搜索只运行一次，监督方法共享标签，强化学习方法只把标签用于验证诊断。
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" \
"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/generate_phase1_e2_teacher_labels.py" \
    --dataset-dir "${DATASET_DIR}" \
    --feature-cache-dir "${FEATURE_DIR}" \
    --surrogate-checkpoint "${SURROGATE_CHECKPOINT}" \
    --output-dir "${TEACHER_DIR}" \
    --seed "${SEED}" \
    --device cuda \
    --resume \
    2>&1 | tee "${RUN_ROOT}/logs/teacher_search.log"

# 每张卡同时只运行一种方法；方法数多于卡数时自动分批，中断后重复命令会跳过已完成方法。
for ((start=0; start<${#METHODS[@]}; start+=${#GPU_LIST[@]})); do
    pids=()
    names=()
    for ((slot=0; slot<${#GPU_LIST[@]} && start+slot<${#METHODS[@]}; slot++)); do
        method="${METHODS[$((start + slot))]}"
        gpu="${GPU_LIST[slot]}"
        echo "[E2 启动] method=${method} gpu=${gpu}"
        CUDA_VISIBLE_DEVICES="${gpu}" \
        "${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/train_phase1_e2_method.py" \
            --method "${method}" \
            --dataset-dir "${DATASET_DIR}" \
            --feature-cache-dir "${FEATURE_DIR}" \
            --teacher-dir "${TEACHER_DIR}" \
            --surrogate-checkpoint "${SURROGATE_CHECKPOINT}" \
            --output-dir "${METHODS_DIR}/${method}" \
            --seed "${SEED}" \
            --device cuda \
            --epochs "${EPOCHS}" \
            --patience "${PATIENCE}" \
            --batch-size "${BATCH_SIZE}" \
            --samples-per-instance "${SAMPLES_PER_INSTANCE}" \
            --torch-threads "${TORCH_THREADS}" \
            --resume \
            > "${RUN_ROOT}/logs/train_${method}.log" 2>&1 &
        pids+=("$!")
        names+=("${method}")
    done

    failed=0
    for index in "${!pids[@]}"; do
        if wait "${pids[index]}"; then
            echo "[E2 完成] ${names[index]}"
        else
            echo "[E2 失败] ${names[index]}，日志：${RUN_ROOT}/logs/train_${names[index]}.log" >&2
            failed=1
        fi
    done
    if [[ "${failed}" -ne 0 ]]; then
        exit 1
    fi
done

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/summarize_phase1_e2_target_training.py" \
    --methods-dir "${METHODS_DIR}" \
    --teacher-dir "${TEACHER_DIR}" \
    --output-dir "${SUMMARY_DIR}" \
    2>&1 | tee "${RUN_ROOT}/logs/summary.log"

echo "E2 目标场景训练完成：${RUN_ROOT}"
echo "代理验证汇总：${SUMMARY_DIR}/README.md"
echo "注意：本轮只用于结构筛选；最终结论必须使用统一真实 Phase 2+3 配对复核。"
