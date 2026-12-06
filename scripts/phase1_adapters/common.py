"""外部论文适配器共用的轻量文件协议；兼容 Python 3.8。"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np


def build_common_parser(description):
    """
    构造所有论文适配器一致的命令行接口。

    输入：方法适配器说明文本。
    输出：包含仓库、实例、输出、种子和检查点参数的解析器。
    逻辑：主运行器无需了解论文原生 CLI，只调用这五个稳定参数。
    """

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--paper-root', type=Path, required=True)
    parser.add_argument('--instance', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path, default=None)
    return parser


def load_partition_instance(path):
    """
    读取主仓库生成的统一 NPZ 实例。

    输入：实例文件路径。
    输出：只含 NumPy 数组、Python 标量和字典的映射。
    逻辑：禁用 pickle，使旧论文环境不依赖主仓库类定义。
    """

    with np.load(Path(path), allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata_json'].item()))
        return {
            'instance_id': metadata['instance_id'],
            'road_network': metadata['road_network'],
            'depot_count': int(metadata['depot_count']),
            'drone_count': int(metadata['drone_count']),
            'drone_limit': float(metadata['drone_limit']),
            'drone_speed': float(metadata['drone_speed']),
            'theta': tuple(float(value) for value in metadata['theta']),
            'metadata': dict(metadata.get('metadata', {})),
            'node_ids': archive['node_ids'].copy(),
            'coordinates': archive['coordinates'].astype(np.float32),
            'truck_distance': archive['truck_distance'].astype(np.float32),
            'drone_distance': archive['drone_distance'].astype(np.float32),
        }


def normalize_coordinates(coordinates):
    """
    将经纬度坐标按当前实例缩放到零至一。

    输入：形状为 [节点数, 2] 的坐标数组。
    输出：逐坐标轴归一化后的 float32 数组。
    逻辑：仅作为论文原生欧氏坐标输入，真实路网矩阵仍单独保留。
    """

    coordinates = np.asarray(coordinates, dtype=np.float32)
    lower = coordinates.min(axis=0, keepdims=True)
    span = coordinates.max(axis=0, keepdims=True) - lower
    span[span == 0] = 1.0
    return (coordinates - lower) / span


def normalize_distance_matrix(distance_matrix):
    """
    用矩阵内最大有限值缩放距离，同时保持方向性。

    输入：方形距离矩阵。
    输出：float32 归一化矩阵与恢复原尺度所需的比例。
    逻辑：不进行转置或对称化，适合支持非对称输入的论文模型。
    """

    matrix = np.asarray(distance_matrix, dtype=np.float32)
    scale = float(np.max(matrix))
    if scale <= 0:
        scale = 1.0
    return matrix / scale, scale


def seed_everything(seed):
    """
    固定 Python、NumPy 以及可用时的 PyTorch 随机状态。

    输入：整数随机种子。
    输出：无。
    逻辑：延迟导入 torch，避免不依赖 PyTorch 的适配器因此失败。
    """

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_partition_prediction(
    path,
    method,
    instance_id,
    assignment,
    started_at,
    predicted_objective=None,
    seed=None,
    metadata=None,
):
    """
    写出主仓库可以直接验证和真实复核的划分 JSON。

    输入：方法、实例、客户归属、推理起点及可选原生目标和说明。
    输出：统一 prediction.json。
    逻辑：推理时间在写文件前计算，assignment 强制转换为普通整数列表。
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema_version': 1,
        'method': str(method),
        'instance_id': str(instance_id),
        'assignment': [int(value) for value in assignment],
        'inference_seconds': float(time.perf_counter() - started_at),
        'predicted_objective': (
            None if predicted_objective is None else float(predicted_objective)
        ),
        'seed': None if seed is None else int(seed),
        'metadata': dict(metadata or {}),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
