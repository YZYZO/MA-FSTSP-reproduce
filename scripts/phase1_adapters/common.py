"""外部论文适配器共用的轻量文件协议；兼容 Python 3.8。"""

from __future__ import annotations

import argparse
import inspect
import itertools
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


def split_depot_delimited_routes(sequence, depot_token=0):
    """
    将单仓库 CVRP 解码序列切分为若干客户簇。

    输入：包含重复仓库标记的节点序列，以及仓库标记值。
    输出：按出现顺序排列的非空客户下标列表。
    逻辑：每次遇到仓库标记结束当前路线；首尾连续仓库不会产生空簇。
    """

    routes = []
    current = []
    for node in sequence:
        node = int(node)
        if node == int(depot_token):
            if current:
                routes.append(current)
                current = []
        else:
            current.append(node)
    if current:
        routes.append(current)
    return routes


def balance_route_count(routes, group_count):
    """
    将论文解码器给出的路线数确定性整理为指定簇数。

    输入：客户下标路线列表和目标簇数。
    输出：恰含 group_count 个簇且客户集合不变的路线列表。
    逻辑：路线过多时把最小簇并入当前最小簇；路线不足时反复二分最大簇。
    """

    groups = [list(route) for route in routes if route]
    while len(groups) > group_count:
        smallest_index = min(range(len(groups)), key=lambda index: len(groups[index]))
        smallest = groups.pop(smallest_index)
        target_index = min(range(len(groups)), key=lambda index: len(groups[index]))
        groups[target_index].extend(smallest)
    while len(groups) < group_count:
        largest_index = max(range(len(groups)), key=lambda index: len(groups[index]))
        largest = groups.pop(largest_index)
        cut = max(1, len(largest) // 2)
        groups.insert(largest_index, largest[:cut])
        groups.insert(largest_index + 1, largest[cut:])
    return groups


def match_groups_to_depots(groups, instance, customer_index_base=0):
    """
    用真实有向道路往返代价把无标签客户簇匹配到五个仓库。

    输入：客户簇、统一实例，以及簇内客户下标的起始编号。
    输出：按原客户顺序排列的仓库下标，以及采用的簇到仓库映射。
    逻辑：枚举至多 5! 个一一映射，最小化每个簇客户与对应仓库的双向道路代价和。
    """

    depot_count = int(instance['depot_count'])
    if len(groups) != depot_count:
        raise ValueError('客户簇数量必须与仓库数量一致。')
    truck_distance = np.asarray(instance['truck_distance'], dtype=np.float64)
    costs = np.zeros((len(groups), depot_count), dtype=np.float64)
    for group_index, group in enumerate(groups):
        customer_indices = [int(value) - int(customer_index_base) for value in group]
        node_indices = [depot_count + value for value in customer_indices]
        for depot_index in range(depot_count):
            costs[group_index, depot_index] = sum(
                truck_distance[depot_index, node_index]
                + truck_distance[node_index, depot_index]
                for node_index in node_indices
            )

    best_permutation = min(
        itertools.permutations(range(depot_count)),
        key=lambda permutation: sum(
            costs[group_index, depot_index]
            for group_index, depot_index in enumerate(permutation)
        ),
    )
    assignment = np.full(
        len(instance['coordinates']) - depot_count,
        -1,
        dtype=np.int64,
    )
    for group_index, depot_index in enumerate(best_permutation):
        for value in groups[group_index]:
            assignment[int(value) - int(customer_index_base)] = int(depot_index)
    if np.any(assignment < 0):
        raise RuntimeError('簇到仓库转换没有覆盖全部客户。')
    return assignment.tolist(), [int(value) for value in best_permutation]


def assignment_from_multidepot_sequence(sequence, depot_count, customer_count):
    """
    从多仓库路径序列恢复每个客户的出发仓库。

    输入：包含仓库和客户节点的路径、仓库数与客户数。
    输出：按客户原顺序排列的仓库下标。
    逻辑：扫描路径并记住最近一次仓库节点；客户节点归属于该仓库。
    """

    assignment = np.full(int(customer_count), -1, dtype=np.int64)
    current_depot = 0
    for node in sequence:
        node = int(node)
        if node < int(depot_count):
            current_depot = node
        else:
            customer_index = node - int(depot_count)
            if 0 <= customer_index < int(customer_count):
                assignment[customer_index] = current_depot
    if np.any(assignment < 0):
        raise RuntimeError('多仓库序列没有覆盖全部客户。')
    return assignment.tolist()


def assignment_from_parallel_actions(actions, depot_count, customer_count):
    """
    从并行多智能体动作张量恢复客户归属。

    输入：形状为 [智能体, 解码步] 的动作，以及仓库数和客户数。
    输出：按客户原顺序排列的智能体/仓库下标。
    逻辑：动作中小于仓库数的是仓库占位符，其余节点只会被一个智能体首次服务。
    """

    action_array = np.asarray(actions, dtype=np.int64)
    assignment = np.full(int(customer_count), -1, dtype=np.int64)
    for agent_index in range(min(int(depot_count), action_array.shape[0])):
        for node in action_array[agent_index].reshape(-1):
            customer_index = int(node) - int(depot_count)
            if 0 <= customer_index < int(customer_count):
                assignment[customer_index] = agent_index
    if np.any(assignment < 0):
        raise RuntimeError('并行动作没有覆盖全部客户。')
    return assignment.tolist()


def load_trusted_lightning_checkpoint(model_class, checkpoint, **load_kwargs):
    """
    兼容 PyTorch 2.6 与旧 Lightning，加载来源可信的官方完整检查点。

    输入：Lightning 模型类、检查点路径和 load_from_checkpoint 参数。
    输出：恢复完成的 Lightning 模型。
    逻辑：只在同步加载期间令 torch.load 使用 weights_only=False，随后立即恢复原函数；
    这样既不会把参数误传给模型构造器，也不会影响同进程后续加载。
    """

    import torch

    original_torch_load = torch.load
    supports_weights_only = 'weights_only' in inspect.signature(torch.load).parameters
    if not supports_weights_only:
        return model_class.load_from_checkpoint(str(checkpoint), **load_kwargs)

    def trusted_torch_load(*args, **kwargs):
        """在当前官方检查点加载调用中显式关闭仅权重反序列化。"""

        kwargs['weights_only'] = False
        return original_torch_load(*args, **kwargs)

    torch.load = trusted_torch_load
    try:
        return model_class.load_from_checkpoint(str(checkpoint), **load_kwargs)
    finally:
        torch.load = original_torch_load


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
