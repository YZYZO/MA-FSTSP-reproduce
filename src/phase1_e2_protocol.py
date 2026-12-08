"""E2 目标场景训练共用的目标定义与划分诊断。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class E2ObjectiveProtocol:
    """
    固化十种方法共同遵守的 E2 优化目标。

    输入：目标名称、空仓库与均衡策略、真实复核方式。
    输出：可序列化到实验清单的不可变协议。
    逻辑：最终成本是唯一优化目标；负载均衡仅作为行为诊断，不加入奖励。
    """

    primary_objective: str = 'minimize_exact_phase23_total_cost'
    training_reward: str = 'mst_relative_improvement'
    empty_depots_allowed: bool = True
    hard_balance_constraint: bool = False
    balance_penalty_in_reward: bool = False
    exact_validation_required: bool = True
    cost_surrogate_role: str = 'shared_acceleration_only'

    def to_dict(self) -> dict:
        """
        将协议转换为 JSON 可写字典。

        输入：当前协议对象。
        输出：字段名到原生 Python 值的映射。
        逻辑：使用 dataclass 标准展开，避免脚本各自维护重复字段。
        """

        return asdict(self)


E2_OBJECTIVE_PROTOCOL = E2ObjectiveProtocol()


def split_seed(base_seed: int, split_index: int, customer_size: int) -> int:
    """
    为每个数据切分和客户规模生成独立确定种子。

    输入：基础种子、切分序号和客户数。
    输出：该切分专用整数种子。
    逻辑：切分间留出足够偏移，避免训练集与验证集重复使用同一随机流。
    """

    return int(base_seed + split_index * 100_000 + customer_size)


def instance_signature(depots: Sequence, customers: Sequence) -> tuple[str, ...]:
    """
    生成实例身份签名以检查训练/验证完整实例是否重复。

    输入：仓库节点序列和客户节点序列。
    输出：保留角色和顺序的字符串元组。
    逻辑：只检查完整实例重复，不禁止固定路网上不同实例共享少量道路节点。
    """

    return tuple(str(value) for value in list(depots) + list(customers))


def select_instance_paths(dataset_dir: Path, instance_limit: int | None) -> list[Path]:
    """
    选择本轮需要真实复核的实例。

    输入：统一数据集目录和可选实例上限。
    输出：按文件名稳定排序的 NPZ 路径列表。
    逻辑：E2 校准可只取首个实例，正式实验省略上限即可复核全部实例。
    """

    instance_paths = sorted((Path(dataset_dir) / 'instances').glob('*.npz'))
    if instance_limit is None:
        return instance_paths
    if instance_limit <= 0:
        raise ValueError('instance_limit 必须为正整数。')
    return instance_paths[:instance_limit]


def mst_relative_improvement(cost: float, mst_cost: float) -> float:
    """
    把最终配送成本转换为可跨实例比较的训练奖励。

    输入：当前划分真实成本和同实例 MST 真实成本。
    输出：相对 MST 改进比例；正值更好、零与 MST 相同、负值更差。
    逻辑：只对最终成本做尺度归一化，不附加均衡度或活跃仓库数奖励。
    """

    return float((float(mst_cost) - float(cost)) / float(mst_cost))


def partition_diagnostics(assignment: Sequence[int], depot_count: int) -> dict:
    """
    统计客户划分的负载形态，但不改变优化目标。

    输入：按客户顺序排列的仓库下标和仓库总数。
    输出：组规模、空仓库数、最大负载占比与变异系数。
    逻辑：空仓库保留为零计数，以便识别极端塌缩和过度强制均衡。
    """

    assignment_array = np.asarray(assignment, dtype=np.int64)
    group_sizes = np.bincount(assignment_array, minlength=int(depot_count))
    customer_count = int(assignment_array.size)
    mean_size = float(group_sizes.mean())
    coefficient_of_variation = (
        float(group_sizes.std(ddof=0) / mean_size) if mean_size > 0 else 0.0
    )
    return {
        'group_sizes': [int(value) for value in group_sizes],
        'active_depots': int(np.count_nonzero(group_sizes)),
        'empty_depots': int(np.count_nonzero(group_sizes == 0)),
        'max_group_share': (
            float(group_sizes.max() / customer_count) if customer_count > 0 else 0.0
        ),
        'group_size_cv': coefficient_of_variation,
    }
