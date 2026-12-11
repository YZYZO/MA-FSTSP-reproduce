"""E2c 客户数量平衡约束、最小费用流投影和可行邻域工具。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from ortools.graph.python import min_cost_flow

from src.phase1_e2_target import (
    E2FeatureRecord,
    E2PartitionPolicy,
    collate_policy_features,
)


@dataclass(frozen=True)
class BalanceProtocol:
    """
    定义客户数量平衡可行域。

    输入：仓库数和相对平均组规模的允许偏差。
    输出：可为不同客户规模计算整数上下界的不可变协议。
    逻辑：平衡是硬约束，最终优化目标仍然只有 Phase 2+3 总成本。
    """

    depot_count: int = 5
    tolerance: float = 0.5

    def bounds(self, customer_count: int) -> tuple[int, int]:
        """计算整数客户数上下界；输入客户数，输出 `(下限, 上限)`。"""

        average = float(customer_count) / float(self.depot_count)
        lower = int(math.ceil((1.0 - self.tolerance) * average - 1e-9))
        upper = int(math.floor((1.0 + self.tolerance) * average + 1e-9))
        return lower, upper

    def to_dict(self, customer_count: int | None = None) -> dict:
        """导出 JSON 配置；若给出客户数则同时写入实际上下界。"""

        payload = asdict(self)
        if customer_count is not None:
            lower, upper = self.bounds(customer_count)
            payload.update({
                'customer_count': int(customer_count),
                'lower_customers_per_depot': lower,
                'upper_customers_per_depot': upper,
            })
        return payload


def assignment_group_sizes(
    assignment: Sequence[int], depot_count: int
) -> np.ndarray:
    """统计包含空仓库的定长组规模；输入分配和仓库数，输出整数数组。"""

    return np.bincount(
        np.asarray(assignment, dtype=np.int64), minlength=int(depot_count)
    ).astype(np.int64)


def balance_diagnostics(
    assignment: Sequence[int],
    depot_count: int,
    lower_bound: int,
    upper_bound: int,
) -> dict:
    """
    诊断一个划分是否满足客户数量平衡约束。

    输入：分配、仓库数及上下界。
    输出：可行性、组规模、最大占比和变异系数。
    逻辑：所有仓库都纳入统计，因此空仓库会明确违反正下限。
    """

    sizes = assignment_group_sizes(assignment, depot_count)
    customer_count = max(int(sizes.sum()), 1)
    mean_size = float(sizes.mean())
    return {
        'feasible': bool(np.all(sizes >= lower_bound) and np.all(sizes <= upper_bound)),
        'group_sizes': sizes.astype(int).tolist(),
        'active_depots': int(np.count_nonzero(sizes)),
        'empty_depots': int(np.count_nonzero(sizes == 0)),
        'max_group_share': float(sizes.max(initial=0) / customer_count),
        'group_size_cv': (
            float(sizes.std() / mean_size) if mean_size > 0 else 0.0
        ),
        'lower_bound': int(lower_bound),
        'upper_bound': int(upper_bound),
    }


def project_scores_to_balanced_assignment(
    scores: np.ndarray,
    lower_bound: int,
    upper_bound: int,
    *,
    cost_scale: int = 100000,
) -> np.ndarray:
    """
    用最小费用流把客户—仓库分数投影到平衡可行域。

    输入：`[客户数,仓库数]` 分数、每仓下限和上限。
    输出：满足上下界且最大化总分的仓库下标数组。
    逻辑：仓库到汇点弧通过下界流量变换强制接收至少指定数量客户。
    """

    score_array = np.asarray(scores, dtype=np.float64)
    customer_count, depot_count = score_array.shape
    if depot_count * lower_bound > customer_count or depot_count * upper_bound < customer_count:
        raise ValueError('客户数量与仓库组规模上下界不相容。')

    # 每行减去最大分数后转为非负整数费用；该变换不改变最优分配。
    relative_cost = np.max(score_array, axis=1, keepdims=True) - score_array
    integer_cost = np.rint(relative_cost * int(cost_scale)).astype(np.int64)
    # 主费用乘数大于全体客户可能产生的仓库下标差，确保确定性破平不改变主目标。
    tie_break_base = depot_count * customer_count + 1
    integer_cost = integer_cost * tie_break_base
    integer_cost += np.arange(depot_count, dtype=np.int64)[None, :]

    source = 0
    customer_offset = 1
    depot_offset = customer_offset + customer_count
    sink = depot_offset + depot_count
    solver = min_cost_flow.SimpleMinCostFlow()
    assignment_arcs: list[tuple[int, int, int]] = []
    for customer_index in range(customer_count):
        customer_node = customer_offset + customer_index
        solver.add_arc_with_capacity_and_unit_cost(source, customer_node, 1, 0)
        for depot_index in range(depot_count):
            arc_index = solver.add_arc_with_capacity_and_unit_cost(
                customer_node,
                depot_offset + depot_index,
                1,
                int(integer_cost[customer_index, depot_index]),
            )
            assignment_arcs.append((arc_index, customer_index, depot_index))
    for depot_index in range(depot_count):
        solver.add_arc_with_capacity_and_unit_cost(
            depot_offset + depot_index,
            sink,
            int(upper_bound - lower_bound),
            0,
        )

    # 仓库节点的负 supply 等价于每仓预先固定 lower_bound 单位的出流。
    solver.set_node_supply(source, int(customer_count))
    for depot_index in range(depot_count):
        solver.set_node_supply(depot_offset + depot_index, -int(lower_bound))
    solver.set_node_supply(
        sink,
        -int(customer_count) + int(depot_count * lower_bound),
    )
    status = solver.solve()
    if status != solver.OPTIMAL:
        raise RuntimeError(f'平衡最小费用流未得到最优解，状态={status}')

    assignment = np.full(customer_count, -1, dtype=np.int64)
    for arc_index, customer_index, depot_index in assignment_arcs:
        if solver.flow(arc_index) != 1:
            continue
        assignment[customer_index] = depot_index
    return assignment


def balanced_nearest_assignment(
    pair_costs: np.ndarray,
    lower_bound: int,
    upper_bound: int,
) -> np.ndarray:
    """生成容量约束最近仓库基线；输入客户仓库成本，输出平衡分配。"""

    return project_scores_to_balanced_assignment(
        -np.asarray(pair_costs, dtype=np.float64), lower_bound, upper_bound
    )


def repair_assignment_minimum_change(
    assignment: Sequence[int],
    pair_costs: np.ndarray,
    lower_bound: int,
    upper_bound: int,
) -> np.ndarray:
    """
    以最少客户改动优先修复原划分。

    输入：原分配、客户仓库道路成本及平衡上下界。
    输出：满足约束的修复分配。
    逻辑：保留原仓库的奖励大于全部距离次级项总和，先最小化改动数再择近仓库。
    """

    original = np.asarray(assignment, dtype=np.int64)
    costs = np.asarray(pair_costs, dtype=np.float64)
    span = max(float(costs.max() - costs.min()), 1e-9)
    normalized_cost = (costs - costs.min()) / span
    scores = -normalized_cost
    keep_bonus = float(len(original) + 1)
    scores[np.arange(len(original)), original] += keep_bonus
    return project_scores_to_balanced_assignment(
        scores, lower_bound, upper_bound
    )


def assignment_change_fraction(
    original: Sequence[int], projected: Sequence[int]
) -> float:
    """计算投影修改比例；输入两个等长分配，输出不同客户占比。"""

    return float(
        np.mean(
            np.asarray(original, dtype=np.int64)
            != np.asarray(projected, dtype=np.int64)
        )
    )


def generate_feasible_neighbors(
    assignment: Sequence[int],
    *,
    depot_count: int,
    lower_bound: int,
    upper_bound: int,
    seed: int,
    candidate_count: int,
) -> list[np.ndarray]:
    """
    生成保持平衡可行性的 relocate 与 swap 邻域。

    输入：当前可行分配、边界、随机种子和候选数。
    输出：全部满足上下界的邻域分配列表。
    逻辑：relocate 只从高于下限的组移向低于上限的组，swap 天然保持组规模。
    """

    rng = np.random.default_rng(seed)
    base = np.asarray(assignment, dtype=np.int64)
    output = []
    for candidate_index in range(int(candidate_count)):
        candidate = base.copy()
        sizes = assignment_group_sizes(candidate, depot_count)
        if candidate_index % 2 == 0:
            donors = np.flatnonzero(sizes > lower_bound)
            receivers = np.flatnonzero(sizes < upper_bound)
            donor = int(rng.choice(donors))
            receiver_options = receivers[receivers != donor]
            if len(receiver_options) == 0:
                output.append(candidate)
                continue
            receiver = int(rng.choice(receiver_options))
            customer = int(rng.choice(np.flatnonzero(candidate == donor)))
            candidate[customer] = receiver
        else:
            first, second = rng.choice(len(candidate), size=2, replace=False)
            attempts = 0
            while candidate[first] == candidate[second] and attempts < 20:
                first, second = rng.choice(len(candidate), size=2, replace=False)
                attempts += 1
            candidate[first], candidate[second] = candidate[second], candidate[first]
        output.append(candidate)
    return output


def load_policy_models(
    target_run_dir: Path,
    methods: Sequence[str],
    *,
    device: str = 'cpu',
) -> dict[str, E2PartitionPolicy]:
    """
    加载 E2a 十种受控结构检查点。

    输入：目标训练目录、方法名和设备。
    输出：按方法索引的评估模式策略模型。
    逻辑：E2c 仅测试共同约束投影，不在本阶段更新原模型参数。
    """

    models = {}
    for method in methods:
        checkpoint_path = (
            Path(target_run_dir) / 'methods' / method / 'policy.pt'
        )
        payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        hidden_dim = int(payload.get('model_config', {}).get('hidden_dim', 64))
        model = E2PartitionPolicy(method, hidden_dim=hidden_dim)
        model.load_state_dict(payload['state_dict'])
        model.to(torch.device(device)).eval()
        models[method] = model
    return models


def predict_policy_logits(
    models: Mapping[str, E2PartitionPolicy],
    records: Sequence[E2FeatureRecord],
    *,
    device: str = 'cpu',
) -> dict[str, np.ndarray]:
    """
    批量提取十种策略投影前的客户—仓库分数。

    输入：策略模型、同规模特征记录和设备。
    输出：每种方法一个 `[实例,客户,仓库]` NumPy 数组。
    逻辑：DeepMDV 使用其共享兼容性 logits；本轮不宣称等同原序贯约束训练。
    """

    batch = collate_policy_features(records, torch.device(device))
    output = {}
    with torch.no_grad():
        for method, model in models.items():
            output[method] = model.logits(batch).cpu().numpy()
    return output
