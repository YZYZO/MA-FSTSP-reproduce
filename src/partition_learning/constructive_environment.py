"""从空划分开始逐客户构造道路网络客户分区。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Protocol

import numpy as np

from .candidates import Partition, canonical_partition
from .features import group_variable_proxy


class ConstructiveInstance(Protocol):
    """描述构造环境所需的最小实例接口，不包含原始MST客户归属。"""

    depots: tuple[int, ...]
    cities: tuple[int, ...]
    boundary_sizes: dict[int, int]


@dataclass(frozen=True)
class ConstructivePartitionConfig:
    """保存空划分构造过程的组规模、复杂度和客户排序参数。"""

    max_group_ratio: float = 1.35
    complexity_cap_ratio: float = 1.35
    boundary_priority_weight: float = 1.0
    ambiguity_priority_weight: float = 0.35


@dataclass(frozen=True)
class ConstructiveObservation:
    """保存一次构造决策所需的客户、仓库、分配和动作掩码。"""

    customer_features: np.ndarray
    group_features: np.ndarray
    assignment: np.ndarray
    current_customer_index: int
    action_mask: np.ndarray
    step_fraction: float


def _finite_distance(value: float, replacement: float) -> float:
    """把道路查询的非有限值替换为稳定的大距离，返回可比较浮点数。"""
    return float(value) if math.isfinite(value) else float(replacement)


class ConstructivePartitionEnvironment:
    """
    从空分区开始，按固定客户顺序逐步选择所属仓库。

    输入为实例、仓库到客户的道路亲和距离和客户间对称道路距离；输出结构化观测、
    合法动作掩码及最终完整划分。初始化与决策过程不读取实例的原始MST分区。
    """

    def __init__(
        self,
        instance: ConstructiveInstance,
        affinity: Callable[[int, int], float],
        symmetric_road: Callable[[int, int], float],
        config: ConstructivePartitionConfig | None = None,
    ):
        self.instance = instance
        self.config = config or ConstructivePartitionConfig()
        self.depots = tuple(map(int, instance.depots))
        self.customers = tuple(map(int, instance.cities))
        self.boundary_sizes = {
            int(customer): int(instance.boundary_sizes[int(customer)])
            for customer in self.customers
        }
        self.affinity = affinity
        self.symmetric_road = symmetric_road
        self.customer_count = len(self.customers)
        self.depot_count = len(self.depots)
        self.ideal_group_size = self.customer_count / max(self.depot_count, 1)
        self.group_size_cap = max(
            math.ceil(self.ideal_group_size),
            math.ceil(self.ideal_group_size * self.config.max_group_ratio),
        )

        # 道路亲和矩阵只依赖仓库和客户，不含原始MST分组信息。
        raw_affinity = np.asarray([
            [float(self.affinity(depot, customer)) for depot in self.depots]
            for customer in self.customers
        ], dtype=np.float64)
        finite = raw_affinity[np.isfinite(raw_affinity)]
        replacement = 10.0 * float(np.max(finite)) if finite.size else 1e6
        self.affinity_matrix = np.asarray([
            [_finite_distance(value, replacement) for value in row]
            for row in raw_affinity
        ], dtype=np.float64)
        positive = self.affinity_matrix[self.affinity_matrix > 0]
        self.road_scale = max(
            float(np.median(positive)) if positive.size else 1.0,
            1e-9,
        )
        self.maximum_boundary_size = max(self.boundary_sizes.values(), default=1)
        self.customer_order = self._build_customer_order()
        self.complexity_reference = self._balanced_complexity_reference()
        self.complexity_cap = max(
            self.complexity_reference,
            self.complexity_reference * self.config.complexity_cap_ratio,
        )

        # 客户对道路距离按需缓存，避免每个观测重复执行最短路查询。
        self._pair_distance_cache: dict[tuple[int, int], float] = {}
        self.groups: dict[int, list[int]] = {}
        self.assignment_by_customer: dict[int, int] = {}
        self.step_index = 0
        self.reset()

    def _customer_priority(self, customer_index: int) -> tuple[float, float, int]:
        """输入客户下标，输出集合负担优先、道路歧义次优先的稳定排序键。"""
        distances = np.sort(self.affinity_matrix[customer_index])
        nearest = float(distances[0])
        second = float(distances[1]) if len(distances) > 1 else nearest
        ambiguity = (second - nearest) / max(second, 1e-9)
        customer = self.customers[customer_index]
        boundary_ratio = self.boundary_sizes[customer] / max(
            self.maximum_boundary_size,
            1,
        )
        combined = (
            self.config.boundary_priority_weight * boundary_ratio
            - self.config.ambiguity_priority_weight * ambiguity
        )
        return (-combined, ambiguity, customer)

    def _build_customer_order(self) -> tuple[int, ...]:
        """根据集合规模与道路归属歧义生成不依赖MST的固定客户决策顺序。"""
        indices = sorted(
            range(self.customer_count),
            key=self._customer_priority,
        )
        return tuple(self.customers[index] for index in indices)

    def _balanced_complexity_reference(self) -> float:
        """用最小当前复杂度装箱构造独立参考值，输出最大组复杂度。"""
        groups = {depot: [] for depot in self.depots}
        for customer in sorted(
            self.customers,
            key=lambda item: (-self.boundary_sizes[item], item),
        ):
            feasible = [
                depot for depot in self.depots
                if len(groups[depot]) < self.group_size_cap
            ]
            depot = min(
                feasible,
                key=lambda item: (
                    group_variable_proxy(
                        [*groups[item], customer],
                        self.boundary_sizes,
                    ),
                    len(groups[item]),
                    item,
                ),
            )
            groups[depot].append(customer)
        return max(
            group_variable_proxy(group, self.boundary_sizes)
            for group in groups.values()
        )

    def _pair_distance(self, first: int, second: int) -> float:
        """输入两个客户，输出缓存后的对称道路距离。"""
        key = (min(first, second), max(first, second))
        if key not in self._pair_distance_cache:
            value = float(self.symmetric_road(first, second))
            self._pair_distance_cache[key] = _finite_distance(
                value,
                10.0 * self.road_scale,
            )
        return self._pair_distance_cache[key]

    def _group_compactness(self, members: Iterable[int]) -> float:
        """输入仓库组客户，输出归一化平均成对道路距离。"""
        values = list(members)
        if len(values) < 2:
            return 0.0
        distances = [
            self._pair_distance(first, second)
            for index, first in enumerate(values)
            for second in values[index + 1:]
        ]
        return float(np.mean(distances) / self.road_scale)

    def _action_mask(self) -> np.ndarray:
        """根据组规模、复杂度和空组预留约束返回当前客户的仓库动作掩码。"""
        if self.done:
            return np.zeros(self.depot_count, dtype=bool)
        customer = self.current_customer
        remaining_after = self.customer_count - self.step_index - 1
        mask = np.zeros(self.depot_count, dtype=bool)
        for depot_index, depot in enumerate(self.depots):
            members = self.groups[depot]
            if len(members) >= self.group_size_cap:
                continue
            proposed = [*members, customer]
            if group_variable_proxy(proposed, self.boundary_sizes) > self.complexity_cap:
                continue
            empty_after = sum(
                1
                for candidate_depot in self.depots
                if not self.groups[candidate_depot]
                and candidate_depot != depot
            )
            if remaining_after < empty_after:
                continue
            capacity_after = sum(
                self.group_size_cap
                - len(self.groups[candidate_depot])
                - int(candidate_depot == depot)
                for candidate_depot in self.depots
            )
            if capacity_after < remaining_after:
                continue
            mask[depot_index] = True
        return mask

    def _customer_features(self) -> np.ndarray:
        """输出全部客户的分配、集合规模和各仓库道路亲和特征。"""
        rows = []
        current = None if self.done else self.current_customer
        for customer_index, customer in enumerate(self.customers):
            assigned_depot = self.assignment_by_customer.get(customer)
            assigned_index = (
                self.depots.index(assigned_depot)
                if assigned_depot is not None
                else -1
            )
            normalized_affinity = np.log1p(
                self.affinity_matrix[customer_index] / self.road_scale
            )
            rows.append([
                float(assigned_depot is not None),
                assigned_index / max(self.depot_count - 1, 1),
                math.log1p(self.boundary_sizes[customer])
                / max(math.log1p(self.maximum_boundary_size), 1.0),
                float(customer == current),
                *normalized_affinity.tolist(),
            ])
        return np.asarray(rows, dtype=np.float32)

    def _group_features(self) -> np.ndarray:
        """输出每个仓库当前规模、集合复杂度、道路代价和紧凑度特征。"""
        total_boundary = max(sum(self.boundary_sizes.values()), 1)
        rows = []
        customer_to_index = {
            customer: index for index, customer in enumerate(self.customers)
        }
        for depot_index, depot in enumerate(self.depots):
            members = self.groups[depot]
            affinity_values = [
                self.affinity_matrix[customer_to_index[customer], depot_index]
                for customer in members
            ]
            rows.append([
                len(members) / max(self.ideal_group_size, 1.0),
                len(members) / max(self.group_size_cap, 1),
                group_variable_proxy(members, self.boundary_sizes)
                / max(self.complexity_cap, 1.0),
                sum(self.boundary_sizes[customer] for customer in members)
                / total_boundary,
                float(np.mean(affinity_values) / self.road_scale)
                if affinity_values else 0.0,
                float(np.max(affinity_values) / self.road_scale)
                if affinity_values else 0.0,
                self._group_compactness(members),
                float(not members),
            ])
        return np.asarray(rows, dtype=np.float32)

    @property
    def done(self) -> bool:
        """返回所有客户是否已经完成唯一分配。"""
        return self.step_index >= self.customer_count

    @property
    def current_customer(self) -> int:
        """返回当前待分配客户；完成后调用属于非法状态。"""
        if self.done:
            raise RuntimeError("所有客户已经完成分配。")
        return self.customer_order[self.step_index]

    @property
    def partial_partition(self) -> Partition:
        """返回当前可能未完成的规范化仓库分区。"""
        return canonical_partition(self.groups, self.depots)

    def observation(self) -> ConstructiveObservation:
        """返回当前构造状态的结构化观测。"""
        assignment = np.full(self.customer_count, -1, dtype=np.int64)
        for customer_index, customer in enumerate(self.customers):
            depot = self.assignment_by_customer.get(customer)
            if depot is not None:
                assignment[customer_index] = self.depots.index(depot)
        return ConstructiveObservation(
            customer_features=self._customer_features(),
            group_features=self._group_features(),
            assignment=assignment,
            current_customer_index=(
                -1
                if self.done
                else self.customers.index(self.current_customer)
            ),
            action_mask=self._action_mask(),
            step_fraction=self.step_index / max(self.customer_count, 1),
        )

    def reset(self) -> ConstructiveObservation:
        """清空全部客户归属并返回初始观测。"""
        self.groups = {depot: [] for depot in self.depots}
        self.assignment_by_customer = {}
        self.step_index = 0
        return self.observation()

    def step(self, depot: int) -> tuple[ConstructiveObservation, bool, dict[str, object]]:
        """把当前客户分配给指定仓库，返回新观测、完成标志和动作信息。"""
        if self.done:
            raise RuntimeError("构造已经完成，不能继续分配客户。")
        depot = int(depot)
        if depot not in self.depots:
            raise ValueError(f"未知仓库：{depot}")
        depot_index = self.depots.index(depot)
        mask = self._action_mask()
        if not bool(mask[depot_index]):
            raise ValueError(f"当前客户不能分配给仓库：{depot}")
        customer = self.current_customer
        self.groups[depot].append(customer)
        self.assignment_by_customer[customer] = depot
        self.step_index += 1
        info = {
            "customer": customer,
            "depot": depot,
            "step_index": self.step_index,
        }
        return self.observation(), self.done, info

    def final_partition(self) -> Partition:
        """在构造完成后返回客户完整且不重复的规范化分区。"""
        if not self.done:
            raise RuntimeError("客户尚未全部分配，不能导出最终分区。")
        assigned = [
            customer
            for depot in self.depots
            for customer in self.groups[depot]
        ]
        if len(assigned) != self.customer_count or set(assigned) != set(self.customers):
            raise RuntimeError("最终分区没有恰好覆盖全部客户。")
        return canonical_partition(self.groups, self.depots)
