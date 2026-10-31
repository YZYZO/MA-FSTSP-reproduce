"""生成、评分并筛选不以MST客户归属为起点的完整划分。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .candidates import Partition, canonical_partition, partition_key
from .constructive_environment import (
    ConstructivePartitionConfig,
    ConstructivePartitionEnvironment,
)
from .features import group_variable_proxy
from .partition_algorithms import _anchored_graph_partition


CONSTRUCTIVE_FAMILIES = (
    "road_nearest",
    "balanced_min_cost",
    "road_region_growing",
    "road_sweep",
    "road_graph_partition",
    "balanced_random",
    "autoregressive_random",
)


@dataclass(frozen=True)
class ConstructiveCandidate:
    """保存一个从零构造的完整划分及其生成方法元数据。"""

    name: str
    family: str
    partition: Partition
    parameters: tuple[tuple[str, object], ...]


def _balanced_capacities(
    customer_count: int,
    depots: tuple[int, ...],
    random_state: np.random.Generator,
) -> dict[int, int]:
    """随机轮换余数仓库，返回总和等于客户数的均衡容量。"""
    quotient, remainder = divmod(customer_count, len(depots))
    order = list(map(int, random_state.permutation(depots)))
    return {
        depot: quotient + int(depot in order[:remainder])
        for depot in depots
    }


def _groups_from_labels(
    depots: tuple[int, ...],
    customers: tuple[int, ...],
    labels: Sequence[int],
) -> Partition:
    """输入客户对应的仓库下标，输出规范化完整分区。"""
    groups = {depot: [] for depot in depots}
    for customer, label in zip(customers, labels):
        groups[depots[int(label)]].append(customer)
    return canonical_partition(groups, depots)


def _road_nearest_partition(
    depots: tuple[int, ...],
    customers: tuple[int, ...],
    affinity_matrix: np.ndarray,
    random_state: np.random.Generator,
    *,
    noise: float,
) -> Partition:
    """按带容量道路亲和代价贪心分配客户，返回近仓库划分。"""
    capacities = _balanced_capacities(len(customers), depots, random_state)
    noisy = affinity_matrix * np.exp(
        random_state.normal(0.0, noise, size=affinity_matrix.shape)
    )
    regret = np.partition(noisy, 1, axis=1)[:, 1] - np.min(noisy, axis=1)
    order = np.argsort(-regret)
    labels = np.full(len(customers), -1, dtype=np.int32)
    used = {depot: 0 for depot in depots}
    for customer_index in order:
        valid = [
            depot_index for depot_index, depot in enumerate(depots)
            if used[depot] < capacities[depot]
        ]
        depot_index = min(valid, key=lambda index: noisy[customer_index, index])
        labels[customer_index] = depot_index
        used[depots[depot_index]] += 1
    return _groups_from_labels(depots, customers, labels)


def _balanced_min_cost_partition(
    depots: tuple[int, ...],
    customers: tuple[int, ...],
    affinity_matrix: np.ndarray,
    random_state: np.random.Generator,
    *,
    noise: float,
) -> Partition:
    """用等容量线性指派最小化带扰动道路成本，返回全局均衡划分。"""
    capacities = _balanced_capacities(len(customers), depots, random_state)
    slots = [
        depot_index
        for depot_index, depot in enumerate(depots)
        for _ in range(capacities[depot])
    ]
    costs = affinity_matrix[:, slots] * np.exp(
        random_state.normal(0.0, noise, size=(len(customers), len(slots)))
    )
    customer_indices, slot_indices = linear_sum_assignment(costs)
    labels = np.full(len(customers), -1, dtype=np.int32)
    for customer_index, slot_index in zip(customer_indices, slot_indices):
        labels[int(customer_index)] = int(slots[int(slot_index)])
    return _groups_from_labels(depots, customers, labels)


def _region_growing_partition(
    depots: tuple[int, ...],
    customers: tuple[int, ...],
    boundary_sizes: dict[int, int],
    affinity_matrix: np.ndarray,
    symmetric_road: Callable[[int, int], float],
    random_state: np.random.Generator,
    *,
    load_weight: float,
    complexity_weight: float,
    noise: float,
) -> Partition:
    """从各仓库独立种子沿客户道路邻域扩张，返回均衡区域生长划分。"""
    capacities = _balanced_capacities(len(customers), depots, random_state)
    groups = {depot: [] for depot in depots}
    depot_indices, seed_indices = linear_sum_assignment(affinity_matrix.T)
    unassigned = set(customers)
    for depot_index, seed_index in zip(depot_indices, seed_indices):
        depot = depots[int(depot_index)]
        seed = customers[int(seed_index)]
        groups[depot].append(seed)
        unassigned.remove(seed)
    customer_index = {customer: index for index, customer in enumerate(customers)}
    scale = max(float(np.median(affinity_matrix)), 1e-9)
    while unassigned:
        choices = []
        for depot_index, depot in enumerate(depots):
            if len(groups[depot]) >= capacities[depot]:
                continue
            for customer in unassigned:
                link = min(
                    float(symmetric_road(node, customer))
                    for node in [depot, *groups[depot]]
                )
                size_pressure = len(groups[depot]) / max(capacities[depot], 1)
                complexity = group_variable_proxy(
                    [*groups[depot], customer],
                    boundary_sizes,
                )
                score = (
                    link / scale
                    + 0.15
                    * affinity_matrix[customer_index[customer], depot_index]
                    / scale
                    + load_weight * size_pressure
                    + complexity_weight * math.log1p(complexity)
                    + random_state.normal(0.0, noise)
                )
                choices.append((score, depot, customer))
        _, depot, customer = min(choices)
        groups[depot].append(customer)
        unassigned.remove(customer)
    return canonical_partition(groups, depots)


def _sweep_partition(
    depots: tuple[int, ...],
    customers: tuple[int, ...],
    affinity_matrix: np.ndarray,
    coordinates: dict[int, tuple[float, float]],
    random_state: np.random.Generator,
    *,
    rotation: float,
    reverse: bool,
) -> Partition:
    """围绕仓库质心按极角切分均衡客户簇，并将簇最优匹配到仓库。"""
    center_x = float(np.mean([coordinates[depot][0] for depot in depots]))
    center_y = float(np.mean([coordinates[depot][1] for depot in depots]))
    angles = np.asarray([
        (math.atan2(
            coordinates[customer][1] - center_y,
            coordinates[customer][0] - center_x,
        ) - rotation) % (2.0 * math.pi)
        for customer in customers
    ])
    order = np.argsort(angles)
    if reverse:
        order = order[::-1]
    capacities = _balanced_capacities(len(customers), depots, random_state)
    sizes = sorted(capacities.values(), reverse=True)
    clusters, offset = [], 0
    for size in sizes:
        clusters.append(order[offset:offset + size])
        offset += size
    matching_cost = np.asarray([
        [float(np.sum(affinity_matrix[cluster, depot_index])) for cluster in clusters]
        for depot_index in range(len(depots))
    ])
    depot_indices, cluster_indices = linear_sum_assignment(matching_cost)
    labels = np.full(len(customers), -1, dtype=np.int32)
    for depot_index, cluster_index in zip(depot_indices, cluster_indices):
        labels[clusters[int(cluster_index)]] = int(depot_index)
    return _groups_from_labels(depots, customers, labels)


def _balanced_random_partition(
    depots: tuple[int, ...],
    customers: tuple[int, ...],
    random_state: np.random.Generator,
) -> Partition:
    """随机打乱客户后按均衡容量切分，返回无道路启发的探索划分。"""
    capacities = _balanced_capacities(len(customers), depots, random_state)
    shuffled = list(map(int, random_state.permutation(customers)))
    groups, offset = {}, 0
    for depot in depots:
        size = capacities[depot]
        groups[depot] = shuffled[offset:offset + size]
        offset += size
    return canonical_partition(groups, depots)


def _autoregressive_random_partition(
    instance: Any,
    affinity: Callable[[int, int], float],
    symmetric_road: Callable[[int, int], float],
    random_state: np.random.Generator,
    *,
    temperature: float,
    load_weight: float,
) -> Partition:
    """从空状态按道路距离与负载偏置随机采样合法仓库动作。"""
    environment = ConstructivePartitionEnvironment(
        instance,
        affinity,
        symmetric_road,
        config=ConstructivePartitionConfig(
            max_group_ratio=1.35,
            complexity_cap_ratio=1.50,
        ),
    )
    environment.reset()
    customer_index = {
        customer: index for index, customer in enumerate(environment.customers)
    }
    while not environment.done:
        observation = environment.observation()
        valid_indices = np.flatnonzero(observation.action_mask)
        current_index = customer_index[environment.current_customer]
        road = environment.affinity_matrix[current_index, valid_indices]
        load = np.asarray([
            len(environment.groups[environment.depots[index]])
            / max(environment.ideal_group_size, 1.0)
            for index in valid_indices
        ])
        logits = -road / (environment.road_scale * max(temperature, 1e-3))
        logits -= load_weight * load
        logits -= np.max(logits)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities)
        selected = int(random_state.choice(valid_indices, p=probabilities))
        environment.step(environment.depots[selected])
    return environment.final_partition()


def generate_constructive_candidates(
    instance: Any,
    affinity: Callable[[int, int], float],
    symmetric_road: Callable[[int, int], float],
    coordinates: dict[int, tuple[float, float]],
    *,
    candidate_count: int,
    random_seed: int,
) -> list[ConstructiveCandidate]:
    """
    用七类方法生成指定数量的去重完整划分。

    输入不读取MST客户归属；输出按方法族轮询生成的候选，允许道路和随机参数变化。
    """
    depots = tuple(map(int, instance.depots))
    customers = tuple(map(int, instance.cities))
    boundary_sizes = {
        int(customer): int(instance.boundary_sizes[int(customer)])
        for customer in customers
    }
    random_state = np.random.default_rng(random_seed)
    affinity_matrix = np.asarray([
        [float(affinity(depot, customer)) for depot in depots]
        for customer in customers
    ], dtype=np.float64)
    finite = affinity_matrix[np.isfinite(affinity_matrix)]
    replacement = 10.0 * float(np.max(finite)) if finite.size else 1e6
    affinity_matrix[~np.isfinite(affinity_matrix)] = replacement
    empty_depots = {depot: () for depot in depots}
    candidates: list[ConstructiveCandidate] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    attempts = 0
    while len(candidates) < candidate_count and attempts < candidate_count * 30:
        family = CONSTRUCTIVE_FAMILIES[attempts % len(CONSTRUCTIVE_FAMILIES)]
        variant = attempts // len(CONSTRUCTIVE_FAMILIES)
        if family == "road_nearest":
            noise = min(0.02 + 0.015 * variant, 0.35)
            parameters = {"noise": noise}
            partition = _road_nearest_partition(
                depots, customers, affinity_matrix, random_state, noise=noise
            )
        elif family == "balanced_min_cost":
            noise = min(0.01 + 0.012 * variant, 0.30)
            parameters = {"noise": noise}
            partition = _balanced_min_cost_partition(
                depots, customers, affinity_matrix, random_state, noise=noise
            )
        elif family == "road_region_growing":
            load_weight = float(random_state.uniform(0.05, 0.80))
            complexity_weight = float(random_state.uniform(0.0, 0.04))
            noise = float(random_state.uniform(0.0, 0.12))
            parameters = {
                "load_weight": load_weight,
                "complexity_weight": complexity_weight,
                "noise": noise,
            }
            partition = _region_growing_partition(
                depots,
                customers,
                boundary_sizes,
                affinity_matrix,
                symmetric_road,
                random_state,
                load_weight=load_weight,
                complexity_weight=complexity_weight,
                noise=noise,
            )
        elif family == "road_sweep":
            rotation = float(random_state.uniform(0.0, 2.0 * math.pi))
            reverse = bool(variant % 2)
            parameters = {"rotation": rotation, "reverse": reverse}
            partition = _sweep_partition(
                depots,
                customers,
                affinity_matrix,
                coordinates,
                random_state,
                rotation=rotation,
                reverse=reverse,
            )
        elif family == "road_graph_partition":
            neighbors = int(random_state.integers(3, min(13, len(customers))))
            cut_weight = float(np.exp(random_state.uniform(math.log(0.1), math.log(2.0))))
            tolerance = float(random_state.uniform(0.10, 0.35))
            parameters = {
                "neighbors": neighbors,
                "cut_weight": cut_weight,
                "imbalance_tolerance": tolerance,
            }
            partition = _anchored_graph_partition(
                empty_depots,
                customers,
                boundary_sizes,
                affinity,
                symmetric_road,
                neighbors=neighbors,
                cut_weight=cut_weight,
                imbalance_tolerance=tolerance,
            )
        elif family == "balanced_random":
            parameters = {"variant": variant}
            partition = _balanced_random_partition(depots, customers, random_state)
        else:
            temperature = float(random_state.uniform(0.35, 2.0))
            load_weight = float(random_state.uniform(0.2, 1.5))
            parameters = {
                "temperature": temperature,
                "load_weight": load_weight,
            }
            partition = _autoregressive_random_partition(
                instance,
                affinity,
                symmetric_road,
                random_state,
                temperature=temperature,
                load_weight=load_weight,
            )
        key = partition_key(partition, depots)
        if key not in seen:
            seen.add(key)
            candidates.append(ConstructiveCandidate(
                name=f"scratch_{family}_{variant:03d}",
                family=family,
                partition=partition,
                parameters=tuple(sorted(parameters.items())),
            ))
        attempts += 1
    return candidates


def assignment_vector(
    partition: Partition,
    customers: Sequence[int],
) -> np.ndarray:
    """输入完整划分和客户顺序，输出与GNN缓存一致的仓库顺序下标。"""
    depot_index = {depot: index for index, depot in enumerate(partition)}
    owner = {
        customer: depot_index[depot]
        for depot, members in partition.items()
        for customer in members
    }
    return np.asarray([owner[int(customer)] for customer in customers], dtype=np.int64)


def minimum_hamming_distance(
    assignment: np.ndarray,
    references: Sequence[np.ndarray],
) -> float:
    """返回一个客户归属向量到参考集合的最小归一化Hamming距离。"""
    if not references:
        return 1.0
    return float(min(np.mean(assignment != reference) for reference in references))


def structural_metrics(
    partition: Partition,
    boundary_sizes: dict[int, int],
    affinity: Callable[[int, int], float],
) -> dict[str, float]:
    """计算候选的规模、集合复杂度和仓库道路亲和摘要。"""
    sizes = np.asarray([len(group) for group in partition.values()], dtype=np.float64)
    complexities = np.asarray([
        group_variable_proxy(group, boundary_sizes)
        for group in partition.values()
    ], dtype=np.float64)
    road = np.asarray([
        affinity(depot, customer)
        for depot, group in partition.items()
        for customer in group
    ], dtype=np.float64)
    return {
        "size_std": float(np.std(sizes)),
        "size_max_ratio": float(np.max(sizes) / max(np.mean(sizes), 1.0)),
        "complexity_sum": float(np.sum(complexities)),
        "complexity_max": float(np.max(complexities)),
        "complexity_imbalance": float(np.std(complexities) / max(np.mean(complexities), 1.0)),
        "road_affinity_mean": float(np.mean(road)),
        "road_affinity_max": float(np.max(road)),
    }


def score_constructive_candidates(
    candidates: Sequence[ConstructiveCandidate],
    bundle: Any,
    existing_assignments: Sequence[np.ndarray],
    *,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """批量调用三角色监督代理，并附加训练分布距离与结构指标。"""
    baseline_output = bundle.predict(
        bundle.instance.partition,
        kind="stay",
    )
    baseline_time = max(
        float(baseline_output["prediction"]["downstream_total_seconds"]),
        1e-9,
    )
    rows: list[dict[str, Any]] = []
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        outputs = bundle.predict_many(
            [candidate.partition for candidate in batch],
            kinds=["scratch_constructive"] * len(batch),
            strengths=[1.0] * len(batch),
        )
        for candidate, output in zip(batch, outputs):
            assignment = assignment_vector(
                candidate.partition,
                bundle.instance.cities,
            )
            prediction = output["prediction"]
            uncertainty = output["uncertainty"]
            metrics = structural_metrics(
                candidate.partition,
                bundle.instance.boundary_sizes,
                lambda depot, customer: float(
                    bundle.predictors["numeric"].context["truck"].query(depot, customer)
                    + bundle.predictors["numeric"].context["truck"].query(customer, depot)
                ),
            )
            rows.append({
                "name": candidate.name,
                "family": candidate.family,
                "partition": candidate.partition,
                "parameters": dict(candidate.parameters),
                "prediction": prediction,
                "uncertainty": uncertainty,
                "assignment": assignment,
                "existing_hamming_distance": minimum_hamming_distance(
                    assignment,
                    existing_assignments,
                ),
                "predicted_time_saving": (
                    baseline_time - float(prediction["downstream_total_seconds"])
                ) / baseline_time,
                **metrics,
            })
    return rows


def _selection_matrix(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    """把预测、风险、不确定性和结构覆盖指标转换为标准化选择矩阵。"""
    matrix = np.asarray([
        [
            row["predicted_time_saving"],
            row["prediction"]["cost_change_ratio"],
            row["prediction"].get(
                "cost_feasible_probability_10pct",
                row["prediction"]["cost_feasible_probability"],
            ),
            row["uncertainty"]["numeric"]["downstream_total_seconds"],
            row["uncertainty"]["numeric"]["final_cost"],
            row["existing_hamming_distance"],
            row["size_std"],
            math.log1p(row["complexity_max"]),
            row["complexity_imbalance"],
            math.log1p(row["road_affinity_mean"]),
        ]
        for row in rows
    ], dtype=np.float64)
    mean = np.mean(matrix, axis=0)
    scale = np.std(matrix, axis=0)
    scale[scale < 1e-9] = 1.0
    return (matrix - mean) / scale


def select_constructive_candidates(
    rows: Sequence[dict[str, Any]],
    customers: Sequence[int],
    *,
    selection_count: int,
) -> list[dict[str, Any]]:
    """
    先覆盖每个算法族，再用预测空间和划分Hamming距离执行最远点筛选。

    输入为已评分候选；输出兼顾方法、训练分布距离、不确定性和性能覆盖的子集。
    """
    if selection_count >= len(rows):
        return list(rows)
    matrix = _selection_matrix(rows)
    assignments = [np.asarray(row["assignment"]) for row in rows]
    uncertainty = np.asarray([
        row["uncertainty"]["numeric"]["downstream_total_seconds"]
        + row["uncertainty"]["numeric"]["final_cost"]
        for row in rows
    ])
    uncertainty = (uncertainty - np.min(uncertainty)) / max(
        float(np.ptp(uncertainty)),
        1e-9,
    )
    ood = np.asarray([row["existing_hamming_distance"] for row in rows])
    selected: list[int] = []

    # 每个生成族优先保留一个兼顾分布外程度和代理不确定性的候选。
    for family in CONSTRUCTIVE_FAMILIES:
        indices = [index for index, row in enumerate(rows) if row["family"] == family]
        if indices and len(selected) < selection_count:
            selected.append(max(indices, key=lambda index: ood[index] + uncertainty[index]))

    # 额外固定保留预测可行候选中的最佳时间方案，避免只选择困难异常样本。
    feasible = [
        index for index, row in enumerate(rows)
        if row["prediction"].get(
            "cost_feasible_probability_10pct",
            row["prediction"]["cost_feasible_probability"],
        ) >= 0.70
    ]
    if feasible and len(selected) < selection_count:
        best = max(feasible, key=lambda index: rows[index]["predicted_time_saving"])
        if best not in selected:
            selected.append(best)

    while len(selected) < selection_count:
        remaining = [index for index in range(len(rows)) if index not in selected]
        best_index, best_score = None, -math.inf
        for index in remaining:
            descriptor_distance = min(
                float(np.linalg.norm(matrix[index] - matrix[chosen]))
                for chosen in selected
            ) / math.sqrt(matrix.shape[1])
            partition_distance = min(
                float(np.mean(assignments[index] != assignments[chosen]))
                for chosen in selected
            )
            score = (
                0.35 * partition_distance
                + 0.25 * descriptor_distance
                + 0.20 * ood[index]
                + 0.20 * uncertainty[index]
            )
            if score > best_score:
                best_index, best_score = index, score
        selected.append(int(best_index))
    return [rows[index] for index in selected]
