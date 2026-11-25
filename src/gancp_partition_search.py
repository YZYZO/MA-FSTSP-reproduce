"""
GANCP 风格客户分区搜索与真实 Phase 2+3 复核。

遗传搜索阶段只调用组成本代理；最终候选通过主仓库原有 Set-TSP 和多无人机
动态规划得到真实路线与最终成本，从而保持输出解的可交付性。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.phase23_cost_surrogate import (
    GraphCostRegressor,
    GroupFeatureBuilder,
    HistoricalInstance,
    predict_group_costs,
)


@dataclass(frozen=True)
class PartitionCandidate:
    """
    保存搜索得到的一个客户分区候选。

    输入：客户到仓库下标的分配向量、代理预测成本以及来源标签。
    输出：不可变候选记录，供排序和真实复核使用。
    逻辑：分配向量使用元组，便于去重和序列化。
    """

    assignment: tuple[int, ...]
    predicted_cost: float
    source: str


def build_access_trust_region(
    instance: HistoricalInstance,
    distance,
    max_access_ratio: float,
) -> tuple[tuple[int, ...], ...]:
    """
    为每个客户构造代理搜索允许使用的仓库集合。

    输入：历史实例、卡车/无人机全对距离和相对最佳可达成本倍数。
    输出：与客户顺序对齐的允许仓库下标元组。
    逻辑：以卡车或无人机往返成本的较小值作为可达下界，保留不超过最佳值指定倍数的仓库；
    原 MST 仓库始终保留，保证基线可行且不改变最终成本目标。
    """

    allowed_depots = []
    for customer_index, city in enumerate(instance.cities):
        access_costs = []
        for depot in instance.depots:
            truck_roundtrip = distance['truck'][depot][city] + distance['truck'][city][depot]
            drone_roundtrip = 2.0 * distance['drone'][depot][city]
            access_costs.append(min(truck_roundtrip, drone_roundtrip))
        best_access = min(access_costs)
        allowed = {
            depot_index
            for depot_index, access_cost in enumerate(access_costs)
            if access_cost <= best_access * max_access_ratio + 1e-9
        }
        allowed.add(int(instance.baseline_assignment[customer_index]))
        allowed_depots.append(tuple(sorted(allowed)))
    return tuple(allowed_depots)


class SurrogatePartitionEvaluator:
    """
    用组成本图模型批量评价完整客户分区。

    输入：训练好的成本代理、固定路网特征构造器和待搜索历史实例。
    输出：每个分区的各仓库预测成本之和。
    逻辑：把所有非空仓库组展平为一个推理批次，再按分区下标累加，减少 Python 调用开销。
    """

    def __init__(
        self,
        model: GraphCostRegressor,
        feature_builder: GroupFeatureBuilder,
        instance: HistoricalInstance,
        *,
        batch_size: int = 64,
        device: str = 'cpu',
        max_access_ratio: float | None = None,
    ):
        self.model = model
        self.feature_builder = feature_builder.with_boundary_sizes(instance.boundary_sizes)
        self.instance = instance
        self.batch_size = batch_size
        self.device = device
        self.max_access_ratio = max_access_ratio
        self.allowed_depots = (
            None
            if max_access_ratio is None
            else build_access_trust_region(
                instance,
                feature_builder.distance,
                max_access_ratio,
            )
        )

    def build_group_graphs(self, assignment: Sequence[int]):
        """
        把一个完整分区拆成各仓库非空客户组图。

        输入：长度等于客户数的仓库下标序列。
        输出：`(仓库下标, GroupGraph)` 列表。
        逻辑：客户始终按实例原始顺序排列，使相同客户集合得到稳定特征。
        """

        assignment_array = np.asarray(assignment, dtype=np.int64)
        group_graphs = []
        for depot_index, depot_node in enumerate(self.instance.depots):
            customer_nodes = [
                city
                for city, selected_depot in zip(self.instance.cities, assignment_array)
                if selected_depot == depot_index
            ]
            if not customer_nodes:
                continue
            group_graphs.append((
                depot_index,
                self.feature_builder.build(
                    depot_index,
                    depot_node,
                    customer_nodes,
                    instance_id=self.instance.instance_id,
                ),
            ))
        return group_graphs

    def predict_many(self, assignments: Sequence[Sequence[int]]) -> np.ndarray:
        """
        批量预测多个完整客户分区的总成本。

        输入：二维客户分配序列。
        输出：与输入分区顺序一致的成本数组。
        逻辑：记录每个组所属的分区，统一图推理后将组成本累加回对应分区。
        """

        flattened_graphs = []
        owners = []
        for partition_index, assignment in enumerate(assignments):
            for _, group_graph in self.build_group_graphs(assignment):
                flattened_graphs.append(group_graph)
                owners.append(partition_index)

        total_costs = np.zeros(len(assignments), dtype=float)
        group_costs = predict_group_costs(
            self.model,
            flattened_graphs,
            batch_size=self.batch_size,
            device=self.device,
        )
        for owner, group_cost in zip(owners, group_costs):
            total_costs[owner] += float(group_cost)
        return total_costs


def _unique_population(population: Sequence[np.ndarray]) -> list[np.ndarray]:
    """
    按分配内容去除遗传种群中的重复个体。

    输入：分配向量序列。
    输出：保持首次出现顺序的唯一向量列表。
    逻辑：用字节内容作为键，避免 NumPy 数组不能直接放入集合的问题。
    """

    unique = []
    seen = set()
    for assignment in population:
        array = np.asarray(assignment, dtype=np.int64)
        key = array.tobytes()
        if key not in seen:
            seen.add(key)
            unique.append(array.copy())
    return unique


def _mutation(
    assignment: np.ndarray,
    depot_count: int,
    rng: np.random.Generator,
    mutation_rate: float,
    allowed_depots: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """
    对客户分区执行 relocate 与 swap 混合变异。

    输入：父代分区、仓库数、随机数生成器和客户变异比例。
    输出：一个新的分区向量。
    逻辑：至少修改一个客户，并以一半概率额外交换两个不同仓库的客户。
    """

    child = assignment.copy()
    mutation_count = max(1, int(round(len(child) * mutation_rate)))
    selected = rng.choice(len(child), size=min(mutation_count, len(child)), replace=False)
    for customer_index in np.atleast_1d(selected):
        current = int(child[customer_index])
        available = (
            range(depot_count)
            if allowed_depots is None
            else allowed_depots[int(customer_index)]
        )
        choices = [depot for depot in available if depot != current]
        if choices:
            child[customer_index] = int(rng.choice(choices))

    if len(child) >= 2 and rng.random() < 0.5:
        first, second = rng.choice(len(child), size=2, replace=False)
        swap_is_allowed = (
            allowed_depots is None
            or (
                int(child[second]) in allowed_depots[int(first)]
                and int(child[first]) in allowed_depots[int(second)]
            )
        )
        if child[first] != child[second] and swap_is_allowed:
            child[first], child[second] = child[second], child[first]
    return child


def _population_diversity(population: np.ndarray) -> np.ndarray:
    """
    计算每个个体相对种群的平均汉明距离。

    输入：形状为 `[种群数, 客户数]` 的分区矩阵。
    输出：归一化到 `[0,1]` 的个体多样性数组。
    逻辑：GANCP 使用多样性防止代理搜索过早收敛，这里保持相同作用但不改变最终成本目标。
    """

    differences = population[:, None, :] != population[None, :, :]
    return differences.mean(axis=(1, 2))


def run_gancp_partition_search(
    evaluator: SurrogatePartitionEvaluator,
    baseline_assignment: Sequence[int],
    *,
    population_size: int = 40,
    generations: int = 25,
    mutation_rate: float = 0.05,
    diversity_weight: float = 0.05,
    elite_count: int = 4,
    seed: int = 261123,
) -> tuple[list[PartitionCandidate], list[dict]]:
    """
    运行只以代理最终配送成本为目标的 GANCP 式遗传搜索。

    输入：分区评价器、MST 基线分区和遗传算法参数。
    输出：按预测成本排序的唯一候选和逐代历史。
    逻辑：初始种群包含基线及其扰动；选择阶段加入小幅多样性奖励，最终候选仍按纯预测成本排序。
    """

    rng = np.random.default_rng(seed)
    baseline = np.asarray(baseline_assignment, dtype=np.int64)
    depot_count = len(evaluator.instance.depots)
    allowed_depots = getattr(evaluator, 'allowed_depots', None)

    population = [baseline.copy()]
    initialization_attempts = 0
    max_fill_attempts = max(50, population_size * 50)
    while len(population) < population_size and initialization_attempts < max_fill_attempts:
        if initialization_attempts < max(4, population_size // 2):
            population.append(_mutation(
                baseline,
                depot_count,
                rng,
                mutation_rate,
                allowed_depots,
            ))
        else:
            if allowed_depots is None:
                random_assignment = rng.integers(
                    0,
                    depot_count,
                    size=len(baseline),
                    dtype=np.int64,
                )
            else:
                random_assignment = np.asarray(
                    [rng.choice(options) for options in allowed_depots],
                    dtype=np.int64,
                )
            population.append(random_assignment)
        population = _unique_population(population)
        initialization_attempts += 1

    archive: dict[bytes, PartitionCandidate] = {}
    history = []
    for generation in range(generations):
        fill_attempts = 0
        while len(population) < population_size and fill_attempts < max_fill_attempts:
            if allowed_depots is None:
                new_assignment = _mutation(
                    baseline,
                    depot_count,
                    rng,
                    mutation_rate,
                    allowed_depots,
                )
            else:
                new_assignment = np.asarray(
                    [rng.choice(options) for options in allowed_depots],
                    dtype=np.int64,
                )
            population.append(new_assignment)
            population = _unique_population(population)
            fill_attempts += 1
        population_matrix = np.stack(population[:population_size])
        predicted_costs = evaluator.predict_many(population_matrix)
        diversity = _population_diversity(population_matrix)
        normalized_costs = predicted_costs / max(float(np.mean(predicted_costs)), 1e-9)
        selection_scores = normalized_costs - diversity_weight * diversity

        order = np.argsort(selection_scores)
        cost_order = np.argsort(predicted_costs)
        history.append({
            'generation': generation + 1,
            'best_predicted_cost': float(predicted_costs[cost_order[0]]),
            'median_predicted_cost': float(np.median(predicted_costs)),
            'unique_population': len(population_matrix),
            'mean_diversity': float(np.mean(diversity)),
        })
        for index, assignment in enumerate(population_matrix):
            key = assignment.tobytes()
            candidate = PartitionCandidate(
                assignment=tuple(int(value) for value in assignment),
                predicted_cost=float(predicted_costs[index]),
                source='baseline' if np.array_equal(assignment, baseline) else f'generation_{generation + 1}',
            )
            previous = archive.get(key)
            if previous is None or candidate.predicted_cost < previous.predicted_cost:
                archive[key] = candidate

        # 极小信任域可能只有一个可行分区，此时没有可用于交叉的两个父代。
        if len(population_matrix) < 2:
            break

        elites = [
            population_matrix[index].copy()
            for index in order[:min(elite_count, len(population_matrix))]
        ]
        next_population = list(elites)
        while len(next_population) < population_size:
            # 二元锦标赛选择两个父代，随后执行均匀交叉。
            tournament_a = rng.choice(len(population_matrix), size=2, replace=False)
            tournament_b = rng.choice(len(population_matrix), size=2, replace=False)
            parent_a = population_matrix[tournament_a[np.argmin(selection_scores[tournament_a])]]
            parent_b = population_matrix[tournament_b[np.argmin(selection_scores[tournament_b])]]
            crossover_mask = rng.random(len(baseline)) < 0.5
            child = np.where(crossover_mask, parent_a, parent_b)

            # 定向变异把少量客户基因复制自当前最佳个体，保留 GANCP 的精英引导思想。
            if rng.random() < 0.3:
                targeted = rng.choice(len(child), size=max(1, len(child) // 10), replace=False)
                child[targeted] = population_matrix[order[0]][targeted]
            child = _mutation(
                child,
                depot_count,
                rng,
                mutation_rate,
                allowed_depots,
            )
            next_population.append(child)
        population = _unique_population(next_population)

    candidates = sorted(archive.values(), key=lambda candidate: candidate.predicted_cost)
    baseline_key = baseline.tobytes()
    if baseline_key not in archive:
        baseline_cost = float(evaluator.predict_many([baseline])[0])
        candidates.append(PartitionCandidate(tuple(baseline), baseline_cost, 'baseline'))
        candidates.sort(key=lambda candidate: candidate.predicted_cost)
    return candidates, history


class Phase23Oracle:
    """
    使用主仓库原始 Phase 2 和 Phase 3 真实评价任意客户分区。

    输入：已经初始化路网距离的 `MultiAgentFlyingSidekickTSP` 模型。
    输出：分区真实总成本、各仓库成本、耗时、访问顺序和最终联合路线。
    逻辑：候选区域只构造一次；重复客户组成本按仓库下标和客户下标集合缓存。
    """

    def __init__(self, model):
        self.model = model
        self.convex_sets = model.get_boundary_convex_sets(model.theta[0])
        self.group_cache: dict[tuple[int, tuple[int, ...]], dict] = {}

    def _evaluate_group(self, depot_index: int, customer_indices: Sequence[int]) -> dict:
        """
        真实求解单个仓库客户组。

        输入：仓库下标和按全局客户序列定义的客户下标。
        输出：该组成本、Phase 2/3 耗时、顺序与路线字典。
        逻辑：空组成本为零；非空组依次调用 `get_seq` 和 `local_search_multi_drone_appr`。
        """

        sorted_indices = tuple(sorted(int(index) for index in customer_indices))
        cache_key = (int(depot_index), sorted_indices)
        if cache_key in self.group_cache:
            return self.group_cache[cache_key]

        depot = int(self.model.depots[depot_index])
        customers = [int(self.model.cities[index]) for index in sorted_indices]
        if not customers:
            result = {
                'depot_index': depot_index,
                'depot_node': depot,
                'customers': [],
                'cost': 0.0,
                'phase2_seconds': 0.0,
                'phase3_seconds': 0.0,
                'set_tsp_diagnostics': None,
                'visit_route': [depot, depot],
                'solution': self.model.convert({'truck': [depot, depot], 'drone': []}),
            }
            self.group_cache[cache_key] = result
            return result

        local_convex_sets = [[depot]] + [self.convex_sets[city] for city in customers]
        # `get_seq` 会从模型的当前仓库分组读取客户身份来构造集合内部代价。
        self.model.groups[depot] = list(customers)
        phase2_start = time.perf_counter()
        sequence = self.model.get_seq(depot, local_convex_sets)
        phase2_seconds = time.perf_counter() - phase2_start
        # 在 Phase 3 开始前复制诊断，避免后续模型调用覆盖最近一次集合 TSP 状态。
        set_tsp_diagnostics = dict(
            getattr(self.model, 'last_set_tsp_diagnostics', None) or {}
        )
        visit_route = [depot] + [customers[index - 1] for index in sequence[1:-1]] + [depot]

        phase3_start = time.perf_counter()
        raw_solution, cost = self.model.local_search_multi_drone_appr(visit_route, depot)
        phase3_seconds = time.perf_counter() - phase3_start
        result = {
            'depot_index': depot_index,
            'depot_node': depot,
            'customers': customers,
            'cost': float(cost),
            'phase2_seconds': phase2_seconds,
            'phase3_seconds': phase3_seconds,
            'set_tsp_diagnostics': set_tsp_diagnostics,
            'visit_route': visit_route,
            'solution': self.model.convert(raw_solution),
        }
        self.group_cache[cache_key] = result
        return result

    def evaluate(self, assignment: Sequence[int]) -> dict:
        """
        真实评价一个完整客户分区。

        输入：每个客户对应的仓库下标。
        输出：真实总成本、总耗时和全部仓库组记录。
        逻辑：各仓库组独立求解并求和，完全匹配主算法 `self.cost += contribution` 的目标语义。
        """

        assignment_array = np.asarray(assignment, dtype=np.int64)
        start = time.perf_counter()
        group_results = []
        for depot_index in range(len(self.model.depots)):
            customer_indices = np.flatnonzero(assignment_array == depot_index)
            group_results.append(self._evaluate_group(depot_index, customer_indices))
        return {
            'assignment': [int(value) for value in assignment_array],
            'cost': float(sum(group['cost'] for group in group_results)),
            'phase2_seconds': float(sum(group['phase2_seconds'] for group in group_results)),
            'phase3_seconds': float(sum(group['phase3_seconds'] for group in group_results)),
            'elapsed_seconds': time.perf_counter() - start,
            'groups': group_results,
        }


def validate_top_candidates(
    candidates: Sequence[PartitionCandidate],
    baseline_assignment: Sequence[int],
    oracle: Phase23Oracle,
    *,
    top_k: int = 5,
) -> dict:
    """
    对代理最优候选和 MST 基线执行真实 Phase 2+3 复核。

    输入：预测候选、基线分区、真实求解器和 Top-K 数量。
    输出：逐候选真实结果、真实最优项以及相对基线成本变化。
    逻辑：基线无论预测排名如何都加入复核集合，并按真实成本选择最终方案。
    """

    selected = list(candidates[:top_k])
    baseline_tuple = tuple(int(value) for value in baseline_assignment)
    if not any(candidate.assignment == baseline_tuple for candidate in selected):
        baseline_candidate = next(
            (candidate for candidate in candidates if candidate.assignment == baseline_tuple),
            PartitionCandidate(baseline_tuple, float('nan'), 'baseline'),
        )
        selected.append(baseline_candidate)

    exact_records = []
    for candidate in selected:
        exact = oracle.evaluate(candidate.assignment)
        exact_records.append({
            'source': candidate.source,
            'predicted_cost': candidate.predicted_cost,
            **exact,
        })
    exact_records.sort(key=lambda record: record['cost'])
    baseline_record = next(
        record for record in exact_records
        if tuple(record['assignment']) == baseline_tuple
    )
    best_record = exact_records[0]
    improvement = (baseline_record['cost'] - best_record['cost']) / max(baseline_record['cost'], 1e-9)
    return {
        'top_k': top_k,
        'evaluated_candidate_count': len(exact_records),
        'baseline_true_cost': baseline_record['cost'],
        'best_true_cost': best_record['cost'],
        'best_source': best_record['source'],
        'cost_improvement_vs_baseline': float(improvement),
        'best': best_record,
        'candidates': exact_records,
    }
