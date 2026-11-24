"""七方法统一分区搜索、委派和真实复核协议。"""

from __future__ import annotations

import dataclasses
import time
from typing import Callable, Sequence

import numpy as np

from src.gancp_partition_search import (
    PartitionCandidate,
    Phase23Oracle,
    _mutation,
    build_access_trust_region,
    run_gancp_partition_search,
)
from src.phase23_cost_surrogate import GroupFeatureBuilder, GroupGraph, HistoricalInstance
from src.seven_method_surrogates import GroupCostPredictor, KrigingCostPredictor


class GenericPartitionEvaluator:
    """把任意组成本代理转换为完整客户分区评价器。

    输入：统一预测器、固定路网特征构造器和待搜索实例。
    输出：每个分区所有非空仓库组成本之和。
    逻辑：共享特征构造和信任域，使七种方法的差异来自代理与搜索机制，
    而不是数据预处理或可行域口径不同。
    """

    def __init__(
        self,
        predictor: GroupCostPredictor,
        feature_builder: GroupFeatureBuilder,
        instance: HistoricalInstance,
        *,
        max_access_ratio: float | None = 2.0,
        score_function: Callable[[Sequence[GroupGraph]], np.ndarray] | None = None,
    ):
        self.predictor = predictor
        self.feature_builder = feature_builder.with_boundary_sizes(instance.boundary_sizes)
        self.instance = instance
        self.score_function = score_function or predictor.predict
        self.allowed_depots = (
            None
            if max_access_ratio is None
            else build_access_trust_region(instance, feature_builder.distance, max_access_ratio)
        )

    def build_group_graphs(self, assignment: Sequence[int]) -> list[tuple[int, GroupGraph]]:
        """把一个客户分区拆成按仓库编号排列的非空客户组图。"""

        assignment_array = np.asarray(assignment, dtype=np.int64)
        groups = []
        for depot_index, depot_node in enumerate(self.instance.depots):
            customers = [
                city
                for city, selected in zip(self.instance.cities, assignment_array)
                if int(selected) == depot_index
            ]
            if not customers:
                continue
            groups.append((
                depot_index,
                self.feature_builder.build(
                    depot_index,
                    depot_node,
                    customers,
                    instance_id=self.instance.instance_id,
                ),
            ))
        return groups

    def predict_many(self, assignments: Sequence[Sequence[int]]) -> np.ndarray:
        """批量预测完整分区分数，并将组级输出累加回对应分区。"""

        flattened = []
        owners = []
        for partition_index, assignment in enumerate(assignments):
            for _, graph in self.build_group_graphs(assignment):
                flattened.append(graph)
                owners.append(partition_index)
        totals = np.zeros(len(assignments), dtype=float)
        if flattened:
            group_scores = np.asarray(self.score_function(flattened), dtype=float)
            for owner, score in zip(owners, group_scores):
                totals[owner] += float(score)
        return totals

    def predict_cost_many(self, assignments: Sequence[Sequence[int]]) -> np.ndarray:
        """始终返回代理成本均值，避免 Kriging 采集分数被误当作成本。"""

        original = self.score_function
        self.score_function = self.predictor.predict
        try:
            return self.predict_many(assignments)
        finally:
            self.score_function = original


def kriging_lower_confidence_score(
    predictor: KrigingCostPredictor,
    uncertainty_weight: float,
) -> Callable[[Sequence[GroupGraph]], np.ndarray]:
    """构造 SABLEA 风格成本—不确定性采集函数。

    输出分数为均值减去不确定性奖励，最小化该分数会同时偏好低预测成本和
    尚未充分探索的客户组；最终方案仍只按真实配送成本选择。
    """

    def score(samples: Sequence[GroupGraph]) -> np.ndarray:
        mean, std = predictor.predict_with_std(samples)
        return mean - uncertainty_weight * std

    return score


def run_districting_ils(
    evaluator: GenericPartitionEvaluator,
    baseline_assignment: Sequence[int],
    *,
    iterations: int = 1000,
    restart_interval: int = 100,
    seed: int = 261124,
) -> tuple[list[PartitionCandidate], list[dict]]:
    """运行 Districting-Routing 风格的边界移动迭代局部搜索。

    输入：空间 GCN 评价器、MST 基线和迭代预算。
    输出：按代理成本排序的唯一候选及阶段历史。
    逻辑：每次只迁移或交换少量客户，停滞时从基线做较强扰动；这保留了地区
    划分 ILS 的局部边界调整特征，也会暴露其难以完成全局重分区的缺陷。
    """

    rng = np.random.default_rng(seed)
    baseline = np.asarray(baseline_assignment, dtype=np.int64)
    current = baseline.copy()
    current_cost = float(evaluator.predict_many([current])[0])
    archive: dict[bytes, PartitionCandidate] = {
        current.tobytes(): PartitionCandidate(tuple(int(v) for v in current), current_cost, 'baseline')
    }
    history = []
    no_improvement = 0
    depot_count = len(evaluator.instance.depots)

    for iteration in range(1, iterations + 1):
        candidate = _mutation(
            current,
            depot_count,
            rng,
            mutation_rate=max(1.0 / len(current), 0.02),
            allowed_depots=evaluator.allowed_depots,
        )
        candidate_cost = float(evaluator.predict_many([candidate])[0])
        key = candidate.tobytes()
        previous = archive.get(key)
        record = PartitionCandidate(
            tuple(int(value) for value in candidate),
            candidate_cost,
            f'iteration_{iteration}',
        )
        if previous is None or candidate_cost < previous.predicted_cost:
            archive[key] = record

        if candidate_cost < current_cost:
            current = candidate
            current_cost = candidate_cost
            no_improvement = 0
        else:
            no_improvement += 1

        if no_improvement >= restart_interval:
            current = baseline.copy()
            for _ in range(3):
                current = _mutation(
                    current,
                    depot_count,
                    rng,
                    mutation_rate=0.08,
                    allowed_depots=evaluator.allowed_depots,
                )
            current_cost = float(evaluator.predict_many([current])[0])
            no_improvement = 0

        if iteration == 1 or iteration % max(1, iterations // 10) == 0:
            best = min(item.predicted_cost for item in archive.values())
            history.append({
                'iteration': iteration,
                'best_predicted_cost': float(best),
                'current_predicted_cost': current_cost,
                'archive_size': len(archive),
            })

    return sorted(archive.values(), key=lambda item: item.predicted_cost), history


def _exact_summary(
    records: list[dict],
    baseline_assignment: Sequence[int],
    *,
    exact_budget: int,
) -> dict:
    """把真实复核记录整理为七方法共享的决策质量结构。"""

    from scipy.stats import spearmanr

    baseline_tuple = tuple(int(value) for value in baseline_assignment)
    baseline = next(record for record in records if tuple(record['assignment']) == baseline_tuple)
    ranked = sorted(records, key=lambda record: record['cost'])
    best = ranked[0]
    predictions = np.asarray([record['predicted_cost'] for record in records], dtype=float)
    actual = np.asarray([record['cost'] for record in records], dtype=float)
    finite = np.isfinite(predictions)
    spearman = None
    if finite.sum() > 1 and np.ptp(predictions[finite]) > 0.0 and np.ptp(actual[finite]) > 0.0:
        value = float(spearmanr(predictions[finite], actual[finite]).statistic)
        if np.isfinite(value):
            spearman = value
    predicted_best = min(
        (record for record in records if np.isfinite(record['predicted_cost'])),
        key=lambda record: record['predicted_cost'],
        default=baseline,
    )
    return {
        'exact_budget': exact_budget,
        'evaluated_candidate_count': len(records),
        'baseline_true_cost': baseline['cost'],
        'best_true_cost': best['cost'],
        'best_source': best['source'],
        'cost_improvement_vs_baseline': float(
            (baseline['cost'] - best['cost']) / max(baseline['cost'], 1e-9)
        ),
        'predicted_best_true_cost': predicted_best['cost'],
        'selection_regret': float(
            (predicted_best['cost'] - best['cost']) / max(best['cost'], 1e-9)
        ),
        'exact_pool_spearman': spearman,
        'best': best,
        'candidates': ranked,
    }


def validate_candidate_budget(
    candidates: Sequence[PartitionCandidate],
    baseline_assignment: Sequence[int],
    oracle: Phase23Oracle,
    *,
    exact_budget: int = 6,
    evaluator: GenericPartitionEvaluator | None = None,
) -> dict:
    """按固定真实求解预算复核候选，并强制保留 MST 基线兜底。

    输入：代理候选、基线、真实求解器和包含基线在内的总预算。
    输出：真实成本最优项、选择后悔和候选内排序指标。
    逻辑：选择预测最好的非基线候选，再补入基线，避免某方法因基线预测靠前而
    获得更少真实调用；Kriging 可通过 evaluator 把采集分数还原为成本均值报告。
    """

    baseline_tuple = tuple(int(value) for value in baseline_assignment)
    selected = []
    nonbaseline_limit = max(exact_budget - 1, 0)
    if nonbaseline_limit > 0:
        for candidate in candidates:
            if candidate.assignment == baseline_tuple:
                continue
            selected.append(candidate)
            if len(selected) >= nonbaseline_limit:
                break
    baseline_candidate = next(
        (candidate for candidate in candidates if candidate.assignment == baseline_tuple),
        PartitionCandidate(baseline_tuple, float('nan'), 'baseline'),
    )
    selected.append(baseline_candidate)

    records = []
    for candidate in selected:
        predicted_cost = candidate.predicted_cost
        if evaluator is not None:
            predicted_cost = float(evaluator.predict_cost_many([candidate.assignment])[0])
        exact = oracle.evaluate(candidate.assignment)
        records.append({
            'source': candidate.source,
            'predicted_cost': predicted_cost,
            **exact,
        })
    return _exact_summary(records, baseline_assignment, exact_budget=exact_budget)


def run_learning_to_delegate(
    evaluator: GenericPartitionEvaluator,
    baseline_assignment: Sequence[int],
    oracle: Phase23Oracle,
    *,
    exact_budget: int = 6,
    max_swap_candidates: int = 120,
    seed: int = 261124,
) -> tuple[dict, dict]:
    """运行 Learning-to-Delegate 风格的局部子问题选择与真实委派。

    输入：成本代理、基线分区、真实 Phase 2+3 黑盒和真实调用预算。
    输出：统一真实复核结果和逐轮委派历史。
    逻辑：围绕当前被接受方案枚举单客户迁移与部分交换，代理按预测改进排序，
    每轮只把第一名交给真实求解器；真实成本改善才更新当前方案。
    """

    rng = np.random.default_rng(seed)
    current = np.asarray(baseline_assignment, dtype=np.int64)
    baseline_exact = oracle.evaluate(current)
    baseline_predicted = float(evaluator.predict_cost_many([current])[0])
    records = [{
        'source': 'baseline',
        'predicted_cost': baseline_predicted,
        **baseline_exact,
    }]
    current_cost = float(baseline_exact['cost'])
    seen = {current.tobytes()}
    history = []
    total_generated = 0

    for step in range(1, exact_budget):
        neighbors = []
        for customer_index, options in enumerate(evaluator.allowed_depots or []):
            for depot_index in options:
                if depot_index == int(current[customer_index]):
                    continue
                candidate = current.copy()
                candidate[customer_index] = int(depot_index)
                if candidate.tobytes() not in seen:
                    neighbors.append(candidate)

        # 交换候选补充需要同时调整两个地区的局部子问题，固定上限控制推理规模。
        customer_count = len(current)
        for _ in range(max_swap_candidates):
            first, second = rng.choice(customer_count, size=2, replace=False)
            if current[first] == current[second]:
                continue
            if evaluator.allowed_depots is not None:
                if (
                    int(current[second]) not in evaluator.allowed_depots[int(first)]
                    or int(current[first]) not in evaluator.allowed_depots[int(second)]
                ):
                    continue
            candidate = current.copy()
            candidate[first], candidate[second] = candidate[second], candidate[first]
            if candidate.tobytes() not in seen:
                neighbors.append(candidate)

        unique = {}
        for candidate in neighbors:
            unique.setdefault(candidate.tobytes(), candidate)
        neighbors = list(unique.values())
        if not neighbors:
            break
        predicted = evaluator.predict_cost_many(neighbors)
        order = np.argsort(predicted)
        selected = neighbors[int(order[0])]
        selected_prediction = float(predicted[int(order[0])])
        seen.add(selected.tobytes())
        total_generated += len(neighbors)
        exact = oracle.evaluate(selected)
        accepted = float(exact['cost']) < current_cost - 1e-9
        records.append({
            'source': f'delegate_step_{step}',
            'predicted_cost': selected_prediction,
            **exact,
        })
        history.append({
            'step': step,
            'neighbor_count': len(neighbors),
            'predicted_cost': selected_prediction,
            'true_cost': float(exact['cost']),
            'accepted': accepted,
        })
        if accepted:
            current = selected
            current_cost = float(exact['cost'])

    return _exact_summary(records, baseline_assignment, exact_budget=exact_budget), {
        'generated_neighbor_count': total_generated,
        'steps': history,
    }


def run_sablea_active_search(
    predictor: KrigingCostPredictor,
    feature_builder: GroupFeatureBuilder,
    instance: HistoricalInstance,
    oracle: Phase23Oracle,
    *,
    exact_budget: int = 6,
    population_size: int = 30,
    generations_per_round: int = 8,
    uncertainty_weight: float = 0.5,
    max_access_ratio: float = 2.0,
    seed: int = 261124,
) -> tuple[dict, dict]:
    """运行 SABLEA 风格 Kriging—真实评价—档案更新循环。

    输入：初始 Kriging、路网特征、测试实例、真实求解器和总真实预算。
    输出：统一真实复核结果及每轮档案/候选历史。
    逻辑：基线先进入真实档案；每轮用均值减不确定性奖励搜索一个新分区，
    真实复核后把各仓库组标签回灌并重建 Kriging。
    """

    baseline = tuple(int(value) for value in instance.baseline_assignment)
    baseline_exact = oracle.evaluate(baseline)
    evaluator = GenericPartitionEvaluator(
        predictor,
        feature_builder,
        instance,
        max_access_ratio=max_access_ratio,
        score_function=kriging_lower_confidence_score(predictor, uncertainty_weight),
    )
    records = [{
        'source': 'baseline',
        'predicted_cost': float(evaluator.predict_cost_many([baseline])[0]),
        **baseline_exact,
    }]
    seen = {baseline}
    rounds = []
    generated_total = 0

    def labeled_groups(assignment: Sequence[int], exact: dict) -> list[GroupGraph]:
        graphs = dict(evaluator.build_group_graphs(assignment))
        labeled = []
        for group in exact['groups']:
            depot_index = int(group['depot_index'])
            if depot_index in graphs:
                labeled.append(dataclasses.replace(graphs[depot_index], target_cost=float(group['cost'])))
        return labeled

    predictor.update(labeled_groups(baseline, baseline_exact))
    for round_index in range(1, exact_budget):
        # 每次重建采集函数，确保使用刚更新后的 Kriging 不确定性。
        evaluator.score_function = kriging_lower_confidence_score(predictor, uncertainty_weight)
        candidates, history = run_gancp_partition_search(
            evaluator,
            baseline,
            population_size=population_size,
            generations=generations_per_round,
            mutation_rate=0.05,
            diversity_weight=0.05,
            seed=seed + round_index,
        )
        generated_total += len(candidates)
        selected = next((candidate for candidate in candidates if candidate.assignment not in seen), None)
        if selected is None:
            break
        seen.add(selected.assignment)
        exact = oracle.evaluate(selected.assignment)
        mean_cost = float(evaluator.predict_cost_many([selected.assignment])[0])
        records.append({
            'source': f'active_round_{round_index}',
            'predicted_cost': mean_cost,
            **exact,
        })
        new_samples = labeled_groups(selected.assignment, exact)
        predictor.update(new_samples)
        rounds.append({
            'round': round_index,
            'candidate_count': len(candidates),
            'predicted_cost': mean_cost,
            'true_cost': float(exact['cost']),
            'archive_size': len(predictor.samples),
            'search_tail': history[-1] if history else None,
        })

    return _exact_summary(records, baseline, exact_budget=exact_budget), {
        'generated_candidate_count': generated_total,
        'active_rounds': rounds,
        'final_archive_size': len(predictor.samples),
    }

