"""七论文统一成本代理实验的独立测试。"""

from __future__ import annotations

import unittest

import networkx as nx
import numpy as np
import torch

from src.phase23_cost_surrogate import GroupFeatureBuilder, GroupGraph, HistoricalInstance
from src.seven_method_search import (
    GenericPartitionEvaluator,
    run_learning_to_delegate,
    run_sablea_active_search,
    validate_candidate_budget,
)
from src.seven_method_surrogates import (
    DeepSetsCostRegressor,
    DistrictingGCNCostRegressor,
    KrigingCostPredictor,
    SparseLinearCostPredictor,
    group_summary_features,
)
from src.gancp_partition_search import PartitionCandidate


def _group(instance_id: str, depot_index: int, customer_count: int, cost: float) -> GroupGraph:
    """构造尺寸可变的确定性组图，供代理模型单元测试使用。"""

    node_count = customer_count + 1
    node_features = np.zeros((node_count, 8), dtype=np.float32)
    node_features[:, 0] = np.linspace(0.0, 1.0, node_count)
    node_features[:, 1] = float(depot_index) / 2.0
    node_features[0, 2] = 1.0
    node_features[:, 3:7] = customer_count / 10.0
    node_features[:, 7] = np.log1p(node_count) / np.log(151.0)
    edge_features = np.zeros((node_count, node_count, 4), dtype=np.float32)
    for start in range(node_count):
        for end in range(node_count):
            distance = abs(start - end) / max(node_count, 1)
            edge_features[start, end] = [distance, distance, distance * 0.8, 0.0]
    return GroupGraph(
        node_features=node_features,
        edge_features=edge_features,
        cost_scale=float(node_count),
        instance_id=instance_id,
        depot_index=depot_index,
        depot_node=depot_index,
        customer_nodes=tuple(range(10, 10 + customer_count)),
        target_cost=float(cost),
    )


def _small_problem():
    """构造两仓库三客户的小型路网、距离和历史实例。"""

    graph = nx.DiGraph()
    positions = {
        0: (0.0, 0.0),
        1: (10.0, 0.0),
        2: (1.0, 0.0),
        3: (2.0, 0.0),
        4: (9.0, 0.0),
    }
    for node, (x, y) in positions.items():
        graph.add_node(node, x=x, y=y, pos=(x, y))
    truck = {}
    drone = {}
    for start, (start_x, start_y) in positions.items():
        truck[start] = {}
        drone[start] = {}
        for end, (end_x, end_y) in positions.items():
            distance = abs(start_x - end_x) + abs(start_y - end_y)
            truck[start][end] = distance + (0.1 if start > end else 0.0)
            drone[start][end] = distance
    instance = HistoricalInstance(
        instance_id='tiny',
        source_file='tiny.npz',
        source_index=0,
        depots=(0, 1),
        cities=(2, 3, 4),
        baseline_assignment=(0, 0, 1),
        baseline_cost=3.0,
        boundary_sizes={2: 2, 3: 2, 4: 2},
        drone_count=1,
        drone_limit=10.0,
        drone_speed=1.0,
        theta=(0.5, 0.5),
    )
    return graph, {'truck': truck, 'drone': drone}, instance


class _CountPredictor:
    """按照客户数和仓库编号产生确定性成本的测试预测器。"""

    def predict(self, samples):
        """返回客户数量加仓库编号偏置。"""

        return np.asarray([
            len(sample.customer_nodes) + 0.1 * sample.depot_index
            for sample in samples
        ], dtype=float)


class _FakeOracle:
    """用分区数组计算确定性真实成本，替代昂贵 Phase 2+3。"""

    def evaluate(self, assignment):
        """目标偏好基线附近分配，并返回真实接口所需的仓库组记录。"""

        values = np.asarray(assignment, dtype=int)
        target = np.asarray([0, 1, 1], dtype=int)
        cost = 1.0 + float(np.sum(values != target))
        groups = []
        for depot_index in range(2):
            customers = np.flatnonzero(values == depot_index).tolist()
            groups.append({
                'depot_index': depot_index,
                'cost': float(len(customers)),
                'customers': customers,
            })
        return {
            'assignment': values.tolist(),
            'cost': cost,
            'phase2_seconds': 0.0,
            'phase3_seconds': 0.0,
            'elapsed_seconds': 0.0,
            'groups': groups,
        }


class SevenMethodSurrogateTest(unittest.TestCase):
    """验证七方法适配器的形状、非负性和搜索预算约束。"""

    def test_statistical_surrogates_fit_variable_group_graphs(self):
        """Lasso 与 Kriging 应能拟合变长组图并输出有限非负成本。"""

        samples = [
            _group(f'i{index // 3}', index % 3, 1 + index % 5, 1.5 + index * 0.4)
            for index in range(18)
        ]
        feature_lengths = {len(group_summary_features(sample)) for sample in samples}
        self.assertEqual(feature_lengths, {58})

        linear = SparseLinearCostPredictor(seed=7).fit(samples)
        linear_prediction = linear.predict(samples[:3])
        self.assertTrue(np.all(np.isfinite(linear_prediction)))
        self.assertTrue(np.all(linear_prediction >= 0.0))

        kriging = KrigingCostPredictor(seed=7).fit(samples[:10])
        mean, std = kriging.predict_with_std(samples[10:13])
        self.assertTrue(np.all(np.isfinite(mean)))
        self.assertTrue(np.all(std >= 0.0))

    def test_neural_surrogates_accept_padded_graph_batches(self):
        """DeepSets 与空间 GCN 应对不同节点数返回每图一个非负预测。"""

        samples = [_group('a', 0, 2, 2.0), _group('b', 1, 4, 4.0)]
        max_nodes = 5
        node = torch.zeros(2, max_nodes, 8)
        edge = torch.zeros(2, max_nodes, max_nodes, 4)
        mask = torch.zeros(2, max_nodes, dtype=torch.bool)
        for index, sample in enumerate(samples):
            count = len(sample.node_features)
            node[index, :count] = torch.from_numpy(sample.node_features)
            edge[index, :count, :count] = torch.from_numpy(sample.edge_features)
            mask[index, :count] = True

        for model in (DeepSetsCostRegressor(hidden_dim=16), DistrictingGCNCostRegressor(hidden_dim=16)):
            prediction = model(node, edge, mask)
            self.assertEqual(tuple(prediction.shape), (2,))
            self.assertTrue(torch.all(prediction >= 0.0))

    def test_fixed_budget_validation_keeps_baseline(self):
        """真实复核集合应包含基线，并且总调用数不超过指定预算。"""

        baseline = (0, 0, 1)
        candidates = [
            PartitionCandidate((0, 1, 1), 1.0, 'best_predicted'),
            PartitionCandidate((1, 0, 1), 1.5, 'second'),
            PartitionCandidate(baseline, 3.0, 'baseline'),
        ]
        report = validate_candidate_budget(candidates, baseline, _FakeOracle(), exact_budget=3)
        self.assertEqual(report['evaluated_candidate_count'], 3)
        assignments = {tuple(record['assignment']) for record in report['candidates']}
        self.assertIn(baseline, assignments)
        self.assertEqual(report['best_source'], 'best_predicted')

        baseline_only = validate_candidate_budget(candidates, baseline, _FakeOracle(), exact_budget=1)
        self.assertEqual(baseline_only['evaluated_candidate_count'], 1)
        self.assertEqual(tuple(baseline_only['candidates'][0]['assignment']), baseline)

    def test_delegate_uses_sequential_exact_budget(self):
        """委派搜索每轮只真实评价一个局部候选，并接受真实改善。"""

        graph, distance, instance = _small_problem()
        evaluator = GenericPartitionEvaluator(
            _CountPredictor(),
            GroupFeatureBuilder(graph, distance),
            instance,
            max_access_ratio=10.0,
        )
        exact, search = run_learning_to_delegate(
            evaluator,
            instance.baseline_assignment,
            _FakeOracle(),
            exact_budget=3,
            max_swap_candidates=10,
            seed=5,
        )
        self.assertLessEqual(exact['evaluated_candidate_count'], 3)
        self.assertGreater(search['generated_neighbor_count'], 0)
        self.assertIn(tuple(instance.baseline_assignment), {
            tuple(record['assignment']) for record in exact['candidates']
        })

    def test_sablea_updates_archive_with_exact_group_labels(self):
        """SABLEA主动轮次应消耗固定预算，并把真实组成本加入Kriging档案。"""

        graph, distance, instance = _small_problem()
        builder = GroupFeatureBuilder(graph, distance)
        initial_samples = []
        assignments = [
            (0, 0, 1),
            (0, 1, 1),
            (1, 0, 1),
            (0, 1, 0),
        ]
        for sample_index, assignment in enumerate(assignments):
            for depot_index, depot in enumerate(instance.depots):
                customers = [
                    city for city, selected in zip(instance.cities, assignment)
                    if selected == depot_index
                ]
                if customers:
                    initial_samples.append(builder.build(
                        depot_index,
                        depot,
                        customers,
                        instance_id=f'train_{sample_index}',
                        target_cost=1.0 + len(customers) + 0.1 * depot_index,
                    ))
        predictor = KrigingCostPredictor(seed=9).fit(initial_samples)
        initial_size = len(predictor.samples)
        exact, search = run_sablea_active_search(
            predictor,
            builder,
            instance,
            _FakeOracle(),
            exact_budget=2,
            population_size=8,
            generations_per_round=2,
            uncertainty_weight=0.2,
            max_access_ratio=10.0,
            seed=9,
        )
        self.assertEqual(exact['evaluated_candidate_count'], 2)
        self.assertEqual(len(search['active_rounds']), 1)
        self.assertGreater(len(predictor.samples), initial_size)


if __name__ == '__main__':
    unittest.main()

