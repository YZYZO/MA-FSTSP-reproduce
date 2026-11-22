"""GANCP 式 Phase 2+3 成本代理实验的独立单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from src.gancp_partition_search import (
    Phase23Oracle,
    run_gancp_partition_search,
)
from src.phase23_cost_surrogate import (
    GraphCostRegressor,
    GroupFeatureBuilder,
    HistoricalInstance,
    collate_group_graphs,
    load_historical_group_graphs,
    split_instance_ids,
)


def build_small_graph_and_distance():
    """
    构造包含明显道路非对称性的三节点测试路网。

    输入：无。
    输出：标准化图和卡车/无人机全对距离字典。
    逻辑：卡车 0→1 与 1→0 使用不同距离，便于断言方向特征没有丢失。
    """

    graph = nx.MultiDiGraph()
    graph.add_node(0, pos=[0.0, 0.0])
    graph.add_node(1, pos=[1.0, 0.0])
    graph.add_node(2, pos=[0.0, 1.0])
    truck = {
        0: {0: 0.0, 1: 2.0, 2: 3.0},
        1: {0: 5.0, 1: 0.0, 2: 4.0},
        2: {0: 6.0, 1: 7.0, 2: 0.0},
    }
    drone = {
        0: {0: 0.0, 1: 1.0, 2: 1.0},
        1: {0: 1.0, 1: 0.0, 2: 2 ** 0.5},
        2: {0: 1.0, 1: 2 ** 0.5, 2: 0.0},
    }
    return graph, {'truck': truck, 'drone': drone}


class TestGroupFeatureBuilder(unittest.TestCase):
    """验证组级图构造和神经网络批处理的核心不变量。"""

    def test_directed_road_features_and_model_forward(self):
        """
        验证道路方向、补齐掩码和模型输出。

        输入：一个双客户组和一个单客户组。
        输出：断言特征形状正确、正反道路边不同且预测非负。
        逻辑：该测试不训练模型，只验证端到端张量接口。
        """

        graph, distance = build_small_graph_and_distance()
        builder = GroupFeatureBuilder(graph, distance, {1: 3, 2: 5})
        first = builder.build(0, 0, [1, 2], target_cost=9.0)
        second = builder.build(0, 0, [1], target_cost=4.0)

        self.assertEqual(first.node_features.shape, (3, 8))
        self.assertEqual(first.edge_features.shape, (3, 3, 4))
        self.assertNotEqual(first.edge_features[0, 1, 0], first.edge_features[1, 0, 0])
        self.assertNotEqual(first.edge_features[0, 1, 3], 0.0)

        batch = collate_group_graphs([first, second])
        self.assertEqual(tuple(batch['node_features'].shape), (2, 3, 8))
        self.assertEqual(batch['node_mask'].tolist(), [[True, True, True], [True, True, False]])
        model = GraphCostRegressor(hidden_dim=16, message_layers=1)
        prediction = model(
            batch['node_features'],
            batch['edge_features'],
            batch['node_mask'],
        )
        self.assertEqual(tuple(prediction.shape), (2,))
        self.assertTrue(torch.all(prediction >= 0))


class TestHistoricalDataIsolation(unittest.TestCase):
    """验证历史 NPZ 解析和实例级数据隔离。"""

    def test_loader_and_split_keep_groups_of_instance_together(self):
        """
        构造两个小型历史结果并检查切分身份。

        输入：临时 NPZ 中的仓库组、候选区域规模和 Phase 3 成本。
        输出：断言标签恢复正确，且三个集合的实例身份互不相交。
        逻辑：同一实例的多个仓库组必须共享同一 `instance_id`。
        """

        graph, distance = build_small_graph_and_distance()
        builder = GroupFeatureBuilder(graph, distance)
        records = np.asarray([
            '[{"depot_index":0,"depot_node":0,"customers":[1],"convex_set_sizes":[1,3]},'
            '{"depot_index":1,"depot_node":2,"customers":[],"convex_set_sizes":[1]}]',
            '[{"depot_index":0,"depot_node":0,"customers":[],"convex_set_sizes":[1]},'
            '{"depot_index":1,"depot_node":2,"customers":[1],"convex_set_sizes":[1,4]}]',
        ], dtype=np.str_)

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / 'sample-manhattan_1k-1.npz'
            np.savez(
                path,
                depots=np.asarray([[0, 2], [0, 2]]),
                cities=np.asarray([[1], [1]]),
                phase_costs=np.asarray([[4.0, 0.0], [0.0, 5.0]]),
                stsp_cost=np.asarray([4.0, 5.0]),
                phase2_orders_json=records,
                drones_per_truck=np.asarray(2),
                drone_limit=np.asarray(1.5),
                drone_speed=np.asarray(1.6),
                theta=np.asarray([0.5, 0.5]),
            )
            samples, instances = load_historical_group_graphs([path], builder)

        self.assertEqual(len(samples), 2)
        self.assertEqual([sample.target_cost for sample in samples], [4.0, 5.0])
        self.assertEqual(len(instances), 2)
        # 小数据也应返回互斥身份；某个集合为空是允许的。
        split = split_instance_ids(instances, validation_fraction=0.25, test_fraction=0.25)
        self.assertTrue(split['train'].isdisjoint(split['validation']))
        self.assertTrue(split['train'].isdisjoint(split['test']))
        self.assertTrue(split['validation'].isdisjoint(split['test']))
        self.assertEqual(set(instances), split['train'] | split['validation'] | split['test'])


class QuadraticPartitionEvaluator:
    """
    为遗传搜索测试提供确定性的廉价代理评价器。

    输入：历史实例，仅使用仓库数量和客户数。
    输出：`predict_many` 返回各仓库组规模平方和。
    逻辑：该目标偏好均衡分区，可检查遗传搜索是否保留基线并产生唯一候选。
    """

    def __init__(self, instance):
        self.instance = instance

    def predict_many(self, assignments):
        """输入多个分区，输出各仓库客户数平方和。"""

        values = []
        for assignment in assignments:
            counts = np.bincount(assignment, minlength=len(self.instance.depots))
            values.append(float(np.sum(counts ** 2)))
        return np.asarray(values)


class FakeFstspModel:
    """
    为真实复核接口测试模拟主算法的 Phase 2 和 Phase 3 方法。

    输入：固定两个仓库和四个客户。
    输出：访问顺序与按客户数线性增长的确定性成本。
    逻辑：记录方法调用但不依赖 OR-Tools，使单元测试保持快速。
    """

    def __init__(self):
        self.depots = [0, 5]
        self.cities = [1, 2, 3, 4]
        self.theta = (0.5, 0.5)
        self.groups = {depot: [] for depot in self.depots}

    def get_boundary_convex_sets(self, _theta):
        """输入阈值，输出每个客户只包含自身的候选集合。"""

        return {city: [city] for city in self.cities}

    def get_seq(self, _depot, convex_sets):
        """输入仓库和候选集合，输出按输入顺序访问的闭合序列。"""

        return list(range(len(convex_sets))) + [0]

    def local_search_multi_drone_appr(self, visit_route, _depot):
        """输入访问顺序，输出简化路线和与客户数对应的成本。"""

        customer_count = len(visit_route) - 2
        return {'truck': visit_route, 'drone': []}, float(customer_count * 10)

    def convert(self, solution):
        """输入内部路线，输出与主算法相同的统一路线结构。"""

        return {'truck': list(solution['truck']), 'drone': [list(solution['drone'])]}


class TestPartitionSearchAndOracle(unittest.TestCase):
    """验证代理分区搜索与最终真值评价的职责边界。"""

    def test_search_preserves_baseline_and_oracle_sums_group_costs(self):
        """
        运行小型搜索并用模拟主算法复核其中一个分区。

        输入：四客户两仓库实例和不均衡基线。
        输出：断言基线存在、候选去重，并且真值总成本来自两个组之和。
        逻辑：搜索只依赖代理；`Phase23Oracle` 单独负责最终成本和路线。
        """

        instance = HistoricalInstance(
            instance_id='test__0000',
            source_file='test.npz',
            source_index=0,
            depots=(0, 5),
            cities=(1, 2, 3, 4),
            baseline_assignment=(0, 0, 0, 1),
            baseline_cost=40.0,
            boundary_sizes={1: 1, 2: 1, 3: 1, 4: 1},
            drone_count=1,
            drone_limit=1.5,
            drone_speed=1.6,
            theta=(0.5, 0.5),
        )
        evaluator = QuadraticPartitionEvaluator(instance)
        candidates, history = run_gancp_partition_search(
            evaluator,
            instance.baseline_assignment,
            population_size=8,
            generations=4,
            seed=7,
        )

        assignments = [candidate.assignment for candidate in candidates]
        self.assertIn(instance.baseline_assignment, assignments)
        self.assertEqual(len(assignments), len(set(assignments)))
        self.assertEqual(len(history), 4)

        oracle = Phase23Oracle(FakeFstspModel())
        exact = oracle.evaluate((0, 0, 1, 1))
        self.assertEqual(exact['cost'], 40.0)
        self.assertEqual([group['cost'] for group in exact['groups']], [20.0, 20.0])
        self.assertEqual(len(exact['groups']), 2)


if __name__ == '__main__':
    unittest.main()
