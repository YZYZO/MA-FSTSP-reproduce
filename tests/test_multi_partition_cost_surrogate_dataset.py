"""多分区真实标签生成器的独立单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import networkx as nx

from scripts.generate_multi_partition_cost_surrogate_dataset import (
    _result_file_is_complete,
    _restore_instance_nodes,
    _save_partition_result,
    _validate_resume_manifest,
    generate_partition_assignments,
)
from src.phase23_cost_surrogate import GroupFeatureBuilder, load_historical_group_graphs


class FakePartitionModel:
    """提供分区生成和保存所需的最小模型接口。"""

    def __init__(self):
        self.depots = [0, 1]
        self.cities = [2, 3, 4, 5]
        self.speed = 1.6
        self.const = 1.0
        self.drone = 3
        self.limit = 1.5
        self.theta = (0.5, 0.5)
        nodes = self.depots + self.cities
        truck = {
            start: {end: float(abs(start - end) + (start > end)) for end in nodes}
            for start in nodes
        }
        drone = {
            start: {end: float(abs(start - end)) for end in nodes}
            for start in nodes
        }
        self.distance = {'truck': truck, 'drone': drone}
        self.groups = {0: [], 1: []}

    def set_mst(self, convex_sets):
        """构造确定性两仓库 MST 分组；输入候选集合，无返回值。"""

        self.groups = {0: [2, 3], 1: [4, 5]}


class FakeOracle:
    """保存测试所需的候选集合容器。"""

    def __init__(self):
        self.convex_sets = {city: [city] for city in (2, 3, 4, 5)}


class MultiPartitionDatasetTest(unittest.TestCase):
    """验证分区多样性、结果格式和断点续跑身份。"""

    def test_partition_strategies_are_valid_and_deduplicated(self):
        """多种策略输出应覆盖全部客户、仓库下标有效且分区互不重复。"""

        model = FakePartitionModel()
        convex_sets = {city: [city] for city in model.cities}
        records = generate_partition_assignments(
            model,
            convex_sets,
            ['mst', 'nearest', 'balanced', 'perturb', 'random_balanced'],
            perturb_fraction=0.25,
            seed=7,
        )
        keys = [assignment.tobytes() for _, assignment in records]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertGreaterEqual(len(records), 2)
        for _, assignment in records:
            self.assertEqual(len(assignment), len(model.cities))
            self.assertTrue(np.all((assignment >= 0) & (assignment < len(model.depots))))

    def test_process_task_restores_numpy_node_arrays(self):
        """进程任务中的列表必须恢复为数组，满足 MST 分区的逐元素比较语义。"""

        depots, cities = _restore_instance_nodes({
            'depots': [1, 2, 3],
            'cities': [10, 11, 12],
        })
        self.assertIsInstance(depots, np.ndarray)
        self.assertIsInstance(cities, np.ndarray)
        np.testing.assert_array_equal(np.where(depots == 2)[0], [1])

    def test_saved_partition_contains_multi_partition_identity(self):
        """保存结果应包含源实例、分区名称和组级真实成本字段。"""

        model = FakePartitionModel()
        oracle = FakeOracle()
        exact = {
            'assignment': [0, 0, 1, 1],
            'cost': 12.0,
            'elapsed_seconds': 1.5,
            'groups': [
                {
                    'depot_index': 0,
                    'depot_node': 0,
                    'customers': [2, 3],
                    'cost': 5.0,
                    'phase2_seconds': 0.2,
                    'phase3_seconds': 0.3,
                    'visit_route': [0, 2, 3, 0],
                    'set_tsp_diagnostics': {'status': 'OPTIMAL'},
                },
                {
                    'depot_index': 1,
                    'depot_node': 1,
                    'customers': [4, 5],
                    'cost': 7.0,
                    'phase2_seconds': 0.4,
                    'phase3_seconds': 0.6,
                    'visit_route': [1, 4, 5, 1],
                    'set_tsp_diagnostics': {'status': 'FEASIBLE'},
                },
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample-manhattan_1k-50.npz'
            _save_partition_result(
                path,
                source_instance_id='source-001',
                partition_name='balanced',
                model=model,
                oracle=oracle,
                exact=exact,
            )
            self.assertTrue(_result_file_is_complete(path))
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(str(data['source_instance_ids'][0]), 'source-001')
                self.assertEqual(str(data['partition_names'][0]), 'balanced')
                np.testing.assert_allclose(data['phase_costs'][0], [5.0, 7.0])

            graph = nx.DiGraph()
            for node in model.depots + model.cities:
                graph.add_node(node, pos=(float(node), 0.0))
            feature_builder = GroupFeatureBuilder(graph, model.distance)
            samples, instances = load_historical_group_graphs([path], feature_builder)
            self.assertEqual(set(instances), {'source-001::balanced'})
            self.assertTrue(all(sample.source_instance_id == 'source-001' for sample in samples))
            self.assertTrue(all(sample.partition_name == 'balanced' for sample in samples))

    def test_resume_rejects_changed_partition_strategies(self):
        """续跑时改变分区策略应拒绝把两种数据协议混到同一目录。"""

        previous = {
            'graph_path': 'g.graphml',
            'customer_sizes': [50],
            'instances_per_size': 2,
            'sampling_seed': 1,
            'run_prefix': 'run',
            'partition_strategies': ['mst'],
            'perturb_fraction': 0.1,
            'solver_protocol': {'set_tsp_num_search_workers': 8},
        }
        expected = {**previous, 'partition_strategies': ['mst', 'balanced']}
        with self.assertRaisesRegex(ValueError, 'partition_strategies'):
            _validate_resume_manifest(previous, expected)


if __name__ == '__main__':
    unittest.main()
