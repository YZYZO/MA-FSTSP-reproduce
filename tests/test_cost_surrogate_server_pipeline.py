"""服务器七方法成本代理流水线的独立单元测试。"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.generate_cost_surrogate_dataset import (
    configure_solver_protocol,
    validate_resume_manifest,
)
from scripts.run_seven_cost_surrogate_benchmark import (
    aggregate_partition_rows,
    build_benchmark_split,
    evaluate_prediction_rows,
    namespace_external_test_data,
    regression_metrics,
    verify_matching_label_protocols,
)
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.phase23_cost_surrogate import GroupGraph, HistoricalInstance
from src.seven_method_surrogates import DelegationCostRegressor


def make_instance(instance_id: str, customer_count: int) -> HistoricalInstance:
    """构造最小历史实例；输入身份和规模，输出可参与切分的不可变记录。"""

    return HistoricalInstance(
        instance_id=instance_id,
        source_file='test.npz',
        source_index=0,
        depots=(1, 2),
        cities=tuple(range(10, 10 + customer_count)),
        baseline_assignment=tuple(0 for _ in range(customer_count)),
        baseline_cost=100.0,
        boundary_sizes={},
        drone_count=3,
        drone_limit=1.5,
        drone_speed=1.6,
        theta=(0.5, 0.5),
    )


def make_group(instance_id: str, depot_index: int, target_cost: float) -> GroupGraph:
    """构造两节点仓库组；输入身份、仓库下标和标签，输出模型可读图样本。"""

    return GroupGraph(
        node_features=np.zeros((2, 8), dtype=np.float32),
        edge_features=np.zeros((2, 2, 4), dtype=np.float32),
        cost_scale=10.0,
        instance_id=instance_id,
        depot_index=depot_index,
        depot_node=depot_index + 1,
        customer_nodes=(10 + depot_index,),
        target_cost=target_cost,
    )


class CostSurrogateServerPipelineTest(unittest.TestCase):
    """验证服务器流水线的切分、汇总、模型和无限资源协议。"""

    def test_regression_metrics_include_absolute_and_relative_errors(self):
        """已知预测应产生可手算的 MAE、RMSE、WAPE 和偏差。"""

        metrics = regression_metrics([10.0, 20.0], [12.0, 18.0])
        self.assertEqual(metrics['count'], 2)
        self.assertAlmostEqual(metrics['mae'], 2.0)
        self.assertAlmostEqual(metrics['rmse'], 2.0)
        self.assertAlmostEqual(metrics['wape_percent'], 100.0 * 4.0 / 30.0)
        self.assertAlmostEqual(metrics['bias'], 0.0)

    def test_partition_rows_sum_group_predictions(self):
        """同一实例的仓库组真实值和预测值应分别相加。"""

        group_rows = [
            {
                'instance_id': 'a', 'customer_size': 50, 'actual_cost': 10.0,
                'predicted_cost': 12.0, 'group_customer_count': 2,
            },
            {
                'instance_id': 'a', 'customer_size': 50, 'actual_cost': 20.0,
                'predicted_cost': 18.0, 'group_customer_count': 3,
            },
        ]
        rows = aggregate_partition_rows(group_rows)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['nonempty_group_count'], 2)
        self.assertAlmostEqual(rows[0]['actual_cost'], 30.0)
        self.assertAlmostEqual(rows[0]['predicted_cost'], 30.0)
        report = evaluate_prediction_rows(group_rows, rows)
        self.assertEqual(report['partition_sum']['overall']['count'], 1)

    def test_external_test_batch_is_separate_from_training_history(self):
        """外部测试身份添加前缀后，应全部进入 test 且不混入训练和验证。"""

        primary = {
            f'train-{index}': make_instance(f'train-{index}', 50)
            for index in range(10)
        }
        raw_external_instances = {'same-name': make_instance('same-name', 50)}
        raw_external_samples = [make_group('same-name', 0, 10.0)]
        samples, external = namespace_external_test_data(
            raw_external_samples,
            raw_external_instances,
        )
        split = build_benchmark_split(
            primary,
            external,
            seed=7,
            validation_fraction=0.2,
            test_fraction=0.2,
        )
        self.assertEqual(samples[0].instance_id, 'test::same-name')
        self.assertEqual(split['test'], {'test::same-name'})
        self.assertTrue(split['train'].isdisjoint(split['test']))
        self.assertTrue(split['validation'].isdisjoint(split['test']))

    def test_delegation_regressor_outputs_nonnegative_cost_per_group(self):
        """委派风格回归器应为每个批次样本输出一个非负绝对成本尺度分量。"""

        model = DelegationCostRegressor(hidden_dim=16)
        node_features = torch.zeros(2, 4, 8)
        edge_features = torch.zeros(2, 4, 4, 4)
        node_mask = torch.tensor([
            [True, True, False, False],
            [True, True, True, True],
        ])
        predicted = model(node_features, edge_features, node_mask)
        self.assertEqual(tuple(predicted.shape), (2,))
        self.assertTrue(torch.all(predicted >= 0))

    def test_mismatched_label_protocols_are_rejected(self):
        """训练和测试标签使用不同求解时限时，正式比较应立即拒绝。"""

        training = {'solver_protocol': {'set_tsp_time_limit_seconds': None}}
        test = {'solver_protocol': {'set_tsp_time_limit_seconds': 120.0}}
        with self.assertRaisesRegex(ValueError, '求解协议不一致'):
            verify_matching_label_protocols(training, test)

    def test_resume_rejects_changed_worker_and_time_protocol(self):
        """单线程无限时结果不得与多线程限时结果在同一目录中续跑混合。"""

        common = {
            'graph_path': 'graph.graphml',
            'customer_sizes': [50, 100, 150],
            'instances_per_size': 50,
            'sampling_seed': 261129,
            'run_prefix': 'formal',
        }
        previous = {
            **common,
            'solver_protocol': {
                'set_tsp_time_limit_seconds': None,
                'set_tsp_num_search_workers': 1,
            },
        }
        expected = {
            **common,
            'solver_protocol': {
                'set_tsp_time_limit_seconds': 300.0,
                'set_tsp_num_search_workers': 128,
            },
        }
        with self.assertRaisesRegex(ValueError, '新的运行编号'):
            validate_resume_manifest(previous, expected)

    def test_server_protocol_uses_parallel_time_and_memory_limits(self):
        """正式服务器应使用300秒、128 worker和约1 TB内存保护。"""

        class Args:
            set_tsp_time_limit = 300.0
            max_memory_mb = 1_000_000
            relative_gap = 1e-4
            seed = 261128
            solver_seed = 261123
            num_search_workers = 128

        original_time = MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS
        original_memory = MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB
        try:
            protocol = configure_solver_protocol(Args())
            self.assertEqual(protocol['set_tsp_time_limit_seconds'], 300.0)
            self.assertEqual(protocol['set_tsp_max_memory_mb'], 1_000_000)
            self.assertEqual(protocol['memory_policy'], 'capped')
            self.assertEqual(protocol['set_tsp_num_search_workers'], 128)
        finally:
            MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = original_time
            MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB = original_memory


if __name__ == '__main__':
    unittest.main()
