"""解析锚点残差成本代理的独立单元测试。"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.run_seven_cost_surrogate_benchmark import (
    aggregate_partition_rows,
    build_benchmark_split,
    evaluate_prediction_rows,
)
from src.phase23_cost_surrogate import (
    GroupGraph,
    HistoricalInstance,
    collate_group_graphs,
)
from src.residual_cost_surrogate import (
    ResidualAlignedCostRegressor,
    compute_residual_loss,
)


def make_group(instance_id: str, depot_index: int, target: float) -> GroupGraph:
    """构造残差模型最小图；输入分区身份、仓库下标和成本，输出图样本。"""

    node_features = np.zeros((3, 8), dtype=np.float32)
    node_features[0, 2] = 1.0
    edge_features = np.zeros((3, 3, 4), dtype=np.float32)
    edge_features[..., 0] = 0.2
    edge_features[..., 1] = 0.3
    edge_features[..., 2] = 0.1
    edge_features[..., 3] = -0.1
    return GroupGraph(
        node_features=node_features,
        edge_features=edge_features,
        cost_scale=10.0,
        instance_id=instance_id,
        depot_index=depot_index,
        depot_node=depot_index,
        customer_nodes=(10, 11),
        target_cost=target,
        anchor_features=np.asarray([10.0, 8.0, 6.0], dtype=np.float32),
        source_instance_id=instance_id.split('::')[0],
        partition_name='mst',
    )


def make_instance(instance_id: str, source_id: str, partition_name: str) -> HistoricalInstance:
    """构造多分区历史实例；输入分区和源身份，输出切分测试记录。"""

    return HistoricalInstance(
        instance_id=instance_id,
        source_file='test.npz',
        source_index=0,
        depots=(1, 2),
        cities=tuple(range(10, 60)),
        baseline_assignment=tuple(0 for _ in range(50)),
        baseline_cost=20.0,
        boundary_sizes={},
        drone_count=3,
        drone_limit=1.5,
        drone_speed=1.6,
        theta=(0.5, 0.5),
        source_instance_id=source_id,
        partition_name=partition_name,
    )


class ResidualCostSurrogateTest(unittest.TestCase):
    """验证锚点选择、损失语义和源实例级切分。"""

    def test_all_anchor_modes_output_positive_actual_cost(self):
        """全部解析锚点模式都应输出实际尺度的正成本。"""

        batch = collate_group_graphs([make_group('a::mst', 0, 7.0)])
        for mode in ResidualAlignedCostRegressor.ANCHOR_MODES:
            model = ResidualAlignedCostRegressor(
                hidden_dim=16,
                relation_layers=1,
                anchor_mode=mode,
            ).eval()
            with torch.no_grad():
                prediction = model(
                    batch['node_features'],
                    batch['edge_features'],
                    batch['node_mask'],
                    batch['anchor_features'],
                )
            self.assertEqual(tuple(prediction.shape), (1,))
            self.assertGreater(float(prediction[0]), 0.0)

    def test_partition_loss_detects_total_bias(self):
        """两个仓库组同方向高估时，分区求和损失必须为正。"""

        samples = [make_group('a::mst', 0, 5.0), make_group('a::mst', 1, 7.0)]
        batch = collate_group_graphs(samples)
        prediction = torch.tensor([6.0, 8.0], dtype=torch.float32)
        _, parts = compute_residual_loss(
            prediction,
            batch,
            sum_loss_weight=1.0,
            ranking_loss_weight=0.0,
        )
        self.assertGreater(float(parts['partition_sum_loss']), 0.0)

    def test_multiple_partitions_of_one_source_never_cross_splits(self):
        """同一源客户实例的 MST 和 balanced 分区必须进入同一数据集合。"""

        instances = {}
        for source_index in range(10):
            source_id = f'source-{source_index}'
            for partition_name in ('mst', 'balanced'):
                instance_id = f'{source_id}::{partition_name}'
                instances[instance_id] = make_instance(
                    instance_id, source_id, partition_name
                )
        split = build_benchmark_split(
            instances,
            None,
            seed=7,
            validation_fraction=0.2,
            test_fraction=0.2,
        )
        locations = {}
        for split_name, instance_ids in split.items():
            for instance_id in instance_ids:
                source_id = instances[instance_id].source_instance_id
                locations.setdefault(source_id, set()).add(split_name)
        self.assertTrue(all(len(names) == 1 for names in locations.values()))

    def test_metrics_are_reported_by_partition_strategy(self):
        """多分区评价应分别报告 MST 和 balanced 的组级与分区级误差。"""

        group_rows = [
            {
                'instance_id': 'a::mst', 'source_instance_id': 'a',
                'partition_name': 'mst', 'customer_size': 50,
                'group_customer_count': 2, 'actual_cost': 5.0, 'predicted_cost': 6.0,
            },
            {
                'instance_id': 'a::balanced', 'source_instance_id': 'a',
                'partition_name': 'balanced', 'customer_size': 50,
                'group_customer_count': 2, 'actual_cost': 7.0, 'predicted_cost': 7.5,
            },
        ]
        partitions = aggregate_partition_rows(group_rows)
        metrics = evaluate_prediction_rows(group_rows, partitions)
        self.assertEqual(set(metrics['group']['by_partition_name']), {'mst', 'balanced'})
        self.assertEqual(
            set(metrics['partition_sum']['by_partition_name']),
            {'mst', 'balanced'},
        )


if __name__ == '__main__':
    unittest.main()
