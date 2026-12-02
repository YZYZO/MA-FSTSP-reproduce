"""结构—尺度—分解对齐成本代理的独立单元测试。"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.aligned_cost_surrogate import (
    AlignedCostRegressor,
    build_instance_batches,
    compute_aligned_loss,
)
from src.phase23_cost_surrogate import GroupGraph, collate_group_graphs


def make_group(instance_id: str, depot_index: int, target: float) -> GroupGraph:
    """构造最小组图；输入身份和标签，输出供损失测试使用的确定性样本。"""

    node = np.zeros((3, 8), dtype=np.float32)
    node[0, 2] = 1.0
    edge = np.zeros((3, 3, 4), dtype=np.float32)
    edge[..., 0] = 0.2
    edge[..., 1] = 0.4
    edge[..., 2] = 0.3
    edge[..., 3] = -0.2
    return GroupGraph(
        node_features=node,
        edge_features=edge,
        cost_scale=10.0,
        instance_id=instance_id,
        depot_index=depot_index,
        depot_node=depot_index,
        customer_nodes=(10, 11),
        target_cost=target,
    )


class AlignedCostSurrogateTest(unittest.TestCase):
    """验证结构消融、实例批次和分解损失的关键语义。"""

    def test_all_model_modes_return_nonnegative_group_cost_scale(self):
        """各结构配置均应输出每组一个非负归一化成本。"""

        samples = [make_group('a', 0, 2.0), make_group('b', 1, 3.0)]
        batch = collate_group_graphs(samples)
        for mode in ('directed', 'symmetric', 'no_drone'):
            model = AlignedCostRegressor(
                hidden_dim=16,
                relation_layers=1,
                relation_mode=mode,
                extensive_pooling=True,
            ).eval()
            output = model(
                batch['node_features'], batch['edge_features'], batch['node_mask']
            )
            self.assertEqual(tuple(output.shape), (2,))
            self.assertTrue(torch.all(output >= 0))

    def test_symmetric_ablation_ignores_truck_direction_swap(self):
        """对称消融交换正反卡车通道后预测应保持不变。"""

        batch = collate_group_graphs([make_group('a', 0, 2.0)])
        model = AlignedCostRegressor(
            hidden_dim=16,
            relation_layers=1,
            relation_mode='symmetric',
        ).eval()
        swapped = batch['edge_features'].clone()
        swapped[..., 0] = batch['edge_features'][..., 1]
        swapped[..., 1] = batch['edge_features'][..., 0]
        with torch.no_grad():
            original = model(batch['node_features'], batch['edge_features'], batch['node_mask'])
            changed = model(batch['node_features'], swapped, batch['node_mask'])
        torch.testing.assert_close(original, changed)

    def test_no_drone_ablation_ignores_drone_channel(self):
        """去无人机消融改变无人机距离后预测应保持不变。"""

        batch = collate_group_graphs([make_group('a', 0, 2.0)])
        model = AlignedCostRegressor(
            hidden_dim=16,
            relation_layers=1,
            relation_mode='no_drone',
        ).eval()
        changed_edges = batch['edge_features'].clone()
        changed_edges[..., 2] = 100.0
        with torch.no_grad():
            original = model(batch['node_features'], batch['edge_features'], batch['node_mask'])
            changed = model(batch['node_features'], changed_edges, batch['node_mask'])
        torch.testing.assert_close(original, changed)

    def test_instance_batches_never_split_one_partition(self):
        """实例级批次不得把同一完整分区的仓库组拆到不同批次。"""

        samples = [
            make_group(instance, depot, 2.0)
            for instance in ('a', 'b', 'c')
            for depot in (0, 1)
        ]
        batches = build_instance_batches(samples, instances_per_batch=2)
        locations = {}
        for batch_index, batch in enumerate(batches):
            for sample in batch:
                locations.setdefault(sample.instance_id, set()).add(batch_index)
        self.assertTrue(all(len(indices) == 1 for indices in locations.values()))

    def test_partition_sum_loss_recognizes_error_cancellation(self):
        """组误差互相抵消时组损失为正而分区求和损失应为零。"""

        samples = [make_group('a', 0, 2.0), make_group('a', 1, 4.0)]
        batch = collate_group_graphs(samples)
        # 真实归一化标签为 0.2 和 0.4；预测误差分别为 +0.1 和 -0.1。
        prediction = torch.tensor([0.3, 0.3], dtype=torch.float32)
        _, parts = compute_aligned_loss(
            prediction,
            batch,
            sum_loss_weight=1.0,
        )
        self.assertGreater(float(parts['group_loss']), 0.0)
        self.assertAlmostEqual(float(parts['sum_loss']), 0.0, places=7)


if __name__ == '__main__':
    unittest.main()
