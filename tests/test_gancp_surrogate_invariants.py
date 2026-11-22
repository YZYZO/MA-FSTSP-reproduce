"""GANCP 成本代理输入排列不变量的独立测试。"""

from __future__ import annotations

import unittest

import networkx as nx
import numpy as np
import torch

from src.phase23_cost_surrogate import (
    GraphCostRegressor,
    GroupFeatureBuilder,
    collate_group_graphs,
)


def build_permutation_fixture():
    """
    构造三客户有向路网及两类距离。

    输入：无。
    输出：包含一个仓库、三个客户的图和全对距离字典。
    逻辑：卡车距离故意保持非对称，以同时覆盖边方向和客户重排。
    """

    graph = nx.MultiDiGraph()
    positions = {
        0: (0.0, 0.0),
        1: (1.0, 0.0),
        2: (0.0, 2.0),
        3: (2.0, 1.0),
    }
    for node, position in positions.items():
        graph.add_node(node, pos=position)

    truck = {}
    drone = {}
    for start, start_position in positions.items():
        truck[start] = {}
        drone[start] = {}
        for end, end_position in positions.items():
            euclidean = float(np.linalg.norm(np.asarray(start_position) - np.asarray(end_position)))
            # 方向偏置只作用于卡车距离，确保道路特征不是对称特例。
            truck[start][end] = 0.0 if start == end else euclidean + 0.1 * start + 0.2 * end
            drone[start][end] = euclidean
    return graph, {'truck': truck, 'drone': drone}


class TestSurrogatePermutationInvariant(unittest.TestCase):
    """验证组成本预测只依赖客户集合，不依赖输入排列。"""

    def test_customer_permutation_keeps_prediction(self):
        """
        比较同一客户集合两种顺序下的未训练模型输出。

        输入：客户顺序 `[1,2,3]` 与 `[3,1,2]` 的两张等价图。
        输出：两个归一化预测及还原尺度后的成本均相同。
        逻辑：图注意力随节点置换等变，仓库读出与集合池化应使最终输出不变。
        """

        torch.manual_seed(261123)
        graph, distance = build_permutation_fixture()
        builder = GroupFeatureBuilder(graph, distance, {1: 2, 2: 4, 3: 3})
        ordered = builder.build(0, 0, [1, 2, 3])
        permuted = builder.build(0, 0, [3, 1, 2])
        batch = collate_group_graphs([ordered, permuted])

        model = GraphCostRegressor(hidden_dim=16, message_layers=2).eval()
        with torch.no_grad():
            normalized = model(
                batch['node_features'],
                batch['edge_features'],
                batch['node_mask'],
            )
            actual_scale = normalized * batch['scales']

        self.assertAlmostEqual(ordered.cost_scale, permuted.cost_scale, places=7)
        self.assertTrue(torch.allclose(normalized[0], normalized[1], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(actual_scale[0], actual_scale[1], atol=1e-6, rtol=1e-6))


if __name__ == '__main__':
    unittest.main()
