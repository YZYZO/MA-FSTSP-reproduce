"""测试 E1 论文适配器共用的划分转换逻辑。"""

from __future__ import annotations

import unittest

import numpy as np

from scripts.phase1_adapters.common import (
    assignment_from_multidepot_sequence,
    assignment_from_parallel_actions,
    balance_route_count,
    match_groups_to_depots,
    split_depot_delimited_routes,
)


class Phase1E1CommonTest(unittest.TestCase):
    """验证不同论文原生输出可以稳定转换为统一客户归属向量。"""

    def test_split_and_balance_routes_preserve_customers(self) -> None:
        """仓库分隔路线应能整理为五个非空簇且不丢失客户。"""

        routes = split_depot_delimited_routes(
            [0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 9, 10, 0]
        )
        groups = balance_route_count(routes, group_count=5)

        self.assertEqual(len(groups), 5)
        self.assertEqual(sorted(node for group in groups for node in group), list(range(1, 11)))
        self.assertTrue(all(groups))

    def test_match_groups_uses_directed_round_trip_cost(self) -> None:
        """无标签簇应依据真实有向道路往返成本匹配到对应仓库。"""

        depot_count = 2
        customer_count = 4
        truck_distance = np.full((6, 6), 100.0, dtype=np.float64)
        np.fill_diagonal(truck_distance, 0.0)

        # 客户 0、1 靠近仓库 1；客户 2、3 靠近仓库 0。
        for customer_index in (0, 1):
            node_index = depot_count + customer_index
            truck_distance[1, node_index] = 1.0
            truck_distance[node_index, 1] = 2.0
        for customer_index in (2, 3):
            node_index = depot_count + customer_index
            truck_distance[0, node_index] = 1.0
            truck_distance[node_index, 0] = 2.0

        instance = {
            'depot_count': depot_count,
            'coordinates': np.zeros((depot_count + customer_count, 2)),
            'truck_distance': truck_distance,
        }
        assignment, mapping = match_groups_to_depots(
            [[0, 1], [2, 3]], instance, customer_index_base=0
        )

        self.assertEqual(assignment, [1, 1, 0, 0])
        self.assertEqual(mapping, [1, 0])

    def test_multidepot_sequence_recovers_customer_owner(self) -> None:
        """多仓库串行路径中的最近仓库应成为后续客户的归属。"""

        assignment = assignment_from_multidepot_sequence(
            [0, 2, 4, 1, 3, 5], depot_count=2, customer_count=4
        )
        self.assertEqual(assignment, [0, 1, 0, 1])

    def test_parallel_actions_recovers_agent_owner(self) -> None:
        """并行解码中服务客户的智能体应映射为对应仓库。"""

        assignment = assignment_from_parallel_actions(
            [[0, 2, 4], [1, 3, 5]], depot_count=2, customer_count=4
        )
        self.assertEqual(assignment, [0, 1, 0, 1])


if __name__ == '__main__':
    unittest.main()
