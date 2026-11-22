"""GANCP 代理搜索可达性信任域的独立测试。"""

from __future__ import annotations

import unittest

import numpy as np

from src.gancp_partition_search import (
    build_access_trust_region,
    run_gancp_partition_search,
)
from src.phase23_cost_surrogate import HistoricalInstance


class TrustRegionEvaluator:
    """为信任域遗传搜索提供确定性的组规模平方成本。"""

    def __init__(self, instance, allowed_depots):
        self.instance = instance
        self.allowed_depots = allowed_depots

    def predict_many(self, assignments):
        """输入客户分区，输出偏好均衡组规模的确定性代理成本。"""

        costs = []
        for assignment in assignments:
            counts = np.bincount(assignment, minlength=len(self.instance.depots))
            costs.append(float(np.sum(counts ** 2)))
        return np.asarray(costs)


class TestAccessTrustRegion(unittest.TestCase):
    """验证信任域屏蔽明显远仓库且不丢失基线。"""

    def test_search_only_uses_allowed_depots_and_preserves_baseline(self):
        """
        在三仓库四客户场景运行受限遗传搜索。

        输入：每个客户到仓库的往返可达成本及包含一个远仓库的基线。
        输出：所有候选基因均属于允许集合，基线分配仍被保留。
        逻辑：倍数规则负责限制分布外迁移，基线例外保证搜索安全起点。
        """

        instance = HistoricalInstance(
            instance_id='trust__0000',
            source_file='trust.npz',
            source_index=0,
            depots=(0, 1, 2),
            cities=(3, 4, 5, 6),
            baseline_assignment=(0, 2, 1, 2),
            baseline_cost=10.0,
            boundary_sizes={3: 1, 4: 1, 5: 1, 6: 1},
            drone_count=1,
            drone_limit=1.5,
            drone_speed=1.6,
            theta=(0.5, 0.5),
        )
        one_way = {
            0: {3: 1.0, 4: 1.0, 5: 4.0, 6: 3.0},
            1: {3: 1.5, 4: 5.0, 5: 1.0, 6: 2.0},
            2: {3: 8.0, 4: 8.0, 5: 8.0, 6: 1.0},
        }
        truck = {node: {} for node in range(7)}
        drone = {node: {} for node in range(7)}
        for depot in instance.depots:
            for city in instance.cities:
                value = one_way[depot][city]
                truck[depot][city] = value
                truck[city][depot] = value
                drone[depot][city] = value
                drone[city][depot] = value

        allowed = build_access_trust_region(
            instance,
            {'truck': truck, 'drone': drone},
            max_access_ratio=2.0,
        )
        # 客户 4 的仓库 2 很远，但因属于原基线而被安全保留。
        self.assertEqual(allowed[1], (0, 2))

        evaluator = TrustRegionEvaluator(instance, allowed)
        candidates, _ = run_gancp_partition_search(
            evaluator,
            instance.baseline_assignment,
            population_size=12,
            generations=5,
            seed=261123,
        )
        self.assertIn(instance.baseline_assignment, [item.assignment for item in candidates])
        for candidate in candidates:
            for customer_index, depot_index in enumerate(candidate.assignment):
                self.assertIn(depot_index, allowed[customer_index])


if __name__ == '__main__':
    unittest.main()
