"""Phase 2 求解诊断与稳定性审计的独立测试。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from scripts.run_phase2_determinism_audit import (
    build_audit_configurations,
    select_largest_baseline_group,
    summarize_trials,
)
from src.fstsp import MultiAgentFlyingSidekickTSP


class Phase2DeterminismAuditTest(unittest.TestCase):
    """验证配置矩阵、困难组选择、求解诊断和重复汇总。"""

    def test_configuration_matrix_has_auto_baseline_and_single_worker_limits(self):
        """自动并行只跑最短时限，单线程应覆盖全部审计时限。"""

        configurations = build_audit_configurations([120.0, 300.0, 600.0])
        self.assertEqual(
            [configuration['name'] for configuration in configurations],
            ['auto_workers_120s', 'single_worker_120s', 'single_worker_300s', 'single_worker_600s'],
        )

    def test_largest_group_uses_baseline_assignment(self):
        """审计对象应是历史基线中客户数最多的仓库组。"""

        instance = SimpleNamespace(
            depots=(10, 20, 30),
            baseline_assignment=(1, 1, 0, 1, 2),
        )
        depot_index, customer_indices = select_largest_baseline_group(instance)
        self.assertEqual(depot_index, 1)
        self.assertEqual(customer_indices, (0, 1, 3))

    def test_small_set_tsp_records_solver_diagnostics(self):
        """最小集合 TSP 应保存状态、界、gap、种子和线程数。"""

        solver_owner = MultiAgentFlyingSidekickTSP.__new__(MultiAgentFlyingSidekickTSP)
        solver_owner.last_set_tsp_diagnostics = None
        old_values = (
            MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS,
            MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED,
            MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS,
        )
        try:
            MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = 5.0
            MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED = 42
            MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS = 1
            convex_sets = [[0], [1], [2]]
            distance = [
                [[[0.0]], [[1.0]], [[2.0]]],
                [[[1.0]], [[0.0]], [[1.0]]],
                [[[2.0]], [[1.0]], [[0.0]]],
            ]
            convex_set_distance = [[[0.0]], [[0.0]], [[0.0]]]
            sequence = solver_owner.set_tsp(convex_sets, distance, convex_set_distance)
        finally:
            (
                MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS,
                MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED,
                MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS,
            ) = old_values

        diagnostics = solver_owner.last_set_tsp_diagnostics
        self.assertEqual(sequence[0], 0)
        self.assertEqual(sequence[-1], 0)
        self.assertTrue(diagnostics['feasible'])
        self.assertEqual(diagnostics['random_seed'], 42)
        self.assertEqual(diagnostics['num_search_workers'], 1)
        self.assertIsNotNone(diagnostics['best_objective_bound'])
        self.assertIsNotNone(diagnostics['relative_gap'])

    def test_summary_reports_cost_range_and_route_variation(self):
        """重复试验汇总应暴露成本和访问顺序的波动。"""

        trials = []
        for repeat_index, cost, route in [(1, 10.0, [0, 1, 0]), (2, 12.0, [0, 2, 0])]:
            trials.append({
                'instance_id': 'case',
                'configuration': 'auto',
                'repeat_index': repeat_index,
                'success': True,
                'group_cost': cost,
                'visit_route': route,
                'set_tsp_diagnostics': {'relative_gap': 0.1},
            })
        summary = summarize_trials(trials)[0]
        self.assertEqual(summary['cost_range'], 2.0)
        self.assertEqual(summary['unique_visit_route_count'], 2)
        self.assertEqual(summary['successful_trial_count'], 2)


if __name__ == '__main__':
    unittest.main()
