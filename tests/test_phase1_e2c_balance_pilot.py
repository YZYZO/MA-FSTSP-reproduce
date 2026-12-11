"""E2c 平衡硬约束、共同投影与汇总口径的独立测试。"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.summarize_phase1_e2c_balance_pilot import summarize_balance_pilot
from src.phase1_e2_balance import (
    BalanceProtocol,
    assignment_change_fraction,
    assignment_group_sizes,
    balance_diagnostics,
    balanced_nearest_assignment,
    generate_feasible_neighbors,
    project_scores_to_balanced_assignment,
    repair_assignment_minimum_change,
)


class BalanceProjectionTest(unittest.TestCase):
    """验证论文协议使用的组规模边界和最小费用流投影。"""

    def test_protocol_bounds_match_three_problem_sizes(self) -> None:
        """50、100、150 客户应分别得到约定的整数上下界。"""

        protocol = BalanceProtocol(depot_count=5, tolerance=0.5)
        self.assertEqual(protocol.bounds(50), (5, 15))
        self.assertEqual(protocol.bounds(100), (10, 30))
        self.assertEqual(protocol.bounds(150), (15, 45))

    def test_projection_maximizes_scores_under_bounds(self) -> None:
        """共同投影应在满足每组恰好五人的同时保留尽可能多高分选择。"""

        scores = np.zeros((10, 2), dtype=np.float64)
        scores[:6, 0] = 10.0
        scores[6:, 1] = 10.0
        assignment = project_scores_to_balanced_assignment(scores, 5, 5)
        sizes = assignment_group_sizes(assignment, 2)

        np.testing.assert_array_equal(sizes, [5, 5])
        self.assertEqual(int(np.sum(assignment[:6] == 0)), 5)
        self.assertEqual(int(np.sum(assignment[6:] == 1)), 4)

    def test_repair_prioritizes_minimum_number_of_changes(self) -> None:
        """单仓划分修复到 5--15 边界时最少必须移动 35 名客户。"""

        original = np.zeros(50, dtype=np.int64)
        pair_costs = np.tile(np.arange(5, dtype=np.float64), (50, 1))
        repaired = repair_assignment_minimum_change(
            original, pair_costs, lower_bound=5, upper_bound=15
        )
        diagnostics = balance_diagnostics(repaired, 5, 5, 15)

        self.assertTrue(diagnostics['feasible'])
        self.assertEqual(diagnostics['group_sizes'][0], 15)
        self.assertAlmostEqual(
            assignment_change_fraction(original, repaired), 35 / 50
        )

    def test_balanced_nearest_and_neighbors_remain_feasible(self) -> None:
        """最近仓库基线和 relocate/swap 邻域都不能越过硬边界。"""

        pair_costs = np.zeros((50, 5), dtype=np.float64)
        for customer in range(50):
            pair_costs[customer, customer % 5] = -1.0
        assignment = balanced_nearest_assignment(pair_costs, 5, 15)
        neighbors = generate_feasible_neighbors(
            assignment,
            depot_count=5,
            lower_bound=5,
            upper_bound=15,
            seed=261211,
            candidate_count=40,
        )

        self.assertTrue(balance_diagnostics(assignment, 5, 5, 15)['feasible'])
        self.assertEqual(len(neighbors), 40)
        self.assertTrue(all(
            balance_diagnostics(item, 5, 5, 15)['feasible']
            for item in neighbors
        ))


class BalanceSummaryTest(unittest.TestCase):
    """验证 E2c 汇总只用可行候选排序，并以 MST-Repair 为正式基线。"""

    @staticmethod
    def _evaluation(
        candidate_id: str,
        sources: list[str],
        proxy_cost: float,
        exact_cost: float,
        sizes: list[int],
        *,
        feasible: bool,
        source_metadata: dict | None = None,
    ) -> dict:
        """构造最小完整候选报告；输入成本与平衡信息，输出测试字典。"""

        return {
            'status': 'complete',
            'candidate_id': candidate_id,
            'sources': sources,
            'proxy_cost': proxy_cost,
            'cost': exact_cost,
            'group_sizes': sizes,
            'phase2_seconds': 1.0,
            'phase3_seconds': 2.0,
            'groups': [],
            'candidate_metadata': {
                'balance': {
                    'feasible': feasible,
                    'group_size_cv': float(np.std(sizes) / np.mean(sizes)),
                },
                'source_metadata': source_metadata or {},
            },
            'solver_quality': {
                'all_groups_optimal': True,
                'max_relative_gap': 0.0,
            },
        }

    def test_summary_separates_original_reference_from_formal_baseline(self) -> None:
        """非法 Original-MST 不应进入排序，可行模型应与 MST-Repair 比较。"""

        with tempfile.TemporaryDirectory() as temporary:
            audit_dir = Path(temporary) / 'audit'
            output_dir = Path(temporary) / 'summary'
            (audit_dir / 'instances').mkdir(parents=True)
            manifest = {
                'status': 'complete',
                'audit_instance_ids': ['toy-i0005'],
                'balance_protocol': {
                    'depot_count': 5,
                    'lower_customers_per_depot': 5,
                    'upper_customers_per_depot': 15,
                },
            }
            (audit_dir / 'balance_pilot_manifest.json').write_text(
                json.dumps(manifest), encoding='utf-8'
            )
            evaluations = {
                'original': self._evaluation(
                    'original', ['original_mst'], 80.0, 100.0,
                    [50, 0, 0, 0, 0], feasible=False,
                ),
                'repair': self._evaluation(
                    'repair', ['mst_repair'], 110.0, 110.0,
                    [15, 10, 10, 10, 5], feasible=True,
                    source_metadata={'mst_repair': {'changed_fraction': 0.7}},
                ),
                'model': self._evaluation(
                    'model', ['glop'], 100.0, 105.0,
                    [10, 10, 10, 10, 10], feasible=True,
                    source_metadata={
                        'glop': {
                            'raw_group_sizes': [50, 0, 0, 0, 0],
                            'projection_changed_fraction': 0.8,
                        }
                    },
                ),
            }
            report = {
                'instance_id': 'toy-i0005',
                'status': 'complete',
                'evaluations': evaluations,
            }
            (audit_dir / 'instances' / 'toy-i0005.json').write_text(
                json.dumps(report), encoding='utf-8'
            )

            payload = summarize_balance_pilot(argparse.Namespace(
                audit_dir=audit_dir,
                output_dir=output_dir,
            ))

            self.assertEqual(payload['status'], 'complete')
            self.assertEqual(payload['formal_candidate_count'], 2)
            self.assertEqual(payload['feasible_candidate_rate'], 1.0)
            self.assertAlmostEqual(
                payload['mean_balance_price_vs_original_mst'], 0.10
            )
            self.assertAlmostEqual(
                payload['mean_proxy_selected_exact_improvement_vs_mst_repair'],
                5 / 110,
            )
            self.assertEqual(
                payload['instance_rows'][0]['proxy_best_sources'], 'glop'
            )
            self.assertTrue((output_dir / 'balance_pilot_sources.csv').exists())
            self.assertTrue((output_dir / 'README.md').exists())


if __name__ == '__main__':
    unittest.main()
