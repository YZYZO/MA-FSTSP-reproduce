"""E2 目标场景数据、奖励与续跑接口的独立测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_phase1_e2_exact_pilot import collect_rows
from src.phase1_e2_protocol import (
    E2_OBJECTIVE_PROTOCOL,
    instance_signature,
    mst_relative_improvement,
    partition_diagnostics,
    select_instance_paths,
    split_seed,
)


class TestPhase1E2Protocol(unittest.TestCase):
    """验证 E2 不把负载均衡误写成优化目标，并保持数据切分独立。"""

    def test_objective_allows_empty_depots_without_balance_penalty(self):
        """空仓库必须合法，均衡度只能诊断而不能加入奖励。"""

        self.assertTrue(E2_OBJECTIVE_PROTOCOL.empty_depots_allowed)
        self.assertFalse(E2_OBJECTIVE_PROTOCOL.hard_balance_constraint)
        self.assertFalse(E2_OBJECTIVE_PROTOCOL.balance_penalty_in_reward)
        self.assertEqual(
            E2_OBJECTIVE_PROTOCOL.primary_objective,
            'minimize_exact_phase23_total_cost',
        )

    def test_reward_is_only_relative_final_cost(self):
        """训练奖励应只反映相对 MST 的最终成本改进。"""

        self.assertAlmostEqual(mst_relative_improvement(90.0, 100.0), 0.1)
        self.assertAlmostEqual(mst_relative_improvement(100.0, 100.0), 0.0)
        self.assertAlmostEqual(mst_relative_improvement(120.0, 100.0), -0.2)

    def test_partition_diagnostics_keep_zero_sized_groups(self):
        """极端单仓划分应保留四个零组并报告负载塌缩。"""

        diagnostics = partition_diagnostics([0, 0, 0, 0], depot_count=5)
        self.assertEqual(diagnostics['group_sizes'], [4, 0, 0, 0, 0])
        self.assertEqual(diagnostics['active_depots'], 1)
        self.assertEqual(diagnostics['empty_depots'], 4)
        self.assertEqual(diagnostics['max_group_share'], 1.0)

    def test_split_seeds_and_instance_signatures_are_distinct(self):
        """训练与验证必须使用独立随机流，签名应保留仓库和客户顺序。"""

        self.assertNotEqual(split_seed(261208, 0, 50), split_seed(261208, 1, 50))
        self.assertNotEqual(
            instance_signature([1, 2], [3, 4]),
            instance_signature([2, 1], [3, 4]),
        )

    def test_instance_limit_selects_stable_prefix(self):
        """真实奖励校准只取排序后首个实例，正式复核仍能选择全部。"""

        with tempfile.TemporaryDirectory() as temporary_directory:
            instance_dir = Path(temporary_directory) / 'instances'
            instance_dir.mkdir()
            for name in ('c.npz', 'a.npz', 'b.npz'):
                (instance_dir / name).touch()
            limited = select_instance_paths(Path(temporary_directory), 1)
            complete = select_instance_paths(Path(temporary_directory), None)
        self.assertEqual([path.name for path in limited], ['a.npz'])
        self.assertEqual([path.name for path in complete], ['a.npz', 'b.npz', 'c.npz'])

    def test_summary_records_cost_and_imbalance_separately(self):
        """汇总表中的奖励来自成本，不得因单仓划分额外扣分。"""

        with tempfile.TemporaryDirectory() as temporary_directory:
            evaluation_dir = Path(temporary_directory)
            instance_dir = evaluation_dir / 'instances'
            instance_dir.mkdir()
            report = {
                'instance_id': 'demo',
                'depot_count': 5,
                'evaluations': {
                    'mst': {
                        'status': 'complete',
                        'assignment': [0, 1, 2, 3, 4],
                        'cost': 100.0,
                    },
                    'demo_method': {
                        'status': 'complete',
                        'assignment': [0, 0, 0, 0, 0],
                        'cost': 90.0,
                    },
                },
            }
            (instance_dir / 'demo.json').write_text(
                json.dumps(report),
                encoding='utf-8',
            )
            rows = collect_rows(evaluation_dir)

        method_row = next(row for row in rows if row['method'] == 'demo_method')
        self.assertAlmostEqual(method_row['reward_vs_mst'], 0.1)
        self.assertEqual(method_row['empty_depots'], 4)


if __name__ == '__main__':
    unittest.main()
