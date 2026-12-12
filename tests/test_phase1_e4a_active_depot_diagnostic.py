"""E4a 活跃仓库候选生成和成本曲线汇总的独立测试。"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.run_phase1_e4a_active_depot_diagnostic import (
    active_mst_repair_assignment,
    active_nearest_assignment,
    search_active_subset_teacher,
)
from scripts.summarize_phase1_e4a_active_depot_diagnostic import (
    summarize_active_depot_diagnostic,
)


class _ToyEvaluator:
    """用确定性客户—仓库偏好模拟冻结成本代理。"""

    def score(self, instance_ids: list[str], assignments: np.ndarray) -> np.ndarray:
        """输入实例编号和分配批次，输出仓库下标加权代理成本。"""

        weights = np.arange(assignments.shape[1], dtype=np.float64) + 1.0
        return (assignments * weights[None, :]).sum(axis=1)


class ActiveSubsetGenerationTest(unittest.TestCase):
    """验证候选始终且恰好使用指定仓库子集。"""

    def test_nearest_and_mst_repair_activate_every_selected_depot(self) -> None:
        """道路最近与MST修复都应只使用仓库1、3，并保证二者非空。"""

        pair_costs = np.asarray([
            [9, 1, 9, 5, 9],
            [9, 2, 9, 4, 9],
            [9, 5, 9, 1, 9],
            [9, 4, 9, 2, 9],
            [9, 3, 9, 3, 9],
        ], dtype=np.float64)
        mst = np.asarray([0, 0, 4, 4, 4], dtype=np.int64)
        active = (1, 3)

        nearest = active_nearest_assignment(pair_costs, active)
        repaired = active_mst_repair_assignment(mst, pair_costs, active)

        self.assertEqual(set(nearest.tolist()), {1, 3})
        self.assertEqual(set(repaired.tolist()), {1, 3})

    def test_subset_teacher_keeps_exact_active_set(self) -> None:
        """代理邻域搜索不能引入仓库0、2、4或清空指定仓库。"""

        pair_costs = np.tile(
            np.asarray([5, 1, 5, 2, 5], dtype=np.float64), (10, 1)
        )
        result = search_active_subset_teacher(
            'toy',
            np.zeros(10, dtype=np.int64),
            pair_costs,
            (1, 3),
            _ToyEvaluator(),
            seed=261212,
            local_rounds=3,
            neighbors_per_round=12,
        )

        self.assertEqual(set(result['assignment'].tolist()), {1, 3})
        self.assertGreaterEqual(result['accepted_local_rounds'], 0)


class ActiveDepotSummaryTest(unittest.TestCase):
    """验证不同实例由不同活跃仓库数获胜时支持显式激活假设。"""

    @staticmethod
    def _evaluation(
        candidate_id: str,
        source: str,
        proxy_cost: float,
        exact_cost: float,
        active_depots: list[int] | None,
    ) -> dict:
        """构造一个最小完整真实评价。"""

        source_metadata = {}
        if active_depots is not None:
            source_metadata[source] = {
                'active_count': len(active_depots),
                'active_depots': active_depots,
                'selection_mode': 'proxy_subset',
            }
        return {
            'status': 'complete',
            'candidate_id': candidate_id,
            'sources': [source],
            'proxy_cost': proxy_cost,
            'cost': exact_cost,
            'candidate_metadata': {
                'source_metadata': source_metadata,
            },
            'solver_quality': {
                'all_groups_optimal': True,
                'max_relative_gap': 0.0,
            },
        }

    def _write_fixture(self, audit_dir: Path) -> None:
        """写出一个k=1获胜、一个k=2获胜的两实例审计。"""

        instance_ids = ['toy-i0010', 'toy-i0011']
        manifest = {
            'status': 'complete',
            'scope': 'synthetic active-count diagnostic',
            'diagnostic_instance_ids': instance_ids,
            'active_counts': [1, 2],
        }
        audit_dir.mkdir(parents=True)
        (audit_dir / 'instances').mkdir()
        (audit_dir / 'active_depot_manifest.json').write_text(
            json.dumps(manifest), encoding='utf-8'
        )
        costs = {
            'toy-i0010': {'k1': (85, 90), 'k2': (80, 95)},
            'toy-i0011': {'k1': (100, 105), 'k2': (90, 92)},
        }
        for instance_id in instance_ids:
            evaluations = [
                self._evaluation('mst', 'mst', 100, 100, None),
                self._evaluation(
                    'k1', 'k1_proxy_subset_00',
                    costs[instance_id]['k1'][0],
                    costs[instance_id]['k1'][1],
                    [0],
                ),
                self._evaluation(
                    'k2', 'k2_proxy_subset_00',
                    costs[instance_id]['k2'][0],
                    costs[instance_id]['k2'][1],
                    [0, 1],
                ),
            ]
            report = {
                'status': 'complete',
                'instance_id': instance_id,
                'evaluations': {
                    item['candidate_id']: item for item in evaluations
                },
            }
            (audit_dir / 'instances' / f'{instance_id}.json').write_text(
                json.dumps(report), encoding='utf-8'
            )

    def test_summary_supports_activation_when_best_k_varies(self) -> None:
        """k=1和k=2各胜一次时应支持显式仓库激活层。"""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit_dir = root / 'audit'
            output_dir = root / 'summary'
            self._write_fixture(audit_dir)

            payload = summarize_active_depot_diagnostic(argparse.Namespace(
                audit_dir=audit_dir,
                output_dir=output_dir,
            ))

            self.assertEqual(payload['status'], 'complete')
            self.assertEqual(payload['observed_best_k_counts'], {'1': 1, '2': 1})
            self.assertTrue(
                payload['hypothesis_test']['supports_explicit_activation']
            )
            self.assertEqual(
                payload['hypothesis_test']['single_depot_best_instance_count'], 1
            )
            self.assertEqual(
                payload['hypothesis_test']['multi_depot_best_instance_count'], 1
            )
            self.assertTrue((output_dir / 'active_depot_cost_curves.csv').exists())
            self.assertTrue((output_dir / 'README.md').exists())


if __name__ == '__main__':
    unittest.main()
