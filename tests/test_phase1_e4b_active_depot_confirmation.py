"""E4a修正汇总与E4b等额候选确认协议的独立测试。"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.run_phase1_e4b_active_depot_confirmation import (
    build_equal_budget_pool,
    select_equal_budget_candidates,
)
from scripts.summarize_phase1_e4a_active_depot_diagnostic import (
    summarize_active_depot_diagnostic,
)


class _ToyEvaluator:
    """用客户位置和仓库下标构造确定性代理成本。"""

    def score(self, instance_ids: list[str], assignments: np.ndarray) -> np.ndarray:
        """输入实例编号与分配批次，输出每个分配的确定性代理成本。"""

        customer_weights = np.arange(assignments.shape[1], dtype=np.float64) + 1.0
        return (
            (assignments.astype(np.float64) + 1.0)
            * customer_weights[None, :]
        ).sum(axis=1)


class EqualBudgetCandidateTest(unittest.TestCase):
    """验证每个活跃仓库数都能获得相同数量的唯一候选。"""

    def test_all_active_counts_receive_five_unique_candidates(self) -> None:
        """五种k均应选出5个候选，且五仓预算中必须包含MST。"""

        customer_count = 10
        depot_count = 5
        pair_costs = np.asarray([
            [abs(customer - depot * 2) + depot * 0.1 for depot in range(5)]
            for customer in range(customer_count)
        ], dtype=np.float64)
        mst = np.asarray([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int64)
        pools = build_equal_budget_pool(
            'toy-instance',
            mst,
            pair_costs,
            depot_count,
            _ToyEvaluator(),
            seed=261213,
            search_restarts=1,
            local_rounds=1,
            neighbors_per_round=8,
            minimum_pool_size=5,
        )

        for active_count in range(1, 6):
            selected = select_equal_budget_candidates(
                pools[active_count],
                5,
                mandatory_assignment=mst if active_count == 5 else None,
            )
            keys = {
                tuple(int(value) for value in item['assignment'])
                for item in selected
            }
            self.assertEqual(len(selected), 5)
            self.assertEqual(len(keys), 5)
            self.assertTrue(all(
                len(set(int(value) for value in item['assignment']))
                == active_count
                for item in selected
            ))
        selected_five = select_equal_budget_candidates(
            pools[5], 5, mandatory_assignment=mst
        )
        self.assertIn(
            tuple(mst.tolist()),
            {tuple(item['assignment'].tolist()) for item in selected_five},
        )


class MstAwareSummaryTest(unittest.TestCase):
    """验证MST会进入自身活跃仓库数的成本曲线与全局选择。"""

    @staticmethod
    def _evaluation(
        candidate_id: str,
        sources: list[str],
        cost: float,
        proxy_cost: float,
        group_sizes: list[int],
        source_metadata: dict,
    ) -> dict:
        """构造一个带真实分组规模的最小完整评价。"""

        return {
            'status': 'complete',
            'candidate_id': candidate_id,
            'sources': sources,
            'cost': cost,
            'proxy_cost': proxy_cost,
            'group_sizes': group_sizes,
            'candidate_metadata': {'source_metadata': source_metadata},
            'solver_quality': {
                'all_groups_optimal': True,
                'max_relative_gap': 0.0,
                'nonempty_group_count': sum(size > 0 for size in group_sizes),
            },
        }

    def test_mst_can_be_global_best_for_its_actual_k(self) -> None:
        """五仓MST优于受控二仓候选时，观察最佳k必须是5而不是2。"""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit_dir = root / 'audit'
            output_dir = root / 'summary'
            (audit_dir / 'instances').mkdir(parents=True)
            manifest = {
                'status': 'complete',
                'experiment_label': 'E4b-test',
                'scope': 'synthetic mst-aware summary',
                'diagnostic_instance_ids': ['toy-i0020'],
                'active_counts': [1, 2, 3, 4, 5],
            }
            (audit_dir / 'active_depot_manifest.json').write_text(
                json.dumps(manifest), encoding='utf-8'
            )
            mst = self._evaluation(
                'mst', ['mst'], 90.0, 85.0, [2, 2, 2, 2, 2],
                {'mst': {'role': 'original_phase1_baseline'}},
            )
            controlled = self._evaluation(
                'k2', ['k2_equal_budget_00'], 100.0, 80.0,
                [5, 5, 0, 0, 0],
                {'k2_equal_budget_00': {
                    'active_count': 2,
                    'active_depots': [0, 1],
                    'selection_mode': 'equal_budget',
                }},
            )
            report = {
                'status': 'complete',
                'instance_id': 'toy-i0020',
                'evaluations': {'mst': mst, 'k2': controlled},
            }
            (audit_dir / 'instances' / 'toy-i0020.json').write_text(
                json.dumps(report), encoding='utf-8'
            )

            payload = summarize_active_depot_diagnostic(argparse.Namespace(
                audit_dir=audit_dir,
                output_dir=output_dir,
            ))

            self.assertEqual(payload['status'], 'complete')
            self.assertEqual(payload['observed_best_k_counts']['5'], 1)
            self.assertEqual(payload['observed_best_k_counts']['2'], 0)
            self.assertEqual(
                payload['instance_rows'][0]['observed_best_active_count'], 5
            )
            self.assertEqual(
                payload['instance_rows'][0]['observed_best_improvement_vs_mst'],
                0.0,
            )
            five_row = next(
                row for row in payload['active_count_summary']
                if row['active_count'] == 5
            )
            self.assertEqual(five_row['instance_count'], 1)


if __name__ == '__main__':
    unittest.main()
