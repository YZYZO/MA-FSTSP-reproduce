"""E2 真实奖励审计与硬负样本导出的独立测试。"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.summarize_phase1_e2_reward_audit import summarize_reward_audit
from src.phase1_e2_reward_audit import (
    build_reward_audit_candidates,
    group_sizes,
    save_hard_negative_npz,
    summarize_solver_quality,
)
from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


class Phase1E2RewardAuditTests(unittest.TestCase):
    """验证奖励审计候选协议、硬负样本格式与排序反转统计。"""

    @staticmethod
    def _instance(instance_id: str = 'audit-unit') -> PartitionInstance:
        """
        构造小型三仓六客户实例。

        输入：可选实例标识。
        输出：尺寸合法的 PartitionInstance。
        逻辑：本测试只验证分配协议，因此距离使用简单正矩阵。
        """

        node_count = 9
        distance = np.ones((node_count, node_count), dtype=np.float64)
        np.fill_diagonal(distance, 0.0)
        return PartitionInstance(
            instance_id=instance_id,
            node_ids=np.arange(node_count).astype(str),
            coordinates=np.arange(node_count * 2, dtype=float).reshape(node_count, 2),
            truck_distance=distance.copy(),
            drone_distance=distance.copy(),
            depot_count=3,
            drone_count=3,
            drone_limit=1.5,
            drone_speed=1.6,
        )

    def test_candidate_builder_deduplicates_teacher_and_paper_outputs(self) -> None:
        """教师和 GLOP 若等于单仓候选，应合并来源且只保留一次真实求解。"""

        instance = self._instance()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset = root / 'data'
            target = root / 'target'
            PartitionPrediction(
                method='mst',
                instance_id=instance.instance_id,
                assignment=[0, 1, 2, 0, 1, 2],
            ).save(dataset / 'mst_baseline' / f'{instance.instance_id}.json')

            teacher_path = (
                target / 'teacher_labels' / 'validation' / f'{instance.instance_id}.json'
            )
            teacher_path.parent.mkdir(parents=True, exist_ok=True)
            teacher_path.write_text(
                json.dumps({'teacher_assignment': [0] * 6}), encoding='utf-8'
            )
            for method, assignment in (
                ('glop', [0] * 6),
                ('ncc', [0, 1, 2, 0, 1, 2]),
            ):
                PartitionPrediction(
                    method=method,
                    instance_id=instance.instance_id,
                    assignment=assignment,
                ).save(
                    target
                    / 'methods'
                    / method
                    / 'validation_predictions'
                    / instance.instance_id
                    / 'prediction.json'
                )

            candidates = build_reward_audit_candidates(
                instance, dataset, target, paper_methods=('glop', 'ncc')
            )
            # MST 与 NCC 相同，教师与 GLOP 又和 collapsed_0 相同，因此仅剩四个唯一向量。
            self.assertEqual(len(candidates), 4)
            collapsed_zero = next(
                candidate for candidate in candidates if 'collapsed_0' in candidate.sources
            )
            self.assertEqual(
                collapsed_zero.sources, ['collapsed_0', 'teacher', 'glop']
            )
            baseline = next(candidate for candidate in candidates if 'mst' in candidate.sources)
            self.assertEqual(baseline.sources, ['mst', 'ncc'])

    def test_group_sizes_and_solver_quality_keep_empty_groups_and_gap(self) -> None:
        """分组诊断应保留空仓库，并准确汇总 FEASIBLE 组的最差 gap。"""

        self.assertEqual(group_sizes([0, 0, 2, 2, 2, 2], 3), [2, 0, 4])
        quality = summarize_solver_quality(
            [
                {
                    'customers': [3, 4],
                    'set_tsp_diagnostics': {'status': 'OPTIMAL', 'relative_gap': 0.0},
                },
                {'customers': [], 'set_tsp_diagnostics': None},
                {
                    'customers': [5, 6, 7, 8],
                    'set_tsp_diagnostics': {'status': 'FEASIBLE', 'relative_gap': 0.08},
                },
            ]
        )
        self.assertFalse(quality['all_groups_optimal'])
        self.assertAlmostEqual(quality['max_relative_gap'], 0.08)
        self.assertEqual(quality['status_counts'], {'OPTIMAL': 1, 'FEASIBLE': 1})

    def test_hard_negative_npz_is_compatible_with_existing_loader_schema(self) -> None:
        """硬负样本应包含旧成本代理加载器所需的全部 schema v3 字段。"""

        model = SimpleNamespace(
            depots=np.asarray([0, 1, 2]),
            cities=np.asarray([3, 4, 5, 6, 7, 8]),
            drone=3,
            limit=1.5,
            speed=1.6,
            theta=(0.5, 0.5),
        )
        oracle = SimpleNamespace(
            convex_sets={city: [city, city + 100] for city in model.cities}
        )
        groups = []
        for depot_index, customers in enumerate(([3, 4], [], [5, 6, 7, 8])):
            groups.append({
                'depot_index': depot_index,
                'depot_node': int(model.depots[depot_index]),
                'customers': list(customers),
                'cost': float(len(customers)),
                'phase2_seconds': 1.0 if customers else 0.0,
                'phase3_seconds': 0.5 if customers else 0.0,
                'set_tsp_diagnostics': (
                    {'status': 'OPTIMAL', 'relative_gap': 0.0} if customers else None
                ),
                'visit_route': [int(model.depots[depot_index]), *customers, int(model.depots[depot_index])],
            })
        exact = {
            'assignment': [0, 0, 2, 2, 2, 2],
            'cost': 6.0,
            'elapsed_seconds': 3.0,
            'groups': groups,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / 'hard.npz'
            save_hard_negative_npz(
                output,
                source_instance_id='audit-unit',
                partition_name='candidate_01__collapsed_0',
                model=model,
                oracle=oracle,
                exact=exact,
                audit_metadata={'proxy_cost': 5.0, 'sources': ['collapsed_0']},
            )
            with np.load(output, allow_pickle=False) as archive:
                required = {
                    'depots',
                    'cities',
                    'stsp_cost',
                    'phase_costs',
                    'phase2_orders_json',
                    'source_instance_ids',
                    'partition_names',
                    'partition_assignments',
                    'audit_metadata_json',
                }
                self.assertTrue(required.issubset(archive.files))
                self.assertEqual(archive['partition_assignments'].shape, (1, 6))
                self.assertAlmostEqual(float(archive['stsp_cost'][0]), 6.0)

    def test_summary_reports_complete_ranking_reversal_and_selection_regret(self) -> None:
        """代理最优完全反序时，汇总应给出零排序准确率和正选择后悔。"""

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            audit_dir = root / 'audit'
            summary_dir = root / 'summary'
            manifest = {
                'status': 'complete',
                'audit_instance_ids': ['audit-unit'],
                'solver_protocol': {'set_tsp_time_limit': 600},
            }
            audit_dir.mkdir(parents=True)
            (audit_dir / 'audit_manifest.json').write_text(
                json.dumps(manifest), encoding='utf-8'
            )

            def evaluation(candidate_id, source, proxy_cost, exact_cost, sizes):
                """构造汇总测试用的完整候选评价字典。"""

                return {
                    'status': 'complete',
                    'candidate_id': candidate_id,
                    'sources': [source],
                    'proxy_cost': proxy_cost,
                    'cost': exact_cost,
                    'group_sizes': sizes,
                    'phase2_seconds': 1.0,
                    'phase3_seconds': 1.0,
                    'solver_quality': {
                        'all_groups_optimal': True,
                        'max_relative_gap': 0.0,
                    },
                }

            report = {
                'instance_id': 'audit-unit',
                'evaluations': {
                    'candidate_00': evaluation('candidate_00', 'mst', 10.0, 10.0, [2, 2, 2]),
                    'candidate_01': evaluation('candidate_01', 'collapsed_0', 8.0, 12.0, [6, 0, 0]),
                    'candidate_02': evaluation('candidate_02', 'ncc', 11.0, 9.0, [2, 2, 2]),
                },
            }
            instance_dir = audit_dir / 'instances'
            instance_dir.mkdir()
            (instance_dir / 'audit-unit.json').write_text(
                json.dumps(report), encoding='utf-8'
            )
            hard_dir = audit_dir / 'hard_negative_dataset'
            hard_dir.mkdir()
            (hard_dir / 'placeholder.npz').touch()

            summary = summarize_reward_audit(
                argparse.Namespace(audit_dir=audit_dir, output_dir=summary_dir)
            )
            self.assertEqual(summary['instance_count'], 1)
            self.assertAlmostEqual(summary['mean_pairwise_order_accuracy'], 0.0)
            self.assertAlmostEqual(summary['mean_proxy_selection_regret'], 1.0 / 3.0)
            self.assertEqual(summary['ranking_reversal_vs_mst_count'], 2)
            self.assertTrue((summary_dir / 'candidate_comparison.csv').exists())
            self.assertTrue((summary_dir / 'README.md').exists())


if __name__ == '__main__':
    unittest.main()
