"""E3a 无平衡约束候选去重和诊断汇总的独立测试。"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.run_phase1_e3a_unconstrained_diagnostic import _add_candidate
from scripts.summarize_phase1_e3a_unconstrained_diagnostic import (
    summarize_diagnostic,
)


class E3aCandidateTest(unittest.TestCase):
    """验证不同论文来源的相同完整划分只进入一次真实求解。"""

    def test_identical_assignments_merge_sources_and_keep_diagnostics(self) -> None:
        """两个单仓方法输出相同时应合并来源并记录单仓行为。"""

        archive = {}
        assignment = np.zeros(50, dtype=np.int64)
        _add_candidate(
            archive,
            assignment,
            'deepmdv',
            depot_count=5,
            source_metadata={'training_mode': 'reinforce'},
        )
        _add_candidate(
            archive,
            assignment,
            'dpn',
            depot_count=5,
            source_metadata={'training_mode': 'reinforce'},
        )

        self.assertEqual(len(archive), 1)
        candidate = next(iter(archive.values()))
        self.assertEqual(candidate.sources, ['deepmdv', 'dpn'])
        diagnostics = candidate.metadata['partition_diagnostics']
        self.assertEqual(diagnostics['active_depots'], 1)
        self.assertEqual(diagnostics['max_group_share'], 1.0)


class E3aSummaryTest(unittest.TestCase):
    """验证共享划分展开、真实改进和单仓率的汇总口径。"""

    @staticmethod
    def _evaluation(
        candidate_id: str,
        sources: list[str],
        proxy_cost: float,
        exact_cost: float,
        group_sizes: list[int],
    ) -> dict:
        """构造一个完整候选评价；输入来源和成本，输出报告字典。"""

        sizes = np.asarray(group_sizes, dtype=np.float64)
        active = int(np.count_nonzero(sizes))
        mean_size = float(sizes.mean())
        return {
            'status': 'complete',
            'candidate_id': candidate_id,
            'sources': sources,
            'proxy_cost': proxy_cost,
            'cost': exact_cost,
            'group_sizes': group_sizes,
            'phase2_seconds': 1.0,
            'phase3_seconds': 2.0,
            'candidate_metadata': {
                'partition_diagnostics': {
                    'group_sizes': group_sizes,
                    'active_depots': active,
                    'empty_depots': 5 - active,
                    'max_group_share': float(sizes.max() / sizes.sum()),
                    'group_size_cv': float(sizes.std() / mean_size),
                }
            },
            'solver_quality': {
                'all_groups_optimal': True,
                'max_relative_gap': 0.0,
            },
        }

    def _write_fixture(self, audit_dir: Path) -> None:
        """写出两个实例、五个名义来源和四个唯一候选的合成审计。"""

        instance_ids = ['toy-i0010', 'toy-i0011']
        manifest = {
            'status': 'complete',
            'scope': 'synthetic single-seed diagnostic',
            'diagnostic_instance_ids': instance_ids,
            'baselines': ['mst', 'nearest'],
            'methods': ['deepmdv', 'dpn', 'ncc'],
            'nominal_source_count_per_instance': 5,
        }
        audit_dir.mkdir(parents=True)
        (audit_dir / 'instances').mkdir()
        (audit_dir / 'diagnostic_manifest.json').write_text(
            json.dumps(manifest), encoding='utf-8'
        )
        for instance_id in instance_ids:
            evaluations = [
                self._evaluation('mst', ['mst'], 100, 100,
                                 [10, 10, 10, 10, 10]),
                self._evaluation('nearest', ['nearest'], 95, 98,
                                 [11, 9, 10, 10, 10]),
                self._evaluation('collapsed', ['deepmdv', 'dpn'], 80, 110,
                                 [50, 0, 0, 0, 0]),
                self._evaluation('ncc', ['ncc'], 90, 95,
                                 [8, 9, 13, 11, 9]),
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

    def test_summary_expands_shared_sources_without_double_counting_solves(self) -> None:
        """名义十次来源评价应只计八个唯一求解，且NCC真实改进为5%。"""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audit_dir = root / 'audit'
            output_dir = root / 'summary'
            self._write_fixture(audit_dir)

            payload = summarize_diagnostic(argparse.Namespace(
                audit_dir=audit_dir,
                output_dir=output_dir,
                bootstrap_samples=500,
                bootstrap_seed=261212,
            ))

            self.assertEqual(payload['status'], 'complete')
            self.assertEqual(payload['nominal_source_evaluation_count'], 10)
            self.assertEqual(payload['unique_candidate_count'], 8)
            self.assertAlmostEqual(payload['deduplication_saving_rate'], 0.2)
            summaries = {
                row['source']: row for row in payload['source_summary']
            }
            self.assertAlmostEqual(
                summaries['ncc']['mean_exact_improvement_vs_mst'], 0.05
            )
            self.assertEqual(summaries['ncc']['exact_best_instance_count'], 2)
            self.assertEqual(summaries['deepmdv']['single_depot_rate'], 1.0)
            self.assertEqual(summaries['deepmdv']['shared_assignment_rate'], 1.0)
            self.assertAlmostEqual(
                summaries['deepmdv']['mean_exact_improvement_vs_mst'], -0.10
            )
            self.assertTrue((output_dir / 'README.md').exists())


if __name__ == '__main__':
    unittest.main()
