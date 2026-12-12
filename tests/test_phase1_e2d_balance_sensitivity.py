"""E2d 约束敏感性协议和配对汇总的独立测试。"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_phase1_e2c_balance_pilot import build_parser as build_pilot_parser
from scripts.summarize_phase1_e2d_balance_sensitivity import (
    summarize_balance_sensitivity,
)
from src.phase1_e2_balance import BalanceProtocol


class BalanceSensitivityProtocolTest(unittest.TestCase):
    """验证 3--17 协议和精简候选命令行入口。"""

    def test_relaxed_tolerance_produces_three_to_seventeen(self) -> None:
        """五仓五十客户、允许平均值上下70%时应得到3--17。"""

        protocol = BalanceProtocol(depot_count=5, tolerance=0.7)
        self.assertEqual(protocol.bounds(50), (3, 17))

    def test_pilot_parser_can_select_methods_and_omit_original(self) -> None:
        """E2d 应只加载 NCC/GLOP，并允许复用既有 Original-MST。"""

        args = build_pilot_parser().parse_args([
            '--dataset-dir', 'data',
            '--target-run-dir', 'target',
            '--surrogate-checkpoint', 'proxy.pt',
            '--output-dir', 'output',
            '--methods', 'ncc', 'glop',
            '--omit-original-mst',
        ])
        self.assertEqual(args.methods, ['ncc', 'glop'])
        self.assertTrue(args.omit_original_mst)


class BalanceSensitivitySummaryTest(unittest.TestCase):
    """验证严格与放宽协议使用共同 Original-MST 做配对比较。"""

    @staticmethod
    def _evaluation(
        candidate_id: str,
        source: str,
        proxy_cost: float,
        exact_cost: float,
        sizes: list[int],
        *,
        changed_fraction: float | None = None,
    ) -> dict:
        """构造最小完整评价；输入来源、成本和平衡信息，输出候选字典。"""

        metadata = {}
        if changed_fraction is not None:
            metadata['changed_fraction'] = changed_fraction
        return {
            'status': 'complete',
            'candidate_id': candidate_id,
            'sources': [source],
            'proxy_cost': proxy_cost,
            'cost': exact_cost,
            'group_sizes': sizes,
            'candidate_metadata': {
                'balance': {'feasible': source != 'original_mst'},
                'source_metadata': {source: metadata},
            },
            'solver_quality': {
                'all_groups_optimal': True,
                'max_relative_gap': 0.0,
            },
        }

    def _write_protocol(
        self,
        root: Path,
        bounds: tuple[int, int],
        reports: dict[str, dict],
    ) -> None:
        """写出合成协议清单和实例报告。"""

        (root / 'instances').mkdir(parents=True)
        manifest = {
            'status': 'complete',
            'audit_instance_ids': sorted(reports),
            'balance_protocol': {
                'depot_count': 5,
                'customer_count': 50,
                'lower_customers_per_depot': bounds[0],
                'upper_customers_per_depot': bounds[1],
            },
        }
        (root / 'balance_pilot_manifest.json').write_text(
            json.dumps(manifest), encoding='utf-8'
        )
        for instance_id, report in reports.items():
            (root / 'instances' / f'{instance_id}.json').write_text(
                json.dumps(report), encoding='utf-8'
            )

    def _report(
        self,
        instance_id: str,
        *,
        strict: bool,
    ) -> dict:
        """构造一个严格或放宽协议报告，并加入应被过滤的 DeepMDV。"""

        if strict:
            values = [
                self._evaluation('original', 'original_mst', 100, 100,
                                 [2, 22, 10, 13, 3]),
                self._evaluation('repair', 'mst_repair', 118, 120,
                                 [5, 15, 10, 15, 5], changed_fraction=0.30),
                self._evaluation('nearest', 'balanced_nearest', 110, 110,
                                 [10, 10, 10, 10, 10]),
                self._evaluation('ncc', 'ncc', 112, 112,
                                 [9, 11, 10, 10, 10], changed_fraction=0.08),
                self._evaluation('glop', 'glop', 128, 130,
                                 [15, 5, 15, 10, 5], changed_fraction=0.60),
                self._evaluation('teacher', 'constrained_teacher', 108, 108,
                                 [11, 9, 10, 10, 10]),
                self._evaluation('ignored', 'deepmdv', 90, 90,
                                 [15, 5, 15, 10, 5], changed_fraction=0.70),
            ]
        else:
            values = [
                self._evaluation('repair', 'mst_repair', 107, 108,
                                 [3, 17, 10, 17, 3], changed_fraction=0.15),
                self._evaluation('nearest', 'balanced_nearest', 104, 104,
                                 [10, 10, 10, 10, 10]),
                self._evaluation('ncc', 'ncc', 102, 102,
                                 [8, 12, 10, 10, 10], changed_fraction=0.04),
                self._evaluation('glop', 'glop', 114, 115,
                                 [17, 3, 17, 10, 3], changed_fraction=0.50),
                self._evaluation('teacher', 'constrained_teacher', 105, 105,
                                 [12, 8, 10, 10, 10]),
                self._evaluation('ignored', 'deepmdv', 80, 80,
                                 [17, 3, 17, 10, 3], changed_fraction=0.66),
            ]
        return {
            'instance_id': instance_id,
            'status': 'complete',
            'evaluations': {
                item['candidate_id']: item for item in values
            },
        }

    def test_summary_filters_nonrepresentative_methods_and_freezes_relaxed(self) -> None:
        """DeepMDV 不应改变协议选择，3--17 的观察代价2%应通过判据。"""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            strict_root = root / 'strict'
            relaxed_root = root / 'relaxed'
            output_root = root / 'summary'
            instance_ids = ['toy-i0005', 'toy-i0006']
            self._write_protocol(
                strict_root,
                (5, 15),
                {
                    instance_id: self._report(instance_id, strict=True)
                    for instance_id in instance_ids
                },
            )
            self._write_protocol(
                relaxed_root,
                (3, 17),
                {
                    instance_id: self._report(instance_id, strict=False)
                    for instance_id in instance_ids
                },
            )

            payload = summarize_balance_sensitivity(argparse.Namespace(
                strict_audit_dir=strict_root,
                relaxed_audit_dir=relaxed_root,
                output_dir=output_root,
            ))

            self.assertEqual(payload['status'], 'complete')
            self.assertEqual(payload['paired_instance_count'], 2)
            self.assertTrue(payload['decision']['freeze_relaxed_protocol'])
            relaxed = payload['protocol_summaries'][1]
            self.assertAlmostEqual(
                relaxed['mean_observed_best_price_vs_original_mst'], 0.02
            )
            self.assertAlmostEqual(
                relaxed['mean_mst_repair_changed_fraction'], 0.15
            )
            self.assertNotIn('deepmdv', payload['representative_sources'])
            self.assertTrue(
                (output_root / 'balance_sensitivity_source_summary.csv').exists()
            )
            self.assertTrue((output_root / 'README.md').exists())


if __name__ == '__main__':
    unittest.main()
