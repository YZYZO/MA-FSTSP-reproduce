"""七方法扩规模报告基线审计与实例校正合并的独立测试。"""

from __future__ import annotations

import unittest

from scripts.analyze_seven_method_scale_pilot import analyze_scale_report
from scripts.merge_seven_method_scale_reports import merge_scale_reports


def _method_record(baseline: float, best: float) -> dict:
    """构造基线一致性分析需要的最小方法结果。"""

    return {
        'search': {},
        'exact_validation': {
            'baseline_true_cost': baseline,
            'best_true_cost': best,
            'cost_improvement_vs_baseline': (baseline - best) / baseline,
            'selection_regret': 0.0,
            'exact_pool_spearman': None,
            'evaluated_candidate_count': 2,
        },
        'phase2_timeout_diagnostics': {},
        'elapsed_seconds': 1.0,
    }


class SevenMethodScaleReportMergeTest(unittest.TestCase):
    """验证不一致基线可见，并能通过独立校正实例替换。"""

    def test_override_replaces_only_target_instance_and_repairs_baseline(self):
        """校正报告应替换目标实例，同时保留基础报告中的其他实例。"""

        base = {
            'status': 'complete',
            'objective': 'final_delivery_cost_only',
            'configuration': {'methods': ['a', 'b']},
            'models': {},
            'instances': {
                'target': {
                    'customer_count': 150,
                    'methods': {
                        'a': _method_record(10.0, 9.0),
                        'b': _method_record(12.0, 11.0),
                    },
                },
                'kept': {
                    'customer_count': 50,
                    'methods': {
                        'a': _method_record(5.0, 5.0),
                        'b': _method_record(5.0, 5.0),
                    },
                },
            },
        }
        override = {
            'instances': {
                'target': {
                    'customer_count': 150,
                    'methods': {
                        'a': _method_record(8.0, 8.0),
                        'b': _method_record(8.0, 7.0),
                    },
                },
            },
        }

        self.assertFalse(analyze_scale_report(base)['all_baselines_consistent'])
        merged = merge_scale_reports(base, [('override.json', override)])
        analysis = analyze_scale_report(merged)

        self.assertTrue(analysis['all_baselines_consistent'])
        self.assertEqual(merged['instances']['kept'], base['instances']['kept'])
        self.assertEqual(
            merged['corrections'][0]['replaced_instance_ids'],
            ['target'],
        )


if __name__ == '__main__':
    unittest.main()
