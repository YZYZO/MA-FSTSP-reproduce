"""七方法 50/100/150 客户扩规模运行器与分析器的独立测试。"""

from __future__ import annotations

import unittest

from scripts.analyze_seven_method_scale_pilot import analyze_scale_report, render_markdown
from scripts.run_seven_method_scale_pilot import select_scale_instances, timeout_diagnostics
from src.phase23_cost_surrogate import HistoricalInstance


def _instance(instance_id: str, customer_count: int) -> HistoricalInstance:
    """构造只用于规模选择的最小历史实例。"""

    return HistoricalInstance(
        instance_id=instance_id,
        source_file='synthetic.npz',
        source_index=0,
        depots=(0, 1),
        cities=tuple(range(customer_count)),
        baseline_assignment=tuple(index % 2 for index in range(customer_count)),
        baseline_cost=float(customer_count),
        boundary_sizes={},
        drone_count=1,
        drone_limit=1.0,
        drone_speed=1.0,
        theta=(0.5, 0.5),
    )


def _method_record(baseline: float, best: float, phase2_seconds: float) -> dict:
    """构造扩规模分析所需的统一方法记录。"""

    improvement = (baseline - best) / baseline
    return {
        'search': {'generated_candidate_count': 10},
        'exact_validation': {
            'baseline_true_cost': baseline,
            'best_true_cost': best,
            'cost_improvement_vs_baseline': improvement,
            'selection_regret': 0.01,
            'exact_pool_spearman': 0.5,
            'evaluated_candidate_count': 4,
        },
        'phase2_timeout_diagnostics': {
            'near_time_limit_group_count': int(phase2_seconds >= 117.6),
            'max_phase2_seconds': phase2_seconds,
        },
        'elapsed_seconds': 2.0,
    }


class SevenMethodScalePilotTest(unittest.TestCase):
    """验证配对实例选择、超时诊断和按规模聚合。"""

    def test_scale_selection_uses_sorted_test_instances_only(self):
        """每种规模应稳定选择排序最靠前的三个严格测试实例。"""

        instances = {}
        test_ids = set()
        for size in (50, 100, 150):
            for suffix in ('d', 'b', 'a', 'c'):
                instance_id = f'{size}_{suffix}'
                instances[instance_id] = _instance(instance_id, size)
                test_ids.add(instance_id)
        selected = select_scale_instances(instances, test_ids, [50, 100, 150], 3)
        self.assertEqual([item.instance_id for item in selected[50]], ['50_a', '50_b', '50_c'])
        self.assertEqual([item.instance_id for item in selected[100]], ['100_a', '100_b', '100_c'])
        self.assertEqual([item.instance_id for item in selected[150]], ['150_a', '150_b', '150_c'])

    def test_timeout_diagnostics_flags_groups_near_limit(self):
        """达到时限98%的非空仓库组应被计入近超时诊断。"""

        exact = {
            'candidates': [{
                'groups': [
                    {'customers': [1], 'phase2_seconds': 118.0},
                    {'customers': [2], 'phase2_seconds': 20.0},
                    {'customers': [], 'phase2_seconds': 0.0},
                ],
            }],
        }
        diagnostics = timeout_diagnostics(exact, 120.0)
        self.assertEqual(diagnostics['reported_nonempty_group_count'], 2)
        self.assertEqual(diagnostics['near_time_limit_group_count'], 1)
        self.assertEqual(diagnostics['max_phase2_seconds'], 118.0)

    def test_analysis_aggregates_each_customer_scale_separately(self):
        """平均改进和成功率不得把50与100客户实例混在一起。"""

        report = {
            'status': 'complete',
            'objective': 'final_delivery_cost_only',
            'configuration': {'methods': ['a', 'b']},
            'models': {},
            'instances': {
                'f1': {
                    'customer_count': 50,
                    'methods': {
                        'a': _method_record(10.0, 9.0, 20.0),
                        'b': _method_record(10.0, 10.0, 20.0),
                    },
                },
                'f2': {
                    'customer_count': 50,
                    'methods': {
                        'a': _method_record(20.0, 20.0, 118.0),
                        'b': _method_record(20.0, 18.0, 20.0),
                    },
                },
                'h1': {
                    'customer_count': 100,
                    'methods': {
                        'a': _method_record(30.0, 27.0, 20.0),
                        'b': _method_record(30.0, 30.0, 20.0),
                    },
                },
            },
        }
        analysis = analyze_scale_report(report)
        fifty_a = next(
            row for row in analysis['aggregates']
            if row['customer_count'] == 50 and row['method'] == 'a'
        )
        hundred_a = next(
            row for row in analysis['aggregates']
            if row['customer_count'] == 100 and row['method'] == 'a'
        )
        self.assertAlmostEqual(fifty_a['mean_improvement_percent'], 5.0)
        self.assertAlmostEqual(fifty_a['success_rate_percent'], 50.0)
        self.assertAlmostEqual(hundred_a['mean_improvement_percent'], 10.0)
        self.assertIn('100 客户', render_markdown(analysis))


if __name__ == '__main__':
    unittest.main()

