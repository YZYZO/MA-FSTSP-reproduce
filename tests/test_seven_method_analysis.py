"""七方法对比分析器的独立测试。"""

from __future__ import annotations

import unittest

from scripts.analyze_seven_method_comparison import analyze_report, render_markdown


class SevenMethodAnalysisTest(unittest.TestCase):
    """验证真实成本排名与搜索后错排缺陷能够被稳定识别。"""

    def test_analysis_ranks_true_cost_and_flags_search_reversal(self):
        """高普通测试排序但负候选池排序时，应报告搜索后排序失效。"""

        report = {
            'objective': 'final_delivery_cost_only',
            'data': {'search_instance_id': 'tiny'},
            'methods': {
                'gancp': {
                    'paper': 'GANCP',
                    'test_metrics': {
                        'mae': 1.0,
                        'mape_percent': 10.0,
                        'r2': 0.9,
                        'spearman': 0.95,
                        'within_instance_spearman': 0.9,
                    },
                    'search': {'generated_candidate_count': 20},
                    'exact_validation': {
                        'exact_budget': 3,
                        'evaluated_candidate_count': 3,
                        'baseline_true_cost': 10.0,
                        'best_true_cost': 9.0,
                        'cost_improvement_vs_baseline': 0.1,
                        'selection_regret': 0.05,
                        'exact_pool_spearman': -0.5,
                    },
                    'elapsed_seconds': 5.0,
                },
                'learn_to_formulate': {
                    'paper': 'L2F',
                    'test_metrics': {
                        'mae': 2.0,
                        'mape_percent': 20.0,
                        'r2': 0.4,
                        'spearman': 0.4,
                        'within_instance_spearman': 0.3,
                    },
                    'search': {'generated_candidate_count': 10},
                    'exact_validation': {
                        'exact_budget': 3,
                        'evaluated_candidate_count': 3,
                        'baseline_true_cost': 10.0,
                        'best_true_cost': 10.0,
                        'cost_improvement_vs_baseline': 0.0,
                        'selection_regret': 0.0,
                        'exact_pool_spearman': 0.5,
                    },
                    'elapsed_seconds': 2.0,
                },
            },
        }

        analysis = analyze_report(report)
        self.assertEqual(analysis['ranking_by_best_true_cost'][0], 'gancp')
        gancp = next(row for row in analysis['rows'] if row['method'] == 'gancp')
        self.assertIn('搜索后真实候选排序反向或失效', gancp['defects'])
        linear = next(row for row in analysis['rows'] if row['method'] == 'learn_to_formulate')
        self.assertIn('普通测试集成本拟合不足', linear['defects'])
        markdown = render_markdown(analysis)
        self.assertIn('gancp', markdown)
        self.assertIn('方法缺陷', markdown)


if __name__ == '__main__':
    unittest.main()

