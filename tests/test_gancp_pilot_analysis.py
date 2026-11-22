"""GANCP 成本代理实验结果分析器的独立测试。"""

from __future__ import annotations

import unittest

from scripts.analyze_gancp_cost_surrogate_pilot import analyze_report, render_markdown


class TestGancpPilotAnalysis(unittest.TestCase):
    """验证决策质量与求解器漂移诊断不混淆。"""

    def test_analysis_detects_ranking_error_and_oracle_drift(self):
        """
        用两个真实复核候选构造可解释的诊断场景。

        输入：普通测试排序较好、但预测最优候选不是真实最优的报告。
        输出：断言选择后悔、代理排序缺陷和历史求解器漂移均被识别。
        逻辑：路线字段不参与分析，因此测试只构造必要的紧凑字段。
        """

        report = {
            'objective': 'final_delivery_cost_only',
            'generalization_scope': 'same_manhattan_1k_road_network_new_instances',
            'data': {
                'instance_count': 100,
                'group_sample_count': 500,
                'split_instance_counts': {'train': 70, 'validation': 15, 'test': 15},
            },
            'test_metrics': {
                'sample_count': 50,
                'mae': 1.0,
                'mape_percent': 8.0,
                'r2': -0.1,
                'spearman': 0.8,
                'within_instance_spearman': 0.7,
            },
            'search': {
                'instance_id': 'sample__0001',
                'customer_count': 50,
                'historical_baseline_cost': 100.0,
                'candidate_count': 200,
            },
            'exact_validation': {
                'evaluated_candidate_count': 2,
                'baseline_true_cost': 110.0,
                'best_true_cost': 90.0,
                'cost_improvement_vs_baseline': (110.0 - 90.0) / 110.0,
                'candidates': [
                    {'predicted_cost': 80.0, 'cost': 100.0},
                    {'predicted_cost': 85.0, 'cost': 90.0},
                ],
            },
        }

        analysis = analyze_report(report)
        decision = analysis['search_decision']
        self.assertAlmostEqual(decision['exact_pool_selection_regret'], 1.0 / 9.0)
        self.assertFalse(decision['predicted_best_is_true_best'])
        self.assertFalse(analysis['diagnostic_flags']['positive_test_r2'])
        self.assertTrue(analysis['diagnostic_flags']['useful_within_instance_ranking'])
        self.assertFalse(analysis['diagnostic_flags']['historical_and_current_oracle_within_5_percent'])

        markdown = render_markdown(analysis)
        self.assertIn('存在搜索后排序误差', markdown)
        self.assertIn('漂移超过 5%', markdown)

    def test_constant_exact_predictions_use_null_spearman(self):
        """
        验证常数预测不会把非标准 NaN 写入分析结果。

        输入：两个预测成本相同、真实成本不同的真实复核候选。
        输出：候选池 Spearman 使用 `None` 表示未定义。
        逻辑：SciPy 在常数数组上返回 NaN，分析层必须将其标准化。
        """

        report = {
            'objective': 'final_delivery_cost_only',
            'generalization_scope': 'same_manhattan_1k_road_network_new_instances',
            'data': {
                'instance_count': 10,
                'group_sample_count': 40,
                'split_instance_counts': {'train': 6, 'validation': 2, 'test': 2},
            },
            'test_metrics': {
                'sample_count': 8,
                'mae': 1.0,
                'mape_percent': 5.0,
                'r2': 0.1,
                'spearman': 0.0,
                'within_instance_spearman': 0.0,
            },
            'search': {
                'instance_id': 'constant__0000',
                'customer_count': 50,
                'historical_baseline_cost': 10.0,
                'candidate_count': 2,
            },
            'exact_validation': {
                'evaluated_candidate_count': 2,
                'baseline_true_cost': 10.0,
                'best_true_cost': 9.0,
                'cost_improvement_vs_baseline': 0.1,
                'candidates': [
                    {'predicted_cost': 8.0, 'cost': 10.0},
                    {'predicted_cost': 8.0, 'cost': 9.0},
                ],
            },
        }

        analysis = analyze_report(report)
        self.assertIsNone(analysis['search_decision']['exact_pool_spearman'])


if __name__ == '__main__':
    unittest.main()
