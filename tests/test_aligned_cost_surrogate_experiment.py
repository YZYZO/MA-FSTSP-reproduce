"""E4 配对统计与正式评价协议的独立测试。"""

from __future__ import annotations

import unittest

from src.aligned_cost_surrogate import (
    paired_cluster_bootstrap,
    paired_multiseed_cluster_bootstrap,
)


class AlignedCostSurrogateExperimentTest(unittest.TestCase):
    """验证实例级配对 bootstrap 不拆分仓库组且方向定义正确。"""

    def test_bootstrap_detects_uniformly_better_first_model(self):
        """第一模型在所有实例更准时，差值区间上界应小于零。"""

        first_rows = []
        second_rows = []
        for instance in range(12):
            for depot in range(3):
                actual = float(instance + depot + 2)
                first_rows.append({
                    'instance_id': f'case-{instance}',
                    'actual_cost': actual,
                    'predicted_cost': actual + 0.1,
                })
                second_rows.append({
                    'instance_id': f'case-{instance}',
                    'actual_cost': actual,
                    'predicted_cost': actual + 1.0,
                })
        report = paired_cluster_bootstrap(
            first_rows,
            second_rows,
            repetitions=500,
            seed=7,
        )

        self.assertEqual(report['cluster_count'], 12)
        self.assertLess(report['mean_mae_difference'], 0.0)
        self.assertLess(report['ci95_upper'], 0.0)
        self.assertEqual(report['probability_first_better'], 1.0)

    def test_multiseed_bootstrap_matches_mean_of_seed_mae_differences(self):
        """多种子 bootstrap 的中心应等于各种子 MAE 差的算术平均。"""

        actual_rows = [
            {'instance_id': 'a', 'actual_cost': 10.0},
            {'instance_id': 'b', 'actual_cost': 20.0},
        ]
        first_seed_rows = []
        second_seed_rows = []
        for first_error, second_error in ((1.0, 2.0), (3.0, 1.0)):
            first_seed_rows.append([
                {**row, 'predicted_cost': row['actual_cost'] + first_error}
                for row in actual_rows
            ])
            second_seed_rows.append([
                {**row, 'predicted_cost': row['actual_cost'] + second_error}
                for row in actual_rows
            ])
        report = paired_multiseed_cluster_bootstrap(
            first_seed_rows,
            second_seed_rows,
            repetitions=200,
            seed=9,
        )

        # 两个种子的 MAE 差分别为 -1 和 +2，种子均值为 +0.5。
        self.assertAlmostEqual(report['mean_mae_difference'], 0.5)
        self.assertEqual(report['seed_count'], 2)


if __name__ == '__main__':
    unittest.main()
