"""E1 结构残差审计与 E2 校准基线的独立测试。"""

from __future__ import annotations

import unittest

import numpy as np

from src.cost_surrogate_diagnostics import (
    aggregate_partition_predictions,
    extract_group_structure_features,
    fit_cost_calibrators,
    quantile_strata,
    select_calibrator_by_grouped_cv,
)
from src.phase23_cost_surrogate import GroupGraph


class CostSurrogateStructureCalibrationTest(unittest.TestCase):
    """验证结构特征、校准拟合和分区求和的关键不变量。"""

    def test_structure_features_preserve_direction_and_solver_scale(self):
        """有向边差异和求解器规模应被转换为可审计的结构变量。"""

        node_features = np.zeros((3, 8), dtype=np.float32)
        node_features[1:, 3] = [0.4, 0.8]
        node_features[1:, 4] = [0.2, 0.6]
        node_features[1:, 5] = [0.3, 0.5]
        edge_features = np.zeros((3, 3, 4), dtype=np.float32)
        edge_features[:, :, 0] = np.asarray([
            [0.0, 0.4, 0.8],
            [0.2, 0.0, 0.6],
            [0.6, 0.2, 0.0],
        ])
        edge_features[:, :, 1] = edge_features[:, :, 0].T
        edge_features[:, :, 2] = np.asarray([
            [0.0, 0.3, 0.5],
            [0.3, 0.0, 0.4],
            [0.5, 0.4, 0.0],
        ])
        sample = GroupGraph(
            node_features=node_features,
            edge_features=edge_features,
            cost_scale=30.0,
            instance_id='case',
            depot_index=1,
            depot_node=9,
            customer_nodes=(10, 11),
            target_cost=5.0,
        )
        features = extract_group_structure_features(sample, {
            'status': 'FEASIBLE',
            'relative_gap': 0.02,
            'convex_set_sizes': [1, 3, 5],
            'model': {'candidate_point_count': 9, 'variable_count': 81},
        })

        self.assertEqual(features['group_customer_count'], 2)
        self.assertAlmostEqual(features['mean_depot_truck_distance'], 5.0, places=6)
        self.assertGreater(features['road_asymmetry_ratio'], 0.0)
        self.assertEqual(features['mean_convex_set_size'], 4.0)
        self.assertEqual(features['candidate_point_count'], 9)
        self.assertEqual(features['solver_status'], 'FEASIBLE')

    def test_affine_calibration_is_fit_on_supplied_validation_values(self):
        """全局仿射校准应从验证数据恢复线性尺度并应用到新预测。"""

        calibrators = fit_cost_calibrators(
            validation_predictions=[1.0, 2.0, 3.0, 4.0, 5.0],
            validation_actual=[3.0, 5.0, 7.0, 9.0, 11.0],
            validation_group_sizes=[5, 5, 5, 5, 5],
        )
        corrected = calibrators['global_affine'].predict([6.0])
        self.assertAlmostEqual(float(corrected[0]), 13.0)

    def test_size_binned_calibration_uses_distinct_scale_relations(self):
        """分规模仿射校准应学习两个规模区间不同的尺度关系。"""

        predictions = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
        actual = [2, 4, 6, 8, 10, 4, 7, 10, 13, 16]
        sizes = [5] * 5 + [20] * 5
        calibrator = fit_cost_calibrators(predictions, actual, sizes)[
            'size_binned_affine'
        ]
        corrected = calibrator.predict([6.0, 6.0], [5, 20])
        np.testing.assert_allclose(corrected, [12.0, 19.0], atol=1e-8)

    def test_partition_aggregation_sums_calibrated_group_costs(self):
        """完整分区预测必须严格等于同实例非空仓库组预测之和。"""

        rows = [
            {'instance_id': 'a', 'customer_size': 50, 'actual_cost': 2.0, 'predicted_cost': 3.0},
            {'instance_id': 'a', 'customer_size': 50, 'actual_cost': 5.0, 'predicted_cost': 4.0},
            {'instance_id': 'b', 'customer_size': 100, 'actual_cost': 8.0, 'predicted_cost': 9.0},
        ]
        partitions = aggregate_partition_predictions(rows)
        self.assertEqual(partitions[0]['actual_cost'], 7.0)
        self.assertEqual(partitions[0]['predicted_cost'], 7.0)
        self.assertEqual(partitions[0]['error'], 0.0)

    def test_grouped_cv_selects_calibrator_without_splitting_instances(self):
        """分组交叉验证应返回完整 OOF 分数并以实例作为折分单位。"""

        predictions = np.asarray([1, 2, 2, 4, 3, 6, 4, 8, 5, 10, 6, 12], dtype=float)
        actual = predictions * 2.0 + 1.0
        instances = [f'case-{index // 2}' for index in range(len(predictions))]
        result = select_calibrator_by_grouped_cv(
            predictions,
            actual,
            [10] * len(predictions),
            instances,
            fold_count=3,
        )

        self.assertEqual(result['grouping_unit'], 'instance_id')
        self.assertEqual(result['fold_count'], 3)
        self.assertEqual(set(result['scores']), {
            'raw', 'global_affine', 'size_binned_affine', 'isotonic'
        })
        self.assertEqual(result['calibrator'], 'global_affine')

    def test_quantile_strata_are_ordered(self):
        """连续结构因子的三分层标签应随数值单调变化。"""

        labels = quantile_strata([1, 2, 3, 4, 5, 6])
        self.assertEqual(labels[:2], ['low', 'low'])
        self.assertEqual(labels[2:4], ['middle', 'middle'])
        self.assertEqual(labels[4:], ['high', 'high'])


if __name__ == '__main__':
    unittest.main()
