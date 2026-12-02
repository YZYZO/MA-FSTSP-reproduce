"""成本代理结构化残差审计与验证集校准的公共分析逻辑。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from src.phase23_cost_surrogate import GroupGraph


GROUP_SIZE_BINS = (
    ('1-10', 1, 10),
    ('11-25', 11, 25),
    ('26-50', 26, 50),
    ('51-100', 51, 100),
    ('101+', 101, math.inf),
)


def group_size_bin(group_size: int) -> str:
    """把仓库组客户数映射到固定规模区间；输入客户数，输出区间标签。"""

    for label, lower, upper in GROUP_SIZE_BINS:
        if lower <= group_size <= upper:
            return label
    return '0'


def regression_metrics(actual_values: Sequence[float], predicted_values: Sequence[float]) -> dict:
    """计算绝对成本评价指标；输入真实值和预测值，输出统一指标字典。"""

    actual = np.asarray(actual_values, dtype=float)
    predicted = np.asarray(predicted_values, dtype=float)
    error = predicted - actual
    denominator = float(np.sum((actual - actual.mean()) ** 2)) if len(actual) else 0.0
    rank_correlation = None
    if len(actual) > 1 and np.ptp(actual) > 0 and np.ptp(predicted) > 0:
        value = float(spearmanr(actual, predicted).statistic)
        rank_correlation = value if np.isfinite(value) else None
    return {
        'count': int(len(actual)),
        'mae': float(np.mean(np.abs(error))) if len(actual) else None,
        'rmse': float(np.sqrt(np.mean(error ** 2))) if len(actual) else None,
        'wape_percent': (
            float(np.sum(np.abs(error)) / max(np.sum(np.abs(actual)), 1e-9) * 100.0)
            if len(actual) else None
        ),
        'r2': 1.0 - float(np.sum(error ** 2)) / denominator if denominator > 0 else None,
        'spearman': rank_correlation,
        'bias': float(np.mean(error)) if len(actual) else None,
    }


def extract_group_structure_features(
    sample: GroupGraph,
    diagnostics: Mapping | None = None,
) -> dict:
    """提取仓库组结构因子；输入组图及求解诊断，输出不依赖标签的解释变量。

    逻辑：从已归一化图特征恢复原距离尺度，分别概括仓库距离、客户空间扩散、
    有向道路不对称和无人机相对优势，再拼接 Phase 2 求解器规模与可靠性记录。
    """

    diagnostics = dict(diagnostics or {})
    node = np.asarray(sample.node_features, dtype=float)
    edge = np.asarray(sample.edge_features, dtype=float)
    node_count = len(node)
    customer_count = max(node_count - 1, 0)
    distance_scale = float(sample.cost_scale) / max(node_count, 1)

    # 节点特征第 3/4/5 列分别是仓库出发卡车、返回仓库卡车和无人机距离。
    outbound_truck = node[1:, 3] * distance_scale
    inbound_truck = node[1:, 4] * distance_scale
    depot_drone = node[1:, 5] * distance_scale
    depot_truck = 0.5 * (outbound_truck + inbound_truck)

    off_diagonal = ~np.eye(node_count, dtype=bool)
    directed_forward = edge[:, :, 0][off_diagonal]
    directed_reverse = edge[:, :, 1][off_diagonal]
    symmetric_truck = 0.5 * (directed_forward + directed_reverse)
    road_asymmetry = float(
        np.mean(np.abs(directed_forward - directed_reverse))
        / max(np.mean(np.abs(symmetric_truck)), 1e-9)
    )

    # 客户两两无人机距离衡量区域扩散；只取上三角避免重复计数。
    customer_drone = edge[1:, 1:, 2] * distance_scale
    customer_pairs = customer_drone[np.triu_indices(customer_count, k=1)]
    mean_pair_distance = float(np.mean(customer_pairs)) if len(customer_pairs) else 0.0
    mean_depot_truck = float(np.mean(depot_truck)) if len(depot_truck) else 0.0
    mean_depot_drone = float(np.mean(depot_drone)) if len(depot_drone) else 0.0

    model = dict(diagnostics.get('model') or {})
    convex_sizes = np.asarray(diagnostics.get('convex_set_sizes') or [1], dtype=float)
    customer_convex_sizes = convex_sizes[1:] if len(convex_sizes) > 1 else convex_sizes[:0]
    return {
        'instance_id': sample.instance_id,
        'depot_index': int(sample.depot_index),
        'depot_node': int(sample.depot_node),
        'group_customer_count': customer_count,
        'group_size_bin': group_size_bin(customer_count),
        'mean_depot_truck_distance': mean_depot_truck,
        'max_depot_truck_distance': (
            float(np.max(depot_truck)) if len(depot_truck) else 0.0
        ),
        'mean_customer_pair_drone_distance': mean_pair_distance,
        'spatial_spread_ratio': mean_pair_distance / max(mean_depot_drone, 1e-9),
        'road_asymmetry_ratio': road_asymmetry,
        'drone_to_truck_distance_ratio': mean_depot_drone / max(mean_depot_truck, 1e-9),
        'mean_convex_set_size': (
            float(np.mean(customer_convex_sizes)) if len(customer_convex_sizes) else 0.0
        ),
        'max_convex_set_size': (
            float(np.max(customer_convex_sizes)) if len(customer_convex_sizes) else 0.0
        ),
        'candidate_point_count': int(model.get('candidate_point_count', 0)),
        'variable_count': int(model.get('variable_count', 0)),
        'constraint_count': int(model.get('constraint_count', 0)),
        'objective_term_count': int(model.get('objective_term_count', 0)),
        'solver_status': str(diagnostics.get('status') or 'UNKNOWN'),
        'solver_relative_gap': float(diagnostics.get('relative_gap') or 0.0),
        'solver_wall_time_seconds': float(diagnostics.get('wall_time_seconds') or 0.0),
        'phase2_seconds': float(diagnostics.get('phase2_seconds') or 0.0),
        'phase3_seconds': float(diagnostics.get('phase3_seconds') or 0.0),
    }


@dataclass
class CostCalibrator:
    """保存一种冻结的成本校准器；输入校准类型和参数，输出非负真实尺度成本。"""

    kind: str
    parameters: dict
    model: object | None = None

    def predict(
        self,
        predictions: Sequence[float],
        group_sizes: Sequence[int] | None = None,
    ) -> np.ndarray:
        """应用冻结校准器；输入原预测及组规模，输出逐组非负校准成本。"""

        values = np.asarray(predictions, dtype=float)
        if self.kind == 'raw':
            calibrated = values
        elif self.kind == 'global_affine':
            calibrated = self.parameters['slope'] * values + self.parameters['intercept']
        elif self.kind == 'size_binned_affine':
            if group_sizes is None:
                raise ValueError('分规模校准需要 group_sizes。')
            calibrated = np.empty_like(values)
            for index, (value, group_size) in enumerate(zip(values, group_sizes)):
                label = group_size_bin(int(group_size))
                parameter = self.parameters['bins'].get(label, self.parameters['global'])
                calibrated[index] = parameter['slope'] * value + parameter['intercept']
        elif self.kind == 'isotonic':
            calibrated = np.asarray(self.model.predict(values), dtype=float)
        else:
            raise ValueError(f'未知校准器：{self.kind}')
        return np.maximum(calibrated, 0.0)


def _fit_affine_parameters(predictions: np.ndarray, actual: np.ndarray) -> dict:
    """拟合一元仿射映射；输入预测与真实成本，输出斜率、截距和样本数。"""

    design = np.column_stack([predictions, np.ones(len(predictions), dtype=float)])
    slope, intercept = np.linalg.lstsq(design, actual, rcond=None)[0]
    return {
        'slope': float(slope),
        'intercept': float(intercept),
        'sample_count': int(len(actual)),
    }


def fit_cost_calibrators(
    validation_predictions: Sequence[float],
    validation_actual: Sequence[float],
    validation_group_sizes: Sequence[int],
    *,
    minimum_bin_samples: int = 5,
) -> dict[str, CostCalibrator]:
    """仅在验证集拟合四种校准基线；输入验证记录，输出冻结校准器字典。

    逻辑：全局仿射作为小样本回退；分规模仿射仅在区间样本充分且预测有变化时
    单独拟合；单调回归保持预测顺序，用于诊断“排序正确但尺度失真”的方法。
    """

    predicted = np.asarray(validation_predictions, dtype=float)
    actual = np.asarray(validation_actual, dtype=float)
    group_sizes = np.asarray(validation_group_sizes, dtype=int)
    global_parameters = _fit_affine_parameters(predicted, actual)

    bin_parameters = {}
    for label, lower, upper in GROUP_SIZE_BINS:
        mask = (group_sizes >= lower) & (group_sizes <= upper)
        if int(mask.sum()) >= minimum_bin_samples and np.ptp(predicted[mask]) > 1e-12:
            bin_parameters[label] = _fit_affine_parameters(predicted[mask], actual[mask])

    isotonic = IsotonicRegression(increasing=True, out_of_bounds='clip', y_min=0.0)
    isotonic.fit(predicted, actual)
    return {
        'raw': CostCalibrator('raw', {}),
        'global_affine': CostCalibrator('global_affine', global_parameters),
        'size_binned_affine': CostCalibrator(
            'size_binned_affine',
            {'global': global_parameters, 'bins': bin_parameters},
        ),
        'isotonic': CostCalibrator(
            'isotonic',
            {
                'x_thresholds': [float(value) for value in isotonic.X_thresholds_],
                'y_thresholds': [float(value) for value in isotonic.y_thresholds_],
                'sample_count': int(len(actual)),
            },
            model=isotonic,
        ),
    }


def select_calibrator_by_grouped_cv(
    validation_predictions: Sequence[float],
    validation_actual: Sequence[float],
    validation_group_sizes: Sequence[int],
    validation_instance_ids: Sequence[str],
    *,
    fold_count: int = 5,
    minimum_bin_samples: int = 5,
) -> dict:
    """按完整实例分组交叉验证选择校准类型；输入验证记录，输出 OOF MAE 与选择结果。

    逻辑：同一实例的全部仓库组始终处于同一折；每折只在其余实例拟合校准器，
    再预测留出实例。该过程避免用校准器的拟合内误差选择高自由度后处理方法。
    """

    predicted = np.asarray(validation_predictions, dtype=float)
    actual = np.asarray(validation_actual, dtype=float)
    group_sizes = np.asarray(validation_group_sizes, dtype=int)
    instance_ids = np.asarray(validation_instance_ids, dtype=str)
    actual_fold_count = min(int(fold_count), len(np.unique(instance_ids)))
    splitter = GroupKFold(n_splits=actual_fold_count)
    out_of_fold = {
        name: np.empty(len(predicted), dtype=float)
        for name in ('raw', 'global_affine', 'size_binned_affine', 'isotonic')
    }

    for train_indices, test_indices in splitter.split(predicted, actual, instance_ids):
        calibrators = fit_cost_calibrators(
            predicted[train_indices],
            actual[train_indices],
            group_sizes[train_indices],
            minimum_bin_samples=minimum_bin_samples,
        )
        for name, calibrator in calibrators.items():
            out_of_fold[name][test_indices] = calibrator.predict(
                predicted[test_indices],
                group_sizes[test_indices],
            )

    scores = {
        name: float(np.mean(np.abs(values - actual)))
        for name, values in out_of_fold.items()
    }
    selected = min(scores, key=scores.get)
    return {
        'calibrator': selected,
        'selection_metric': 'validation_grouped_cv_group_mae',
        'fold_count': actual_fold_count,
        'grouping_unit': 'instance_id',
        'scores': scores,
    }


def aggregate_partition_predictions(group_rows: Sequence[Mapping]) -> list[dict]:
    """按实例求和组成本；输入逐组预测记录，输出完整分区真实与预测成本。"""

    records: dict[str, dict] = {}
    for row in group_rows:
        record = records.setdefault(row['instance_id'], {
            'instance_id': row['instance_id'],
            'customer_size': int(row['customer_size']),
            'nonempty_group_count': 0,
            'actual_cost': 0.0,
            'predicted_cost': 0.0,
        })
        record['nonempty_group_count'] += 1
        record['actual_cost'] += float(row['actual_cost'])
        record['predicted_cost'] += float(row['predicted_cost'])
    output = []
    for instance_id in sorted(records):
        record = records[instance_id]
        record['error'] = record['predicted_cost'] - record['actual_cost']
        record['absolute_error'] = abs(record['error'])
        output.append(record)
    return output


def quantile_strata(values: Sequence[float]) -> list[str]:
    """按三分位生成低中高结构层；输入连续变量，输出与原顺序对齐的标签。"""

    array = np.asarray(values, dtype=float)
    first, second = np.quantile(array, [1 / 3, 2 / 3])
    if first == second:
        unique = np.unique(array)
        if len(unique) < 3:
            return [f'value={value:g}' for value in array]
    return [
        'low' if value <= first else ('middle' if value <= second else 'high')
        for value in array
    ]


def residual_spearman(factor_values: Sequence[float], residual_values: Sequence[float]) -> dict:
    """计算结构因子与残差的秩相关；输入两列数值，输出相关系数、p 值和样本数。"""

    factor = np.asarray(factor_values, dtype=float)
    residual = np.asarray(residual_values, dtype=float)
    if len(factor) < 3 or np.ptp(factor) <= 0 or np.ptp(residual) <= 0:
        return {'spearman': None, 'p_value': None, 'count': int(len(factor))}
    result = spearmanr(factor, residual)
    return {
        'spearman': float(result.statistic),
        'p_value': float(result.pvalue),
        'count': int(len(factor)),
    }
