"""使用既有七方法实验完成 E1 结构残差审计和 E2 验证集校准。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH
from problem import prepare_manhattan_road_network
from scripts.run_gancp_cost_surrogate_pilot import _discover_result_files
from scripts.run_seven_cost_surrogate_benchmark import (
    build_benchmark_split,
    namespace_external_test_data,
)
from src.cost_surrogate_diagnostics import (
    aggregate_partition_predictions,
    extract_group_structure_features,
    fit_cost_calibrators,
    quantile_strata,
    regression_metrics,
    residual_spearman,
    select_calibrator_by_grouped_cv,
)
from src.phase23_cost_surrogate import (
    GraphCostRegressor,
    GroupFeatureBuilder,
    load_historical_group_graphs,
)
from src.seven_method_surrogates import (
    DeepSetsCostRegressor,
    DelegationCostRegressor,
    DistrictingGCNCostRegressor,
    TorchCostPredictor,
)


CONTINUOUS_FACTORS = (
    'group_customer_count',
    'mean_depot_truck_distance',
    'max_depot_truck_distance',
    'mean_customer_pair_drone_distance',
    'spatial_spread_ratio',
    'road_asymmetry_ratio',
    'drone_to_truck_distance_ratio',
    'mean_convex_set_size',
    'max_convex_set_size',
    'candidate_point_count',
    'variable_count',
    'constraint_count',
    'objective_term_count',
    'solver_relative_gap',
    'solver_wall_time_seconds',
    'phase2_seconds',
    'phase3_seconds',
)

FACTOR_NAMES = {
    'group_customer_count': '仓库组客户数',
    'mean_depot_truck_distance': '平均仓库—客户卡车距离',
    'max_depot_truck_distance': '最大仓库—客户卡车距离',
    'mean_customer_pair_drone_distance': '平均客户间无人机距离',
    'spatial_spread_ratio': '客户组空间扩散比',
    'road_asymmetry_ratio': '道路方向不对称比',
    'drone_to_truck_distance_ratio': '无人机/卡车距离比',
    'mean_convex_set_size': '平均候选区域规模',
    'max_convex_set_size': '最大候选区域规模',
    'candidate_point_count': 'Phase 2 候选点数',
    'variable_count': 'Phase 2 变量数',
    'constraint_count': 'Phase 2 约束数',
    'objective_term_count': 'Phase 2 目标项数',
    'solver_relative_gap': 'Phase 2 最终 gap',
    'solver_wall_time_seconds': 'Phase 2 求解器时间',
    'phase2_seconds': 'Phase 2 总时间',
    'phase3_seconds': 'Phase 3 总时间',
    'solver_status': 'Phase 2 求解状态',
}

METHOD_NAMES = {
    'learn_to_formulate': 'Learn to Formulate',
    'neo_lrp': 'NEO-LRP',
    'sablea': 'SABLEA',
    'districting_routing': 'Districting-Routing',
    'gancp': 'GANCP',
    'decision_focused_ltr': 'Decision-Focused LTR',
    'learning_to_delegate': 'Learning to Delegate',
}


def build_parser() -> argparse.ArgumentParser:
    """构造分析参数；输入为空，输出命令行解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--history-dir', type=Path, default=None)
    parser.add_argument('--test-history-dir', type=Path, default=None)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--validation-fraction', type=float, default=0.15)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--minimum-bin-samples', type=int, default=5)
    return parser


def read_json(path: Path) -> dict:
    """读取 UTF-8 JSON；输入路径，输出字典。"""

    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def write_json(path: Path, payload: Mapping) -> None:
    """写出 UTF-8 JSON；输入路径和对象，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    """写出 UTF-8 CSV；输入同构记录序列，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_group_predictions(path: Path) -> list[dict]:
    """读取原始测试预测；输入 CSV 路径，输出带正确数值类型的逐组记录。"""

    integer_fields = {'customer_size', 'depot_index', 'depot_node', 'group_customer_count'}
    float_fields = {'actual_cost', 'predicted_cost', 'error', 'absolute_error'}
    rows = []
    with path.open('r', encoding='utf-8', newline='') as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for field in integer_fields:
                row[field] = int(row[field])
            for field in float_fields:
                row[field] = float(row[field])
            rows.append(row)
    return rows


def load_phase23_diagnostics(
    result_files: Sequence[Path],
    *,
    instance_prefix: str = '',
) -> dict[tuple[str, int], dict]:
    """从标签 NPZ 恢复每个仓库组的求解诊断；输入文件和前缀，输出身份索引字典。"""

    output = {}
    for result_file in result_files:
        with np.load(result_file, allow_pickle=False) as data:
            phase2_times = np.asarray(data['phase2_time'], dtype=float)
            phase3_times = np.asarray(data['phase3_time'], dtype=float)
            for row_index, encoded in enumerate(data['phase2_orders_json']):
                instance_id = f'{instance_prefix}{result_file.stem}__{row_index:04d}'
                records = json.loads(str(encoded))
                for depot_index, record in enumerate(records):
                    if not record.get('customers'):
                        continue
                    diagnostics = dict(record.get('set_tsp_diagnostics') or {})
                    diagnostics['convex_set_sizes'] = record.get('convex_set_sizes') or [1]
                    diagnostics['phase2_seconds'] = float(phase2_times[row_index, depot_index])
                    diagnostics['phase3_seconds'] = float(phase3_times[row_index, depot_index])
                    output[(instance_id, depot_index)] = diagnostics
    return output


def load_saved_predictor(method: str, method_dir: Path, batch_size: int):
    """加载七方法已保存代理；输入方法目录，输出统一预测器而不重新训练。"""

    joblib_path = method_dir / 'surrogate.joblib'
    if joblib_path.exists():
        # 检查点由本项目生成并随实验结果复制回来，可按可信本地工件加载。
        return joblib.load(joblib_path)

    checkpoint = torch.load(
        method_dir / 'surrogate.pt',
        map_location='cpu',
        weights_only=True,
    )
    if method == 'neo_lrp':
        model = DeepSetsCostRegressor(hidden_dim=64)
    elif method == 'districting_routing':
        model = DistrictingGCNCostRegressor(hidden_dim=64, layers=2)
    elif method in {'gancp', 'decision_focused_ltr'}:
        model = GraphCostRegressor(hidden_dim=64, message_layers=2)
    elif method == 'learning_to_delegate':
        model = DelegationCostRegressor(hidden_dim=64)
    else:
        raise ValueError(f'没有为方法配置 PyTorch 架构：{method}')
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return TorchCostPredictor(model, batch_size=batch_size, device='cpu')


def make_prediction_rows(samples, predictions, instances) -> list[dict]:
    """构造验证集逐组预测；输入样本、预测和实例，输出标准明细记录。"""

    rows = []
    for sample, predicted in zip(samples, predictions):
        actual = float(sample.target_cost)
        rows.append({
            'instance_id': sample.instance_id,
            'customer_size': len(instances[sample.instance_id].cities),
            'depot_index': int(sample.depot_index),
            'depot_node': int(sample.depot_node),
            'group_customer_count': len(sample.customer_nodes),
            'actual_cost': actual,
            'predicted_cost': float(predicted),
            'error': float(predicted - actual),
            'absolute_error': float(abs(predicted - actual)),
        })
    return rows


def metric_row(method: str, calibrator: str, split: str, level: str, rows) -> dict:
    """把一组预测转换为长表指标；输入身份和记录，输出一行评价结果。"""

    metrics = regression_metrics(
        [row['actual_cost'] for row in rows],
        [row['predicted_cost'] for row in rows],
    )
    return {
        'method': method,
        'calibrator': calibrator,
        'split': split,
        'level': level,
        **metrics,
    }


def analyze_structural_residuals(
    methods: Sequence[str],
    method_root: Path,
    test_samples,
    test_instances,
    diagnostics: Mapping,
    output_dir: Path,
) -> dict:
    """执行 E1；输入测试图、原预测和诊断，输出结构分层、相关性及失效区域报告。"""

    feature_rows = []
    for sample in test_samples:
        key = (sample.instance_id, sample.depot_index)
        row = extract_group_structure_features(sample, diagnostics.get(key))
        row['customer_size'] = len(test_instances[sample.instance_id].cities)
        row['actual_cost'] = float(sample.target_cost)
        feature_rows.append(row)
    feature_by_key = {
        (row['instance_id'], row['depot_index']): row for row in feature_rows
    }

    # 所有方法共享同一结构分层边界，避免每种方法得到不同的 low/middle/high 定义。
    stratum_by_factor = {}
    for factor in CONTINUOUS_FACTORS:
        if factor == 'group_customer_count':
            labels = [row['group_size_bin'] for row in feature_rows]
        else:
            labels = quantile_strata([row[factor] for row in feature_rows])
        stratum_by_factor[factor] = {
            (row['instance_id'], row['depot_index']): label
            for row, label in zip(feature_rows, labels)
        }
    stratum_by_factor['solver_status'] = {
        (row['instance_id'], row['depot_index']): row['solver_status']
        for row in feature_rows
    }

    residual_rows = []
    correlation_rows = []
    stratified_rows = []
    overall_metrics = {}
    for method in methods:
        prediction_rows = read_group_predictions(
            method_root / method / 'group_predictions.csv'
        )
        joined = []
        for prediction in prediction_rows:
            key = (prediction['instance_id'], prediction['depot_index'])
            structure = feature_by_key[key]
            row = {'method': method, **structure}
            row.update({
                'predicted_cost': prediction['predicted_cost'],
                'error': prediction['error'],
                'absolute_error': prediction['absolute_error'],
            })
            residual_rows.append(row)
            joined.append(row)

        overall = regression_metrics(
            [row['actual_cost'] for row in joined],
            [row['predicted_cost'] for row in joined],
        )
        overall_metrics[method] = overall

        for factor in CONTINUOUS_FACTORS:
            signed = residual_spearman(
                [row[factor] for row in joined],
                [row['error'] for row in joined],
            )
            absolute = residual_spearman(
                [row[factor] for row in joined],
                [row['absolute_error'] for row in joined],
            )
            correlation_rows.append({
                'method': method,
                'factor': factor,
                'factor_name': FACTOR_NAMES[factor],
                'signed_error_spearman': signed['spearman'],
                'signed_error_p_value': signed['p_value'],
                'absolute_error_spearman': absolute['spearman'],
                'absolute_error_p_value': absolute['p_value'],
                'count': absolute['count'],
            })

        for factor, factor_strata in stratum_by_factor.items():
            grouped = defaultdict(list)
            for row in joined:
                key = (row['instance_id'], row['depot_index'])
                grouped[factor_strata[key]].append(row)
            for stratum, rows in grouped.items():
                metrics = regression_metrics(
                    [row['actual_cost'] for row in rows],
                    [row['predicted_cost'] for row in rows],
                )
                values = [row[factor] for row in rows] if factor != 'solver_status' else []
                stratified_rows.append({
                    'method': method,
                    'factor': factor,
                    'factor_name': FACTOR_NAMES[factor],
                    'stratum': stratum,
                    'factor_min': min(values) if values else None,
                    'factor_max': max(values) if values else None,
                    **metrics,
                    'mae_ratio_to_overall': metrics['mae'] / max(overall['mae'], 1e-9),
                })

    failure_rows = []
    for method in methods:
        for factor in (*CONTINUOUS_FACTORS, 'solver_status'):
            candidates = [
                row for row in stratified_rows
                if row['method'] == method and row['factor'] == factor and row['count'] >= 5
            ]
            if candidates:
                failure_rows.append(max(candidates, key=lambda row: row['mae_ratio_to_overall']))

    write_csv(output_dir / 'e1_structural_features.csv', feature_rows)
    write_csv(output_dir / 'e1_residual_details.csv', residual_rows)
    write_csv(output_dir / 'e1_residual_correlations.csv', correlation_rows)
    write_csv(output_dir / 'e1_stratified_metrics.csv', stratified_rows)
    write_csv(output_dir / 'e1_failure_regions.csv', failure_rows)
    return {
        'feature_count': len(feature_rows),
        'residual_count': len(residual_rows),
        'overall_metrics': overall_metrics,
        'correlations': correlation_rows,
        'failure_regions': failure_rows,
    }


def run_calibration_experiment(
    methods: Sequence[str],
    method_root: Path,
    validation_samples,
    all_instances,
    output_dir: Path,
    *,
    batch_size: int,
    minimum_bin_samples: int,
) -> dict:
    """执行 E2；输入原检查点和验证/测试数据，输出无测试泄漏的校准比较。"""

    validation_output = []
    test_group_output = []
    test_partition_output = []
    metric_rows = []
    parameter_report = {}
    selected_calibrators = {}

    for method in methods:
        print(f'[E2] 加载检查点并生成验证预测：{method}', flush=True)
        predictor = load_saved_predictor(method, method_root / method, batch_size)
        validation_predictions = np.asarray(
            predictor.predict(validation_samples), dtype=float
        )
        validation_rows = make_prediction_rows(
            validation_samples, validation_predictions, all_instances
        )
        test_rows = read_group_predictions(method_root / method / 'group_predictions.csv')
        calibrators = fit_cost_calibrators(
            validation_predictions,
            [row['actual_cost'] for row in validation_rows],
            [row['group_customer_count'] for row in validation_rows],
            minimum_bin_samples=minimum_bin_samples,
        )

        selection = select_calibrator_by_grouped_cv(
            validation_predictions,
            [row['actual_cost'] for row in validation_rows],
            [row['group_customer_count'] for row in validation_rows],
            [row['instance_id'] for row in validation_rows],
            minimum_bin_samples=minimum_bin_samples,
        )
        for calibrator_name, mae in selection['scores'].items():
            metric_rows.append({
                'method': method,
                'calibrator': calibrator_name,
                'split': 'validation_grouped_cv',
                'level': 'group',
                'count': len(validation_rows),
                'mae': mae,
                'rmse': None,
                'wape_percent': None,
                'r2': None,
                'spearman': None,
                'bias': None,
            })
        method_parameters = {}
        for calibrator_name, calibrator in calibrators.items():
            method_parameters[calibrator_name] = calibrator.parameters
            calibrated_validation = calibrator.predict(
                validation_predictions,
                [row['group_customer_count'] for row in validation_rows],
            )
            current_validation_rows = []
            for base, predicted in zip(validation_rows, calibrated_validation):
                row = dict(base)
                row['method'] = method
                row['calibrator'] = calibrator_name
                row['predicted_cost'] = float(predicted)
                row['error'] = float(predicted - row['actual_cost'])
                row['absolute_error'] = abs(row['error'])
                validation_output.append(row)
                current_validation_rows.append(row)
            validation_partitions = aggregate_partition_predictions(current_validation_rows)
            group_metric = metric_row(
                method, calibrator_name, 'validation', 'group', current_validation_rows
            )
            partition_metric = metric_row(
                method, calibrator_name, 'validation', 'partition_sum', validation_partitions
            )
            metric_rows.extend([group_metric, partition_metric])
            calibrated_test = calibrator.predict(
                [row['predicted_cost'] for row in test_rows],
                [row['group_customer_count'] for row in test_rows],
            )
            current_test_rows = []
            for base, predicted in zip(test_rows, calibrated_test):
                row = dict(base)
                row['method'] = method
                row['calibrator'] = calibrator_name
                row['predicted_cost'] = float(predicted)
                row['error'] = float(predicted - row['actual_cost'])
                row['absolute_error'] = abs(row['error'])
                test_group_output.append(row)
                current_test_rows.append(row)
            test_partitions = aggregate_partition_predictions(current_test_rows)
            for row in test_partitions:
                row['method'] = method
                row['calibrator'] = calibrator_name
                test_partition_output.append(row)
            metric_rows.extend([
                metric_row(method, calibrator_name, 'test', 'group', current_test_rows),
                metric_row(method, calibrator_name, 'test', 'partition_sum', test_partitions),
            ])

        selected_calibrators[method] = selection
        parameter_report[method] = method_parameters

    write_csv(output_dir / 'e2_validation_predictions.csv', validation_output)
    write_csv(output_dir / 'e2_test_group_predictions.csv', test_group_output)
    write_csv(output_dir / 'e2_test_partition_predictions.csv', test_partition_output)
    write_csv(output_dir / 'e2_calibration_metrics.csv', metric_rows)
    write_json(output_dir / 'e2_calibration_parameters.json', {
        'fit_split': 'validation',
        'test_labels_used_for_fitting': False,
        'parameters': parameter_report,
        'selected_by_validation': selected_calibrators,
    })
    return {
        'fit_split': 'validation',
        'test_labels_used_for_fitting': False,
        'selected_by_validation': selected_calibrators,
        'metrics': metric_rows,
    }


def find_metric(e2_report: Mapping, method: str, calibrator: str, level: str) -> Mapping:
    """查找测试指标；输入 E2 报告与身份字段，输出唯一匹配记录。"""

    return next(
        row for row in e2_report['metrics']
        if row['method'] == method
        and row['calibrator'] == calibrator
        and row['split'] == 'test'
        and row['level'] == level
    )


def write_summary(path: Path, methods: Sequence[str], e1_report: Mapping, e2_report: Mapping) -> None:
    """生成导师汇报用中文结果；输入 E1/E2 报告，输出 Markdown 文档。"""

    lines = [
        '# 七种成本代理 E1 结构残差审计与 E2 校准实验',
        '',
        '## 实验边界',
        '',
        '- 复用既有 1,390 个真实仓库组标签，不重新运行 Phase 2+3 求解器。',
        '- E1 只在外部留出测试批次上审计残差，不用于训练或选模型。',
        '- E2 的校准器只在原验证集拟合，校准类型由按完整实例分组的 5 折交叉验证选择；测试标签不参与拟合或选择。',
        '- 预测单元仍是“一个仓库及其客户组”；完整分区预测为各非空仓库组之和。',
        '',
        '## E1：最明显的结构失效区域',
        '',
        '| 方法 | 绝对误差相关性最强的因子 | Spearman ρ | MAE 放大最明显的分层 | 相对总体 MAE |',
        '|---|---|---:|---|---:|',
    ]
    for method in methods:
        correlations = [
            row for row in e1_report['correlations']
            if row['method'] == method and row['absolute_error_spearman'] is not None
        ]
        strongest = max(correlations, key=lambda row: abs(row['absolute_error_spearman']))
        failures = [row for row in e1_report['failure_regions'] if row['method'] == method]
        worst = max(failures, key=lambda row: row['mae_ratio_to_overall'])
        lines.append(
            f"| {METHOD_NAMES[method]} | {strongest['factor_name']} | "
            f"{strongest['absolute_error_spearman']:.3f} | "
            f"{worst['factor_name']} / {worst['stratum']} (n={worst['count']}) | "
            f"{worst['mae_ratio_to_overall']:.2f}× |"
        )

    lines.extend([
        '',
        '相关性用于定位失效区域，不直接等同于因果关系。客户组规模、候选点数、变量数和求解时间彼此相关，'
        '因此最终结构主张仍需由 E3 消融实验确认。',
        '',
        '## E2：验证集选择后的校准结果',
        '',
        '| 方法 | 验证集选择的校准器 | 原始组 MAE | 校准组 MAE | 原始分区 MAE | 校准分区 MAE |',
        '|---|---|---:|---:|---:|---:|',
    ])
    for method in methods:
        selected = e2_report['selected_by_validation'][method]['calibrator']
        raw_group = find_metric(e2_report, method, 'raw', 'group')
        selected_group = find_metric(e2_report, method, selected, 'group')
        raw_partition = find_metric(e2_report, method, 'raw', 'partition_sum')
        selected_partition = find_metric(e2_report, method, selected, 'partition_sum')
        lines.append(
            f"| {METHOD_NAMES[method]} | {selected} | {raw_group['mae']:.3f} | "
            f"{selected_group['mae']:.3f} | {raw_partition['mae']:.3f} | "
            f"{selected_partition['mae']:.3f} |"
        )

    gancp_selected = e2_report['selected_by_validation']['gancp']['calibrator']
    gancp_raw_group = find_metric(e2_report, 'gancp', 'raw', 'group')
    gancp_selected_group = find_metric(e2_report, 'gancp', gancp_selected, 'group')
    gancp_raw_partition = find_metric(e2_report, 'gancp', 'raw', 'partition_sum')
    gancp_selected_partition = find_metric(
        e2_report, 'gancp', gancp_selected, 'partition_sum'
    )
    ltr_selected = e2_report['selected_by_validation']['decision_focused_ltr']['calibrator']
    ltr_selected_group = find_metric(
        e2_report, 'decision_focused_ltr', ltr_selected, 'group'
    )
    ltr_selected_partition = find_metric(
        e2_report, 'decision_focused_ltr', ltr_selected, 'partition_sum'
    )
    lines.extend([
        '',
        '### E2 的核心判断',
        '',
        f"- GANCP 经 `{gancp_selected}` 后，组 MAE 从 `{gancp_raw_group['mae']:.3f}` "
        f"降至 `{gancp_selected_group['mae']:.3f}`，分区 MAE 从 "
        f"`{gancp_raw_partition['mae']:.3f}` 降至 `{gancp_selected_partition['mae']:.3f}`，"
        f"分区 WAPE 为 `{gancp_selected_partition['wape_percent']:.2f}%`。它是后续新模型必须超过的最强校准基线。",
        f"- Decision-Focused LTR 经 `{ltr_selected}` 后恢复到组 MAE "
        f"`{ltr_selected_group['mae']:.3f}`、分区 MAE `{ltr_selected_partition['mae']:.3f}`；"
        '这证明其主要问题是排序目标没有确定绝对成本尺度，但校准后仍不是最强模型。',
        '- 其余方法多数由分组交叉验证选择“不校准”；这表明它们的剩余误差不能被简单输出变换稳定修复。',
    ])

    lines.extend([
        '',
        '## 结果应如何用于下一步模型',
        '',
        '1. 若某方法经简单校准后大幅改善，其首要缺陷是输出尺度，而不是排序能力；新模型必须把绝对成本校准作为显式目标。',
        '2. 若校准后在道路非对称、空间扩散或大规模层仍有明显残差，其缺陷不能由后处理修复，需要改输入表示和聚合结构。',
        '3. 若误差主要集中在 FEASIBLE、高 gap 或高求解时间标签，应在新模型中加入标签可靠性加权，避免把求解噪声当成规律。',
        '4. 下一步进入 E3 时，应先实现“有向多模态关系编码”和“仓库条件多尺度聚合”，再加入分区求和一致损失；每次只增加一个组件。',
        '',
        '## 产物说明',
        '',
        '- `e1_structural_features.csv`：测试仓库组的结构与求解可靠性变量。',
        '- `e1_residual_details.csv`：七方法逐组残差和结构变量。',
        '- `e1_residual_correlations.csv`：结构因子与有符号/绝对残差的秩相关。',
        '- `e1_stratified_metrics.csv`：各结构分层的 MAE、WAPE、偏差和 R²。',
        '- `e1_failure_regions.csv`：每种方法在各因子上的最差分层。',
        '- `e2_calibration_metrics.csv`：原始、全局仿射、分规模仿射和单调校准的验证/测试指标。',
        '- `e2_calibration_parameters.json`：仅由验证集拟合的冻结参数和验证集选择结果。',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None) -> dict:
    """运行 E1/E2 完整分析；输入可选命令行参数，输出并落盘综合报告。"""

    args = build_parser().parse_args(argv)
    experiment_dir = args.experiment_dir.resolve()
    parent_dir = experiment_dir.parent
    history_dir = (args.history_dir or parent_dir / 'training_data').resolve()
    test_history_dir = (args.test_history_dir or parent_dir / 'heldout_data').resolve()
    output_dir = (args.output_dir or experiment_dir / 'structure_calibration_analysis').resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    experiment_report = read_json(experiment_dir / 'experiment_report.json')
    methods = list(experiment_report['requested_methods'])
    customer_sizes = list(experiment_report['data']['customer_sizes'])
    split_seed = int(experiment_report['data']['split_seed'])
    primary_files = _discover_result_files(history_dir, customer_sizes)
    test_files = _discover_result_files(test_history_dir, customer_sizes)

    print('[准备] 读取固定路网并重建原验证/测试样本。', flush=True)
    graph, distance, distance_stats = prepare_manhattan_road_network(
        args.graph_path,
        show_distance_progress=False,
    )
    feature_builder = GroupFeatureBuilder(graph, distance)
    primary_samples, primary_instances = load_historical_group_graphs(
        primary_files, feature_builder
    )
    raw_test_samples, raw_test_instances = load_historical_group_graphs(
        test_files, feature_builder
    )
    test_samples, test_instances = namespace_external_test_data(
        raw_test_samples, raw_test_instances
    )
    all_instances = {**primary_instances, **test_instances}
    split = build_benchmark_split(
        primary_instances,
        test_instances,
        seed=split_seed,
        validation_fraction=args.validation_fraction,
        test_fraction=0.15,
    )
    validation_samples = [
        sample for sample in primary_samples
        if sample.instance_id in split['validation']
    ]
    test_samples = [
        sample for sample in test_samples
        if sample.instance_id in split['test']
    ]

    print('[E1] 开始结构化残差审计。', flush=True)
    diagnostics = load_phase23_diagnostics(test_files, instance_prefix='test::')
    e1_report = analyze_structural_residuals(
        methods,
        experiment_dir / 'methods',
        test_samples,
        test_instances,
        diagnostics,
        output_dir,
    )
    print('[E2] 开始仅基于验证集的校准实验。', flush=True)
    e2_report = run_calibration_experiment(
        methods,
        experiment_dir / 'methods',
        validation_samples,
        all_instances,
        output_dir,
        batch_size=args.batch_size,
        minimum_bin_samples=args.minimum_bin_samples,
    )

    report = {
        'status': 'completed',
        'completed_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_seconds': time.perf_counter() - start,
        'experiment_dir': str(experiment_dir),
        'history_dir': str(history_dir),
        'test_history_dir': str(test_history_dir),
        'graph_path': str(args.graph_path),
        'methods': methods,
        'validation_group_count': len(validation_samples),
        'test_group_count': len(test_samples),
        'distance_initialization': distance_stats,
        'e1': e1_report,
        'e2': e2_report,
    }
    write_json(output_dir / 'analysis_report.json', report)
    write_summary(output_dir / 'summary.md', methods, e1_report, e2_report)
    print(f'[完成] E1/E2 结果已写入：{output_dir}', flush=True)
    return report


if __name__ == '__main__':
    main()
