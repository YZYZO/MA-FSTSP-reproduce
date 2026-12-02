"""运行 E3 组件消融和 E4 五种子正式成本代理比较。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH
from problem import prepare_manhattan_road_network
from scripts.run_gancp_cost_surrogate_pilot import _discover_result_files
from scripts.run_seven_cost_surrogate_benchmark import (
    aggregate_partition_rows,
    build_benchmark_split,
    evaluate_prediction_rows,
    group_prediction_rows,
    namespace_external_test_data,
)
from src.aligned_cost_surrogate import (
    AlignedCostRegressor,
    paired_multiseed_cluster_bootstrap,
    parameter_count,
    train_aligned_cost_model,
)
from src.cost_surrogate_diagnostics import (
    aggregate_partition_predictions,
    fit_cost_calibrators,
    select_calibrator_by_grouped_cv,
)
from src.phase23_cost_surrogate import (
    GraphCostRegressor,
    GroupFeatureBuilder,
    load_historical_group_graphs,
    predict_group_costs,
    train_graph_cost_regressor,
)
from src.seven_method_surrogates import DelegationCostRegressor


E3_CONFIGURATIONS = {
    'a0_delegate': {
        'description': 'Learning to Delegate 仓库条件注意力基础模型',
        'model': 'delegate',
        'hidden_dim': 64,
    },
    'wide_a0_delegate': {
        'description': '参数量加宽但不加入新结构的控制基线',
        'model': 'delegate',
        'hidden_dim': 106,
    },
    'a1_directed': {
        'description': 'A0 + 有向卡车/无人机客户间关系传播',
        'model': 'aligned',
        'relation_mode': 'directed',
        'customer_messages': True,
        'extensive_pooling': False,
    },
    'a1_symmetric': {
        'description': 'A1 去掉卡车道路方向的对称关系消融',
        'model': 'aligned',
        'relation_mode': 'symmetric',
        'customer_messages': True,
        'extensive_pooling': False,
    },
    'a1_no_drone': {
        'description': 'A1 去掉无人机距离通道的关系消融',
        'model': 'aligned',
        'relation_mode': 'no_drone',
        'customer_messages': True,
        'extensive_pooling': False,
    },
    'a1_depot_messages': {
        'description': 'A1 去掉客户间传播、只保留仓库相关消息',
        'model': 'aligned',
        'relation_mode': 'directed',
        'customer_messages': False,
        'extensive_pooling': False,
    },
    'a2_extensive': {
        'description': 'A1 + 广延/强度多尺度聚合',
        'model': 'aligned',
        'relation_mode': 'directed',
        'customer_messages': True,
        'extensive_pooling': True,
    },
    'a3_sum': {
        'description': 'A2 + 分区求和一致损失',
        'model': 'aligned',
        'relation_mode': 'directed',
        'customer_messages': True,
        'extensive_pooling': True,
        'sum_loss_weight': 0.25,
    },
    'a4_reliability': {
        'description': 'A3 + 求解 gap 可靠性加权',
        'model': 'aligned',
        'relation_mode': 'directed',
        'customer_messages': True,
        'extensive_pooling': True,
        'sum_loss_weight': 0.25,
        'reliability_weighting': True,
    },
    'full': {
        'description': 'A4 + 弱实例内排序辅助项',
        'model': 'aligned',
        'relation_mode': 'directed',
        'customer_messages': True,
        'extensive_pooling': True,
        'sum_loss_weight': 0.25,
        'ranking_loss_weight': 0.001,
        'reliability_weighting': True,
    },
}


def build_parser() -> argparse.ArgumentParser:
    """构造 E3/E4 参数；输入为空，输出命令行解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-experiment-dir', type=Path, required=True)
    parser.add_argument('--history-dir', type=Path, default=None)
    parser.add_argument('--test-history-dir', type=Path, default=None)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--stage', choices=('all', 'e3', 'e4'), default='all')
    parser.add_argument('--pilot-seed', type=int, default=261128)
    parser.add_argument(
        '--formal-seeds',
        type=int,
        nargs='+',
        default=[261128, 261129, 261130, 261131, 261132],
    )
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--instances-per-batch', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--e3-max-epochs', type=int, default=120)
    parser.add_argument('--e3-patience', type=int, default=18)
    parser.add_argument('--e4-max-epochs', type=int, default=160)
    parser.add_argument('--e4-patience', type=int, default=25)
    parser.add_argument('--torch-threads', type=int, default=8)
    parser.add_argument('--bootstrap-repetitions', type=int, default=2000)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--quick', action='store_true')
    return parser


def write_json(path: Path, payload: Mapping) -> None:
    """原子写出 UTF-8 JSON；输入路径和对象，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def read_json(path: Path) -> dict:
    """读取 UTF-8 JSON；输入路径，输出字典。"""

    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    """写出 UTF-8 CSV；输入同构记录，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """读取预测 CSV；输入路径，输出保留字符串身份和浮点指标的记录。"""

    integer_fields = {'customer_size', 'depot_index', 'depot_node', 'group_customer_count'}
    float_fields = {'actual_cost', 'predicted_cost', 'error', 'absolute_error'}
    rows = []
    with path.open('r', encoding='utf-8', newline='') as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for field in integer_fields & set(row):
                row[field] = int(row[field])
            for field in float_fields & set(row):
                row[field] = float(row[field])
            rows.append(row)
    return rows


def load_reliability_weights(result_files: Sequence[Path]) -> dict[tuple[str, int], float]:
    """从训练标签恢复可靠性权重；输入 NPZ 文件，输出组身份到权重的映射。"""

    weights = {}
    for result_file in result_files:
        with np.load(result_file, allow_pickle=False) as data:
            for row_index, encoded in enumerate(data['phase2_orders_json']):
                instance_id = f'{result_file.stem}__{row_index:04d}'
                records = json.loads(str(encoded))
                for depot_index, record in enumerate(records):
                    if not record.get('customers'):
                        continue
                    diagnostics = record.get('set_tsp_diagnostics') or {}
                    status = diagnostics.get('status', 'UNKNOWN')
                    gap = float(diagnostics.get('relative_gap') or 0.0)
                    # OPTIMAL 标签保持满权重；FEASIBLE 标签按 gap 温和降权且下限为 0.5。
                    weight = 1.0 if status == 'OPTIMAL' else max(0.5, 1.0 / (1.0 + 5.0 * gap))
                    weights[(instance_id, depot_index)] = float(weight)
    return weights


def build_model(configuration: Mapping) -> torch.nn.Module:
    """根据消融配置构造模型；输入配置字典，输出未训练网络。"""

    hidden_dim = int(configuration.get('hidden_dim', 64))
    if configuration['model'] == 'delegate':
        return DelegationCostRegressor(hidden_dim=hidden_dim)
    return AlignedCostRegressor(
        hidden_dim=hidden_dim,
        relation_layers=2,
        relation_mode=configuration.get('relation_mode', 'directed'),
        customer_messages=bool(configuration.get('customer_messages', True)),
        extensive_pooling=bool(configuration.get('extensive_pooling', False)),
    )


def completed_run(run_dir: Path, resume: bool) -> dict | None:
    """读取可续跑结果；输入运行目录和续跑开关，输出已完成报告或空值。"""

    report_path = run_dir / 'report.json'
    if resume and report_path.exists():
        report = read_json(report_path)
        if report.get('status') == 'completed':
            return report
    return None


def run_proposed_configuration(
    name: str,
    configuration: Mapping,
    seed: int,
    train_samples,
    validation_samples,
    test_samples,
    all_instances,
    reliability_weights,
    run_dir: Path,
    args,
    *,
    max_epochs: int,
    patience: int,
) -> dict:
    """训练并评价一个 E3 配置；输入共享数据和运行参数，输出单种子报告。"""

    previous = completed_run(run_dir, args.resume)
    if previous is not None:
        print(f'[跳过] {name} seed={seed}', flush=True)
        return previous
    run_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = build_model(configuration)
    training_weights = (
        reliability_weights if configuration.get('reliability_weighting') else None
    )
    print(
        f'[训练] {name} seed={seed} params={parameter_count(model)}',
        flush=True,
    )
    model, training = train_aligned_cost_model(
        model,
        train_samples,
        validation_samples,
        reliability_weights=training_weights,
        sum_loss_weight=float(configuration.get('sum_loss_weight', 0.0)),
        ranking_loss_weight=float(configuration.get('ranking_loss_weight', 0.0)),
        instances_per_batch=args.instances_per_batch,
        learning_rate=args.learning_rate,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        device=args.device,
    )
    validation_predictions = predict_group_costs(
        model, validation_samples, batch_size=args.batch_size, device=args.device
    )
    test_predictions = predict_group_costs(
        model, test_samples, batch_size=args.batch_size, device=args.device
    )
    validation_rows = group_prediction_rows(
        validation_samples, validation_predictions, all_instances
    )
    test_rows = group_prediction_rows(test_samples, test_predictions, all_instances)
    validation_partitions = aggregate_partition_rows(validation_rows)
    test_partitions = aggregate_partition_rows(test_rows)
    write_csv(run_dir / 'validation_group_predictions.csv', validation_rows)
    write_csv(run_dir / 'test_group_predictions.csv', test_rows)
    write_csv(run_dir / 'test_partition_predictions.csv', test_partitions)
    torch.save({
        'configuration': name,
        'configuration_values': dict(configuration),
        'seed': seed,
        'state_dict': model.state_dict(),
    }, run_dir / 'surrogate.pt')
    report = {
        'status': 'completed',
        'configuration': name,
        'description': configuration['description'],
        'seed': seed,
        'training': training,
        'validation_metrics': evaluate_prediction_rows(
            validation_rows, validation_partitions
        ),
        'test_metrics': evaluate_prediction_rows(test_rows, test_partitions),
        'elapsed_seconds': time.perf_counter() - start,
    }
    write_json(run_dir / 'report.json', report)
    group_mae = report['test_metrics']['group']['overall']['mae']
    partition_mae = report['test_metrics']['partition_sum']['overall']['mae']
    print(
        f'[完成] {name} seed={seed} group_MAE={group_mae:.4f} '
        f'partition_MAE={partition_mae:.4f}',
        flush=True,
    )
    return report


def run_calibrated_gancp(
    seed: int,
    train_samples,
    validation_samples,
    test_samples,
    all_instances,
    run_dir: Path,
    args,
    *,
    max_epochs: int,
    patience: int,
) -> dict:
    """训练并校准一个 GANCP 强基线；输入共享数据，输出无测试泄漏的单种子报告。"""

    previous = completed_run(run_dir, args.resume)
    if previous is not None:
        print(f'[跳过] gancp_calibrated seed={seed}', flush=True)
        return previous
    run_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    print(f'[训练] gancp_calibrated seed={seed}', flush=True)
    model, training = train_graph_cost_regressor(
        train_samples,
        validation_samples,
        hidden_dim=64,
        message_layers=2,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        device=args.device,
    )
    validation_predictions = predict_group_costs(
        model, validation_samples, batch_size=args.batch_size, device=args.device
    )
    raw_test_predictions = predict_group_costs(
        model, test_samples, batch_size=args.batch_size, device=args.device
    )
    validation_rows = group_prediction_rows(
        validation_samples, validation_predictions, all_instances
    )
    raw_test_rows = group_prediction_rows(
        test_samples, raw_test_predictions, all_instances
    )
    selection = select_calibrator_by_grouped_cv(
        validation_predictions,
        [row['actual_cost'] for row in validation_rows],
        [row['group_customer_count'] for row in validation_rows],
        [row.get('source_instance_id', row['instance_id']) for row in validation_rows],
    )
    calibrators = fit_cost_calibrators(
        validation_predictions,
        [row['actual_cost'] for row in validation_rows],
        [row['group_customer_count'] for row in validation_rows],
    )
    selected_name = selection['calibrator']
    selected = calibrators[selected_name]
    calibrated_predictions = selected.predict(
        raw_test_predictions,
        [row['group_customer_count'] for row in raw_test_rows],
    )
    calibrated_rows = []
    for base, predicted in zip(raw_test_rows, calibrated_predictions):
        row = dict(base)
        row['predicted_cost'] = float(predicted)
        row['error'] = float(predicted - row['actual_cost'])
        row['absolute_error'] = abs(row['error'])
        calibrated_rows.append(row)
    raw_partitions = aggregate_partition_rows(raw_test_rows)
    calibrated_partitions = aggregate_partition_rows(calibrated_rows)
    write_csv(run_dir / 'validation_group_predictions.csv', validation_rows)
    write_csv(run_dir / 'raw_test_group_predictions.csv', raw_test_rows)
    write_csv(run_dir / 'test_group_predictions.csv', calibrated_rows)
    write_csv(run_dir / 'test_partition_predictions.csv', calibrated_partitions)
    torch.save({
        'configuration': 'gancp_calibrated',
        'seed': seed,
        'state_dict': model.state_dict(),
    }, run_dir / 'surrogate.pt')
    report = {
        'status': 'completed',
        'configuration': 'gancp_calibrated',
        'seed': seed,
        'training': training,
        'calibration_selection': selection,
        'calibration_parameters': selected.parameters,
        'raw_test_metrics': evaluate_prediction_rows(raw_test_rows, raw_partitions),
        'test_metrics': evaluate_prediction_rows(calibrated_rows, calibrated_partitions),
        'elapsed_seconds': time.perf_counter() - start,
    }
    write_json(run_dir / 'report.json', report)
    print(
        f"[完成] gancp_calibrated seed={seed} selected={selected_name} "
        f"group_MAE={report['test_metrics']['group']['overall']['mae']:.4f}",
        flush=True,
    )
    return report


def write_e3_report(output_dir: Path, reports: Mapping[str, Mapping], pilot_seed: int) -> dict:
    """汇总 E3 单种子消融；输入各配置报告，输出结构化报告与 Markdown。"""

    rows = []
    for name in E3_CONFIGURATIONS:
        report = reports[name]
        group = report['test_metrics']['group']['overall']
        partition = report['test_metrics']['partition_sum']['overall']
        rows.append({
            'configuration': name,
            'description': report['description'],
            'seed': pilot_seed,
            'parameter_count': report['training']['parameter_count'],
            'epochs': report['training']['epochs_completed'],
            'group_mae': group['mae'],
            'group_wape_percent': group['wape_percent'],
            'group_r2': group['r2'],
            'group_bias': group['bias'],
            'partition_mae': partition['mae'],
            'partition_wape_percent': partition['wape_percent'],
            'partition_r2': partition['r2'],
            'partition_bias': partition['bias'],
            'elapsed_seconds': report['elapsed_seconds'],
        })
    write_csv(output_dir / 'e3_ablation_metrics.csv', rows)
    report = {'pilot_seed': pilot_seed, 'configurations': rows}
    write_json(output_dir / 'e3_report.json', report)

    lines = [
        '# E3 结构—尺度—分解对齐模型单种子消融',
        '',
        f'- 统一种子：`{pilot_seed}`',
        '- 训练/验证/测试切分与七方法正式实验完全一致。',
        '- `101+` 只作为补充分层，不作为论文核心贡献或成败条件。',
        '',
        '| 配置 | 参数量 | 组 MAE | 组 WAPE | 分区 MAE | 分区 WAPE |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        lines.append(
            f"| {row['configuration']} | {row['parameter_count']} | "
            f"{row['group_mae']:.3f} | {row['group_wape_percent']:.2f}% | "
            f"{row['partition_mae']:.3f} | {row['partition_wape_percent']:.2f}% |"
        )
    lines.extend([
        '',
        '逐行差异只能用于筛选结构；最终结论以 E4 五种子均值和配对置信区间为准。',
        '',
    ])
    (output_dir / 'e3_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return report


def aggregate_seed_reports(name: str, reports: Sequence[Mapping]) -> list[dict]:
    """计算多种子均值与标准差；输入模型名和报告，输出组级/分区级长表。"""

    output = []
    for level in ('group', 'partition_sum'):
        for metric in ('mae', 'wape_percent', 'r2', 'bias'):
            values = np.asarray([
                report['test_metrics'][level]['overall'][metric]
                for report in reports
            ], dtype=float)
            output.append({
                'model': name,
                'level': level,
                'metric': metric,
                'seed_count': len(values),
                'mean': float(np.mean(values)),
                'std': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                'minimum': float(np.min(values)),
                'maximum': float(np.max(values)),
            })
    return output


def aggregate_stratified_seed_reports(
    name: str,
    reports: Sequence[Mapping],
) -> list[dict]:
    """汇总多种子分层指标；输入模型名和报告，输出实例规模与仓库组规模长表。"""

    rows = []
    strata = []
    for customer_size in ('50', '100', '150'):
        strata.extend([
            ('group_customer_size', customer_size, 'group', 'by_customer_size'),
            ('partition_customer_size', customer_size, 'partition_sum', 'by_customer_size'),
        ])
    for group_bin in ('1-10', '11-25', '26-50', '51-100', '101+'):
        strata.append((
            'group_customer_count',
            group_bin,
            'group',
            'by_group_customer_count',
        ))
    for stratum_type, stratum, level, section in strata:
        for metric in ('mae', 'wape_percent', 'bias'):
            values = np.asarray([
                report['test_metrics'][level][section][stratum][metric]
                for report in reports
            ], dtype=float)
            rows.append({
                'model': name,
                'stratum_type': stratum_type,
                'stratum': stratum,
                'level': level,
                'metric': metric,
                'seed_count': len(values),
                'mean': float(np.mean(values)),
                'std': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            })
    return rows


def write_e4_report(
    output_dir: Path,
    seeds: Sequence[int],
    full_reports: Sequence[Mapping],
    gancp_reports: Sequence[Mapping],
    bootstrap_repetitions: int,
) -> dict:
    """汇总 E4 五种子与配对 bootstrap；输入正式运行结果，输出最终比较报告。"""

    seed_rows = []
    for model_name, reports in (
        ('full', full_reports),
        ('gancp_calibrated', gancp_reports),
    ):
        for report in reports:
            group = report['test_metrics']['group']['overall']
            partition = report['test_metrics']['partition_sum']['overall']
            seed_rows.append({
                'model': model_name,
                'seed': report['seed'],
                'group_mae': group['mae'],
                'group_wape_percent': group['wape_percent'],
                'group_r2': group['r2'],
                'group_bias': group['bias'],
                'partition_mae': partition['mae'],
                'partition_wape_percent': partition['wape_percent'],
                'partition_r2': partition['r2'],
                'partition_bias': partition['bias'],
                'elapsed_seconds': report['elapsed_seconds'],
            })
    aggregate_rows = [
        *aggregate_seed_reports('full', full_reports),
        *aggregate_seed_reports('gancp_calibrated', gancp_reports),
    ]
    stratified_rows = [
        *aggregate_stratified_seed_reports('full', full_reports),
        *aggregate_stratified_seed_reports('gancp_calibrated', gancp_reports),
    ]
    write_csv(output_dir / 'e4_seed_metrics.csv', seed_rows)
    write_csv(output_dir / 'e4_aggregate_metrics.csv', aggregate_rows)
    write_csv(output_dir / 'e4_stratified_metrics.csv', stratified_rows)

    full_dirs = [
        output_dir / 'formal_runs' / 'full' / f'seed_{seed}' for seed in seeds
    ]
    gancp_dirs = [
        output_dir / 'formal_runs' / 'gancp_calibrated' / f'seed_{seed}'
        for seed in seeds
    ]
    full_seed_groups = [
        read_csv(run_dir / 'test_group_predictions.csv') for run_dir in full_dirs
    ]
    gancp_seed_groups = [
        read_csv(run_dir / 'test_group_predictions.csv') for run_dir in gancp_dirs
    ]
    full_seed_partitions = [
        aggregate_partition_predictions(rows) for rows in full_seed_groups
    ]
    gancp_seed_partitions = [
        aggregate_partition_predictions(rows) for rows in gancp_seed_groups
    ]
    group_bootstrap = paired_multiseed_cluster_bootstrap(
        full_seed_groups,
        gancp_seed_groups,
        repetitions=bootstrap_repetitions,
        seed=261128,
    )
    partition_bootstrap = paired_multiseed_cluster_bootstrap(
        full_seed_partitions,
        gancp_seed_partitions,
        repetitions=bootstrap_repetitions,
        seed=1261128,
    )
    bootstrap = {
        'difference_definition': (
            'mean_over_seeds(full_instance_mae_minus_calibrated_gancp_instance_mae)'
        ),
        'group': group_bootstrap,
        'partition_sum': partition_bootstrap,
    }
    write_json(output_dir / 'e4_bootstrap.json', bootstrap)

    def aggregate_value(model: str, level: str, metric: str) -> Mapping:
        return next(
            row for row in aggregate_rows
            if row['model'] == model and row['level'] == level and row['metric'] == metric
        )

    full_group = aggregate_value('full', 'group', 'mae')
    gancp_group = aggregate_value('gancp_calibrated', 'group', 'mae')
    full_partition = aggregate_value('full', 'partition_sum', 'mae')
    gancp_partition = aggregate_value('gancp_calibrated', 'partition_sum', 'mae')
    full_partition_wape = aggregate_value('full', 'partition_sum', 'wape_percent')
    gancp_partition_wape = aggregate_value(
        'gancp_calibrated', 'partition_sum', 'wape_percent'
    )
    success = {
        'lower_mean_group_mae': full_group['mean'] < gancp_group['mean'],
        'lower_mean_partition_mae': full_partition['mean'] < gancp_partition['mean'],
        'lower_mean_partition_wape': (
            full_partition_wape['mean'] < gancp_partition_wape['mean']
        ),
        'group_ci_upper_below_zero': group_bootstrap['ci95_upper'] < 0.0,
        'partition_ci_upper_below_zero': partition_bootstrap['ci95_upper'] < 0.0,
    }
    report = {
        'seeds': list(seeds),
        'aggregate_metrics': aggregate_rows,
        'stratified_metrics': stratified_rows,
        'bootstrap': bootstrap,
        'success': success,
    }
    write_json(output_dir / 'e4_report.json', report)
    lines = [
        '# E4 五种子正式比较',
        '',
        f"- 种子：{', '.join(str(seed) for seed in seeds)}",
        '- 对照：每个种子独立训练、仅由验证集选择校准器的 GANCP。',
        '- 置信区间：按完整实例配对 bootstrap；负差表示 Full 更好。',
        '',
        '| 模型 | 组 MAE（均值±标准差） | 分区 MAE（均值±标准差） | 分区 WAPE（均值±标准差） |',
        '|---|---:|---:|---:|',
        f"| Full | {full_group['mean']:.3f}±{full_group['std']:.3f} | "
        f"{full_partition['mean']:.3f}±{full_partition['std']:.3f} | "
        f"{full_partition_wape['mean']:.2f}%±{full_partition_wape['std']:.2f}% |",
        f"| 校准 GANCP | {gancp_group['mean']:.3f}±{gancp_group['std']:.3f} | "
        f"{gancp_partition['mean']:.3f}±{gancp_partition['std']:.3f} | "
        f"{gancp_partition_wape['mean']:.2f}%±{gancp_partition_wape['std']:.2f}% |",
        '',
        '### 按完整实例客户规模的 MAE 均值',
        '',
        '| 客户规模 | Full 组 MAE | GANCP 组 MAE | Full 分区 MAE | GANCP 分区 MAE |',
        '|---:|---:|---:|---:|---:|',
    ]
    for customer_size in ('50', '100', '150'):
        def stratified_value(model: str, level: str) -> float:
            return next(
                row['mean'] for row in stratified_rows
                if row['model'] == model
                and row['stratum'] == customer_size
                and row['level'] == level
                and row['metric'] == 'mae'
                and row['stratum_type'].endswith('customer_size')
            )
        lines.append(
            f"| {customer_size} | {stratified_value('full', 'group'):.3f} | "
            f"{stratified_value('gancp_calibrated', 'group'):.3f} | "
            f"{stratified_value('full', 'partition_sum'):.3f} | "
            f"{stratified_value('gancp_calibrated', 'partition_sum'):.3f} |"
        )
    lines.extend([
        '',
        f"- 组级配对 MAE 差：{group_bootstrap['mean_mae_difference']:.4f}，"
        f"95% CI [{group_bootstrap['ci95_lower']:.4f}, {group_bootstrap['ci95_upper']:.4f}]。",
        f"- 分区级配对 MAE 差：{partition_bootstrap['mean_mae_difference']:.4f}，"
        f"95% CI [{partition_bootstrap['ci95_lower']:.4f}, {partition_bootstrap['ci95_upper']:.4f}]。",
        '',
        f"- 是否全面超过强基线：`{all(success.values())}`。",
        '',
    ])
    (output_dir / 'e4_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return report


def main(argv=None) -> dict:
    """运行 E3/E4；输入可选参数，输出并落盘完整实验报告。"""

    args = build_parser().parse_args(argv)
    if args.quick:
        args.e3_max_epochs = min(args.e3_max_epochs, 2)
        args.e3_patience = 1
        args.e4_max_epochs = min(args.e4_max_epochs, 2)
        args.e4_patience = 1
        args.formal_seeds = args.formal_seeds[:2]
        args.bootstrap_repetitions = min(args.bootstrap_repetitions, 100)
    torch.set_num_threads(max(1, min(args.torch_threads, os.cpu_count() or 1)))
    baseline_dir = args.baseline_experiment_dir.resolve()
    parent_dir = baseline_dir.parent
    history_dir = (args.history_dir or parent_dir / 'training_data').resolve()
    test_history_dir = (args.test_history_dir or parent_dir / 'heldout_data').resolve()
    output_dir = (
        args.output_dir or baseline_dir / 'aligned_e3_e4_experiment'
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / 'run_state.json'
    start = time.perf_counter()

    baseline_report = read_json(baseline_dir / 'experiment_report.json')
    customer_sizes = list(baseline_report['data']['customer_sizes'])
    split_seed = int(baseline_report['data']['split_seed'])
    primary_files = _discover_result_files(history_dir, customer_sizes)
    test_files = _discover_result_files(test_history_dir, customer_sizes)
    write_json(state_path, {
        'status': 'preparing_data',
        'started_at': datetime.now().isoformat(timespec='seconds'),
    })
    print('[准备] 重建共享训练、验证与外部测试数据。', flush=True)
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
    all_samples = [*primary_samples, *test_samples]
    all_instances = {**primary_instances, **test_instances}
    split = build_benchmark_split(
        primary_instances,
        test_instances,
        seed=split_seed,
        validation_fraction=0.15,
        test_fraction=0.15,
    )
    train_samples = [sample for sample in all_samples if sample.instance_id in split['train']]
    validation_samples = [
        sample for sample in all_samples if sample.instance_id in split['validation']
    ]
    test_samples = [sample for sample in all_samples if sample.instance_id in split['test']]
    reliability_weights = load_reliability_weights(primary_files)

    e3_report = None
    if args.stage in {'all', 'e3'}:
        write_json(state_path, {'status': 'running_e3', 'pilot_seed': args.pilot_seed})
        e3_reports = {}
        for name, configuration in E3_CONFIGURATIONS.items():
            run_dir = output_dir / 'runs' / name / f'seed_{args.pilot_seed}'
            e3_reports[name] = run_proposed_configuration(
                name,
                configuration,
                args.pilot_seed,
                train_samples,
                validation_samples,
                test_samples,
                all_instances,
                reliability_weights,
                run_dir,
                args,
                max_epochs=args.e3_max_epochs,
                patience=args.e3_patience,
            )
        e3_report = write_e3_report(output_dir, e3_reports, args.pilot_seed)

    e4_report = None
    if args.stage in {'all', 'e4'}:
        write_json(state_path, {
            'status': 'running_e4',
            'formal_seeds': list(args.formal_seeds),
        })
        full_reports = []
        gancp_reports = []
        for seed in args.formal_seeds:
            full_reports.append(run_proposed_configuration(
                'full',
                E3_CONFIGURATIONS['full'],
                seed,
                train_samples,
                validation_samples,
                test_samples,
                all_instances,
                reliability_weights,
                output_dir / 'formal_runs' / 'full' / f'seed_{seed}',
                args,
                max_epochs=args.e4_max_epochs,
                patience=args.e4_patience,
            ))
            gancp_reports.append(run_calibrated_gancp(
                seed,
                train_samples,
                validation_samples,
                test_samples,
                all_instances,
                output_dir / 'formal_runs' / 'gancp_calibrated' / f'seed_{seed}',
                args,
                max_epochs=args.e4_max_epochs,
                patience=args.e4_patience,
            ))
        e4_report = write_e4_report(
            output_dir,
            args.formal_seeds,
            full_reports,
            gancp_reports,
            args.bootstrap_repetitions,
        )

    if e3_report is None and (output_dir / 'e3_report.json').exists():
        # 分阶段续跑 E4 时仍把已完成 E3 纳入统一交付报告。
        e3_report = read_json(output_dir / 'e3_report.json')

    report = {
        'status': 'completed',
        'completed_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_seconds': time.perf_counter() - start,
        'stage': args.stage,
        'data': {
            'train_group_count': len(train_samples),
            'validation_group_count': len(validation_samples),
            'test_group_count': len(test_samples),
            'split_seed': split_seed,
            'distance_initialization': distance_stats,
            'customer_101_plus_is_core_claim': False,
        },
        'configuration': {
            'pilot_seed': args.pilot_seed,
            'formal_seeds': list(args.formal_seeds),
            'e3_max_epochs': args.e3_max_epochs,
            'e3_patience': args.e3_patience,
            'e4_max_epochs': args.e4_max_epochs,
            'e4_patience': args.e4_patience,
            'learning_rate': args.learning_rate,
            'device': args.device,
            'torch_threads': torch.get_num_threads(),
        },
        'environment': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'numpy': np.__version__,
            'platform': platform.platform(),
        },
        'e3': e3_report,
        'e4': e4_report,
    }
    write_json(output_dir / 'experiment_report.json', report)
    write_json(state_path, {
        'status': 'completed',
        'experiment_report': str(output_dir / 'experiment_report.json'),
    })
    print(f'[全部完成] E3/E4 结果：{output_dir}', flush=True)
    return report


if __name__ == '__main__':
    main()
