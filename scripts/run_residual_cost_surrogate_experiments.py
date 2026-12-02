"""运行解析锚点残差模型的 E5、E6 与 E7 统一实验。"""

from __future__ import annotations

import argparse
import csv
import json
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
from scripts.run_aligned_cost_surrogate_experiments import run_calibrated_gancp
from scripts.run_gancp_cost_surrogate_pilot import _discover_result_files
from scripts.run_seven_cost_surrogate_benchmark import (
    aggregate_partition_rows,
    build_benchmark_split,
    evaluate_prediction_rows,
    group_prediction_rows,
    limit_split_for_quick_run,
    load_dataset_manifest,
    namespace_external_test_data,
    split_counts,
    verify_matching_label_protocols,
)
from src.aligned_cost_surrogate import paired_multiseed_cluster_bootstrap, parameter_count
from src.phase23_cost_surrogate import GroupFeatureBuilder, load_historical_group_graphs
from src.residual_cost_surrogate import (
    ResidualAlignedCostRegressor,
    predict_residual_costs,
    train_residual_cost_model,
)


E5_CONFIGURATIONS = {
    'residual_cost_scale': {
        'description': '旧 GANCP 成本尺度作为锚点，只训练组级对数残差',
        'anchor_mode': 'cost_scale',
        'sum_loss_weight': 0.0,
        'ranking_loss_weight': 0.0,
    },
    'residual_nn_tour': {
        'description': '有向近邻巡回作为道路解析锚点',
        'anchor_mode': 'nn_tour',
        'sum_loss_weight': 0.0,
        'ranking_loss_weight': 0.0,
    },
    'residual_hybrid': {
        'description': '近邻巡回与道路 MST 几何均值作为固定锚点',
        'anchor_mode': 'hybrid',
        'sum_loss_weight': 0.0,
        'ranking_loss_weight': 0.0,
    },
    'residual_learned_anchor': {
        'description': '在对数空间学习三种解析锚点的凸组合',
        'anchor_mode': 'learned',
        'sum_loss_weight': 0.0,
        'ranking_loss_weight': 0.0,
    },
}

E6_CONFIGURATIONS = {
    'proposed_mst_only': {
        'description': '完整残差结构，但训练时只使用 MST 分区',
        'anchor_mode': 'learned',
        'training_partition': 'mst',
        'sum_loss_weight': 0.5,
        'ranking_loss_weight': 0.001,
    },
    'proposed_multi_no_sum': {
        'description': '使用全部分区，但去掉完整分区求和一致损失',
        'anchor_mode': 'learned',
        'training_partition': 'all',
        'sum_loss_weight': 0.0,
        'ranking_loss_weight': 0.001,
    },
    'proposed_full': {
        'description': '多分区训练、学习锚点、分区一致与弱排序辅助的完整模型',
        'anchor_mode': 'learned',
        'training_partition': 'all',
        'sum_loss_weight': 0.5,
        'ranking_loss_weight': 0.001,
    },
}


def build_parser() -> argparse.ArgumentParser:
    """构造 E5-E7 命令行参数；输入为空，输出解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-dir', type=Path, required=True)
    parser.add_argument('--test-history-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=('all', 'e5', 'e6', 'e7'), default='all')
    parser.add_argument('--customer-sizes', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--validation-fraction', type=float, default=0.15)
    parser.add_argument('--pilot-seed', type=int, default=261202)
    parser.add_argument(
        '--formal-seeds',
        type=int,
        nargs='+',
        default=[261202, 261203, 261204, 261205, 261206],
    )
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--instances-per-batch', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--pilot-max-epochs', type=int, default=140)
    parser.add_argument('--pilot-patience', type=int, default=20)
    parser.add_argument('--formal-max-epochs', type=int, default=200)
    parser.add_argument('--formal-patience', type=int, default=30)
    parser.add_argument('--torch-threads', type=int, default=8)
    parser.add_argument('--bootstrap-repetitions', type=int, default=4000)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--quick', action='store_true')
    return parser


def write_json(path: Path, payload: Mapping) -> None:
    """原子写出 JSON；输入路径和对象，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def read_json(path: Path) -> dict:
    """读取 JSON；输入路径，输出字典。"""

    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    """写出同构记录 CSV；输入路径和记录，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """读取预测 CSV；输入路径，输出含数值类型恢复的记录。"""

    integer_fields = {'customer_size', 'depot_index', 'depot_node', 'group_customer_count'}
    float_fields = {'actual_cost', 'predicted_cost', 'error', 'absolute_error'}
    output = []
    with path.open('r', encoding='utf-8', newline='') as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for field in integer_fields & set(row):
                row[field] = int(row[field])
            for field in float_fields & set(row):
                row[field] = float(row[field])
            output.append(row)
    return output


def _completed_run(run_dir: Path, resume: bool) -> dict | None:
    """读取可续跑单模型报告；输入目录和续跑开关，输出已完成报告或空值。"""

    report_path = run_dir / 'report.json'
    if resume and report_path.exists():
        report = read_json(report_path)
        if report.get('status') == 'completed':
            return report
    return None


def _training_subset(samples, configuration: Mapping):
    """按实验配置选择训练分区；输入全部训练样本和配置，输出训练样本列表。"""

    if configuration.get('training_partition', 'all') == 'all':
        return list(samples)
    partition_name = str(configuration['training_partition'])
    return [sample for sample in samples if sample.partition_name == partition_name]


def run_residual_configuration(
    name: str,
    configuration: Mapping,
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
    """训练并评价一个残差配置；输入共享数据，输出单种子完整报告。"""

    previous = _completed_run(run_dir, args.resume)
    if previous is not None:
        print(f'[跳过] {name} seed={seed}', flush=True)
        return previous
    run_dir.mkdir(parents=True, exist_ok=True)
    selected_train = _training_subset(train_samples, configuration)
    model = ResidualAlignedCostRegressor(
        hidden_dim=args.hidden_dim,
        relation_layers=2,
        anchor_mode=str(configuration.get('anchor_mode', 'learned')),
    )
    print(
        f'[训练] {name} seed={seed} groups={len(selected_train)} '
        f'params={parameter_count(model)}',
        flush=True,
    )
    start = time.perf_counter()
    model, training = train_residual_cost_model(
        model,
        selected_train,
        validation_samples,
        sum_loss_weight=float(configuration.get('sum_loss_weight', 0.5)),
        ranking_loss_weight=float(configuration.get('ranking_loss_weight', 0.001)),
        instances_per_batch=args.instances_per_batch,
        learning_rate=args.learning_rate,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        device=args.device,
    )
    validation_predictions = predict_residual_costs(
        model,
        validation_samples,
        batch_size=args.batch_size,
        device=args.device,
    )
    test_predictions = predict_residual_costs(
        model,
        test_samples,
        batch_size=args.batch_size,
        device=args.device,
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
        'model_class': type(model).__name__,
        'configuration': name,
        'configuration_values': dict(configuration),
        'seed': int(seed),
        'state_dict': model.state_dict(),
    }, run_dir / 'surrogate.pt')
    report = {
        'status': 'completed',
        'configuration': name,
        'description': configuration['description'],
        'seed': int(seed),
        'training': training,
        'validation_metrics': evaluate_prediction_rows(
            validation_rows, validation_partitions
        ),
        'test_metrics': evaluate_prediction_rows(test_rows, test_partitions),
        'elapsed_seconds': time.perf_counter() - start,
    }
    write_json(run_dir / 'report.json', report)
    group = report['test_metrics']['group']['overall']
    partition = report['test_metrics']['partition_sum']['overall']
    print(
        f"[完成] {name} group_WAPE={group['wape_percent']:.2f}% "
        f"partition_WAPE={partition['wape_percent']:.2f}%",
        flush=True,
    )
    return report


def _summary_rows(reports: Mapping[str, Mapping]) -> list[dict]:
    """提取单种子核心指标；输入配置报告，输出扁平表格记录。"""

    rows = []
    for name, report in reports.items():
        group = report['test_metrics']['group']['overall']
        partition = report['test_metrics']['partition_sum']['overall']
        rows.append({
            'configuration': name,
            'group_mae': group['mae'],
            'group_wape_percent': group['wape_percent'],
            'group_r2': group['r2'],
            'group_bias': group['bias'],
            'partition_mae': partition['mae'],
            'partition_wape_percent': partition['wape_percent'],
            'partition_r2': partition['r2'],
            'partition_bias': partition['bias'],
        })
    return rows


def _write_stage_summary(path: Path, title: str, rows: Sequence[Mapping]) -> None:
    """写出 E5/E6 Markdown；输入标题和指标记录，无返回值。"""

    lines = [
        f'# {title}',
        '',
        '| 配置 | 组 MAE | 组 WAPE | 分区 MAE | 分区 WAPE | 分区偏差 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        lines.append(
            f"| {row['configuration']} | {row['group_mae']:.3f} | "
            f"{row['group_wape_percent']:.2f}% | {row['partition_mae']:.3f} | "
            f"{row['partition_wape_percent']:.2f}% | {row['partition_bias']:.3f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _aggregate_formal_reports(reports: Mapping[str, Sequence[Mapping]]) -> list[dict]:
    """聚合多种子指标；输入模型到报告序列，输出均值和样本标准差记录。"""

    rows = []
    for model_name, model_reports in reports.items():
        for level in ('group', 'partition_sum'):
            for metric in ('mae', 'wape_percent', 'r2', 'bias'):
                values = np.asarray([
                    report['test_metrics'][level]['overall'][metric]
                    for report in model_reports
                ], dtype=float)
                rows.append({
                    'model': model_name,
                    'level': level,
                    'metric': metric,
                    'seed_count': len(values),
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    'minimum': float(np.min(values)),
                    'maximum': float(np.max(values)),
                })
    return rows


def _aggregate_value(rows: Sequence[Mapping], model: str, level: str, metric: str) -> Mapping:
    """读取一条正式聚合指标；输入筛选键，输出唯一记录。"""

    return next(
        row for row in rows
        if row['model'] == model and row['level'] == level and row['metric'] == metric
    )


def write_e7_report(
    output_dir: Path,
    proposed_reports: Sequence[Mapping],
    gancp_reports: Sequence[Mapping],
    proposed_dirs: Sequence[Path],
    gancp_dirs: Sequence[Path],
    args,
) -> dict:
    """汇总 E7 多种子和配对统计；输入正式报告，输出最终 E7 报告。"""

    reports = {
        'proposed_full': list(proposed_reports),
        'gancp_calibrated': list(gancp_reports),
    }
    aggregate_rows = _aggregate_formal_reports(reports)
    write_csv(output_dir / 'e7_aggregate_metrics.csv', aggregate_rows)

    proposed_groups = [read_csv(path / 'test_group_predictions.csv') for path in proposed_dirs]
    gancp_groups = [read_csv(path / 'test_group_predictions.csv') for path in gancp_dirs]
    proposed_partitions = [aggregate_partition_rows(rows) for rows in proposed_groups]
    gancp_partitions = [aggregate_partition_rows(rows) for rows in gancp_groups]
    group_bootstrap = paired_multiseed_cluster_bootstrap(
        proposed_groups,
        gancp_groups,
        repetitions=args.bootstrap_repetitions,
        seed=args.pilot_seed,
    )
    partition_bootstrap = paired_multiseed_cluster_bootstrap(
        proposed_partitions,
        gancp_partitions,
        repetitions=args.bootstrap_repetitions,
        seed=args.pilot_seed + 1,
    )
    bootstrap = {'group': group_bootstrap, 'partition_sum': partition_bootstrap}
    write_json(output_dir / 'e7_bootstrap.json', bootstrap)

    proposed_group = _aggregate_value(aggregate_rows, 'proposed_full', 'group', 'mae')
    gancp_group = _aggregate_value(aggregate_rows, 'gancp_calibrated', 'group', 'mae')
    proposed_partition = _aggregate_value(
        aggregate_rows, 'proposed_full', 'partition_sum', 'mae'
    )
    gancp_partition = _aggregate_value(
        aggregate_rows, 'gancp_calibrated', 'partition_sum', 'mae'
    )
    proposed_wape = _aggregate_value(
        aggregate_rows, 'proposed_full', 'partition_sum', 'wape_percent'
    )
    gancp_wape = _aggregate_value(
        aggregate_rows, 'gancp_calibrated', 'partition_sum', 'wape_percent'
    )
    success = {
        'lower_mean_group_mae': proposed_group['mean'] < gancp_group['mean'],
        'lower_mean_partition_mae': proposed_partition['mean'] < gancp_partition['mean'],
        'lower_mean_partition_wape': proposed_wape['mean'] < gancp_wape['mean'],
        'partition_wape_below_4_percent': proposed_wape['mean'] < 4.0,
        'group_ci_upper_below_zero': group_bootstrap['ci95_upper'] < 0.0,
        'partition_ci_upper_below_zero': partition_bootstrap['ci95_upper'] < 0.0,
    }
    report = {
        'status': 'completed',
        'formal_seeds': list(args.formal_seeds),
        'aggregate_metrics': aggregate_rows,
        'bootstrap': bootstrap,
        'success_criteria': success,
    }
    write_json(output_dir / 'e7_report.json', report)
    lines = [
        '# E7 正式多种子比较',
        '',
        '| 模型 | 组 MAE | 分区 MAE | 分区 WAPE |',
        '|---|---:|---:|---:|',
        f"| Proposed | {proposed_group['mean']:.3f}±{proposed_group['std']:.3f} | "
        f"{proposed_partition['mean']:.3f}±{proposed_partition['std']:.3f} | "
        f"{proposed_wape['mean']:.2f}%±{proposed_wape['std']:.2f}% |",
        f"| 校准 GANCP | {gancp_group['mean']:.3f}±{gancp_group['std']:.3f} | "
        f"{gancp_partition['mean']:.3f}±{gancp_partition['std']:.3f} | "
        f"{gancp_wape['mean']:.2f}%±{gancp_wape['std']:.2f}% |",
        '',
        f"- 组级 MAE 差 95% CI：[{group_bootstrap['ci95_lower']:.4f}, "
        f"{group_bootstrap['ci95_upper']:.4f}]。",
        f"- 分区 MAE 差 95% CI：[{partition_bootstrap['ci95_lower']:.4f}, "
        f"{partition_bootstrap['ci95_upper']:.4f}]。",
    ]
    (output_dir / 'e7_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report


def main(argv=None) -> dict:
    """依次执行 E5、E6 和 E7；输入可选参数，输出总实验报告。"""

    args = build_parser().parse_args(argv)
    if args.quick:
        args.pilot_max_epochs = min(args.pilot_max_epochs, 2)
        args.formal_max_epochs = min(args.formal_max_epochs, 2)
        args.pilot_patience = 1
        args.formal_patience = 1
        args.formal_seeds = args.formal_seeds[:2]
        args.bootstrap_repetitions = min(args.bootstrap_repetitions, 100)
    torch.set_num_threads(max(1, args.torch_threads))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / 'run_state.json'
    start = time.perf_counter()
    write_json(state_path, {
        'status': 'preparing_data',
        'started_at': datetime.now().isoformat(timespec='seconds'),
    })

    training_manifest = load_dataset_manifest(args.history_dir)
    test_manifest = load_dataset_manifest(args.test_history_dir)
    verify_matching_label_protocols(training_manifest, test_manifest)
    primary_files = _discover_result_files(args.history_dir, args.customer_sizes)
    test_files = _discover_result_files(args.test_history_dir, args.customer_sizes)
    if not primary_files or not test_files:
        raise FileNotFoundError('训练或独立测试目录中没有匹配的多分区 NPZ。')

    graph, distance, distance_stats = prepare_manhattan_road_network(args.graph_path)
    feature_builder = GroupFeatureBuilder(graph, distance)
    primary_samples, primary_instances = load_historical_group_graphs(
        primary_files, feature_builder
    )
    raw_test_samples, raw_test_instances = load_historical_group_graphs(
        test_files, feature_builder
    )
    test_samples_all, test_instances = namespace_external_test_data(
        raw_test_samples, raw_test_instances
    )
    all_samples = [*primary_samples, *test_samples_all]
    all_instances = {**primary_instances, **test_instances}
    split = build_benchmark_split(
        primary_instances,
        test_instances,
        seed=args.pilot_seed,
        validation_fraction=args.validation_fraction,
        test_fraction=0.0,
    )
    if args.quick:
        split = limit_split_for_quick_run(split, all_instances)
    train_samples = [sample for sample in all_samples if sample.instance_id in split['train']]
    validation_samples = [
        sample for sample in all_samples if sample.instance_id in split['validation']
    ]
    test_samples = [sample for sample in all_samples if sample.instance_id in split['test']]
    counts = split_counts(split, all_instances, all_samples)

    total_report = {
        'status': 'running',
        'started_at': datetime.now().isoformat(timespec='seconds'),
        'data': {
            'history_dir': str(args.history_dir),
            'test_history_dir': str(args.test_history_dir),
            'graph_path': str(args.graph_path),
            'split_counts': counts,
            'training_manifest': training_manifest,
            'test_manifest': test_manifest,
            'distance_initialization': distance_stats,
        },
        'environment': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'torch': torch.__version__,
            'device': args.device,
        },
        'stages': {},
    }
    # E5 必须只依据验证集选择锚点；直接运行 E6/E7 时使用预先声明的道路锚点。
    selected_anchor_mode = 'nn_tour'
    anchor_selection_path = args.output_dir / 'e5_anchor_selection.json'

    if args.stage in ('all', 'e5'):
        reports = {}
        for name, configuration in E5_CONFIGURATIONS.items():
            reports[name] = run_residual_configuration(
                name,
                configuration,
                args.pilot_seed,
                train_samples,
                validation_samples,
                test_samples,
                all_instances,
                args.output_dir / 'e5_runs' / name / f'seed_{args.pilot_seed}',
                args,
                max_epochs=args.pilot_max_epochs,
                patience=args.pilot_patience,
            )
        rows = _summary_rows(reports)
        write_csv(args.output_dir / 'e5_anchor_metrics.csv', rows)
        _write_stage_summary(args.output_dir / 'e5_summary.md', 'E5 解析锚点实验', rows)
        selected_name = min(
            reports,
            key=lambda name: reports[name]['validation_metrics'][
                'partition_sum'
            ]['overall']['wape_percent'],
        )
        selected_anchor_mode = str(E5_CONFIGURATIONS[selected_name]['anchor_mode'])
        anchor_selection = {
            'selection_split': 'validation',
            'selection_metric': 'partition_sum_wape_percent',
            'selected_configuration': selected_name,
            'selected_anchor_mode': selected_anchor_mode,
            'validation_scores': {
                name: report['validation_metrics']['partition_sum']['overall'][
                    'wape_percent'
                ]
                for name, report in reports.items()
            },
        }
        write_json(anchor_selection_path, anchor_selection)
        total_report['stages']['e5'] = {
            'metrics': rows,
            'anchor_selection': anchor_selection,
        }
    elif anchor_selection_path.exists():
        selected_anchor_mode = str(
            read_json(anchor_selection_path)['selected_anchor_mode']
        )

    if args.stage in ('all', 'e6'):
        reports = {}
        selected_e6_configurations = {
            name: {**configuration, 'anchor_mode': selected_anchor_mode}
            for name, configuration in E6_CONFIGURATIONS.items()
        }
        for name, configuration in selected_e6_configurations.items():
            reports[name] = run_residual_configuration(
                name,
                configuration,
                args.pilot_seed,
                train_samples,
                validation_samples,
                test_samples,
                all_instances,
                args.output_dir / 'e6_runs' / name / f'seed_{args.pilot_seed}',
                args,
                max_epochs=args.pilot_max_epochs,
                patience=args.pilot_patience,
            )
        rows = _summary_rows(reports)
        write_csv(args.output_dir / 'e6_data_and_sum_metrics.csv', rows)
        _write_stage_summary(
            args.output_dir / 'e6_summary.md',
            'E6 多分区数据与分区一致损失实验',
            rows,
        )
        total_report['stages']['e6'] = rows

    if args.stage in ('all', 'e7'):
        formal_configuration = {
            **E6_CONFIGURATIONS['proposed_full'],
            'anchor_mode': selected_anchor_mode,
        }
        proposed_reports = []
        gancp_reports = []
        proposed_dirs = []
        gancp_dirs = []
        for seed in args.formal_seeds:
            proposed_dir = args.output_dir / 'formal_runs' / 'proposed_full' / f'seed_{seed}'
            gancp_dir = args.output_dir / 'formal_runs' / 'gancp_calibrated' / f'seed_{seed}'
            proposed_reports.append(run_residual_configuration(
                'proposed_full',
                formal_configuration,
                seed,
                train_samples,
                validation_samples,
                test_samples,
                all_instances,
                proposed_dir,
                args,
                max_epochs=args.formal_max_epochs,
                patience=args.formal_patience,
            ))
            gancp_reports.append(run_calibrated_gancp(
                seed,
                train_samples,
                validation_samples,
                test_samples,
                all_instances,
                gancp_dir,
                args,
                max_epochs=args.formal_max_epochs,
                patience=args.formal_patience,
            ))
            proposed_dirs.append(proposed_dir)
            gancp_dirs.append(gancp_dir)
        total_report['stages']['e7'] = write_e7_report(
            args.output_dir,
            proposed_reports,
            gancp_reports,
            proposed_dirs,
            gancp_dirs,
            args,
        )

    total_report.update({
        'status': 'completed',
        'completed_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_seconds': time.perf_counter() - start,
    })
    write_json(args.output_dir / 'experiment_report.json', total_report)
    write_json(state_path, {'status': 'completed', 'elapsed_seconds': total_report['elapsed_seconds']})
    return total_report


if __name__ == '__main__':
    main()
