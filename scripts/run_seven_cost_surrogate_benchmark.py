"""在共享数据划分上独立比较七种 MA-FSTSP 仓库组成本预测方法。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import scipy
import sklearn
import torch
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from problem import prepare_manhattan_road_network
from scripts.run_gancp_cost_surrogate_pilot import (
    DEFAULT_HISTORY_DIR,
    _discover_result_files,
    _write_json,
)
from scripts.run_seven_method_comparison import METHOD_METADATA, METHODS
from src.phase23_cost_surrogate import (
    GraphCostRegressor,
    GroupFeatureBuilder,
    GroupGraph,
    HistoricalInstance,
    load_historical_group_graphs,
    split_instance_ids,
    train_graph_cost_regressor,
)
from src.seven_method_surrogates import (
    DeepSetsCostRegressor,
    DelegationCostRegressor,
    DistrictingGCNCostRegressor,
    KrigingCostPredictor,
    SparseLinearCostPredictor,
    TorchCostPredictor,
    TrainedSurrogate,
    train_pairwise_ranking_model,
    train_torch_cost_model,
)


GROUP_SIZE_BINS = (
    ('1-10', 1, 10),
    ('11-25', 11, 25),
    ('26-50', 26, 50),
    ('51-100', 51, 100),
    ('101+', 101, math.inf),
)


def build_parser() -> argparse.ArgumentParser:
    """构造七方法成本预测基准参数；输入为空，输出命令行解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-dir', type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument('--test-history-dir', type=Path, default=None)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--customer-sizes', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--seed', type=int, default=261128)
    parser.add_argument('--validation-fraction', type=float, default=0.15)
    parser.add_argument('--test-fraction', type=float, default=0.15)
    parser.add_argument('--minimum-test-instances-per-size', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--max-epochs', type=int, default=160)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--kriging-initial-archive', type=int, default=120)
    parser.add_argument('--process-memory-limit-mb', type=int, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--quick', action='store_true')
    return parser


def peak_memory_mb() -> float | None:
    """读取当前进程峰值内存；输入为空，输出 MiB，仅记录而不实施内存限制。"""

    try:
        import resource

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == 'darwin':
            peak /= 1024.0
        return peak / 1024.0
    except (ImportError, AttributeError, ValueError):
        return None


def git_metadata() -> dict:
    """读取当前提交信息；输入为空，输出提交哈希与工作树状态，读取失败时保留空值。"""

    base = ['git', '-c', f'safe.directory={PROJECT_ROOT}']
    try:
        commit = subprocess.run(
            [*base, 'rev-parse', 'HEAD'],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            [*base, 'status', '--short'],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        return {'commit': commit, 'dirty': bool(status), 'changed_paths': status}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None, 'changed_paths': []}


def sha256_file(path: Path) -> str:
    """计算输入文件 SHA-256；输入路径，输出十六进制摘要。"""

    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_dataset_manifest(directory: Path | None) -> dict | None:
    """读取数据生成清单；输入可选目录，输出清单字典，不存在时返回空值。"""

    if directory is None:
        return None
    path = directory / 'dataset_manifest.json'
    if not path.exists():
        return None
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def verify_matching_label_protocols(
    training_manifest: dict | None,
    test_manifest: dict | None,
) -> None:
    """核对训练与测试标签协议；输入两份可选清单，协议均已知且不同时抛出错误。"""

    if training_manifest is None or test_manifest is None:
        return
    training_protocol = training_manifest.get('solver_protocol')
    test_protocol = test_manifest.get('solver_protocol')
    if training_protocol != test_protocol:
        raise ValueError('训练数据与外部测试数据的 Phase 2+3 求解协议不一致。')


def _stratified_train_validation_split(
    instances: Mapping[str, HistoricalInstance],
    seed: int,
    validation_fraction: float,
) -> dict[str, set[str]]:
    """按客户规模划分训练与验证实例；输入实例和比例，输出无泄漏身份集合。"""

    rng = random.Random(seed)
    # 一个源客户实例可以产生多个分区；切分时必须把这些分区作为同一簇处理。
    cluster_members: dict[str, list[str]] = {}
    cluster_sizes: dict[str, int] = {}
    for instance_id, instance in instances.items():
        source_id = instance.source_instance_id or instance_id
        cluster_members.setdefault(source_id, []).append(instance_id)
        cluster_sizes[source_id] = len(instance.cities)
    by_size: dict[int, list[str]] = {}
    for source_id, customer_size in cluster_sizes.items():
        by_size.setdefault(customer_size, []).append(source_id)
    split = {'train': set(), 'validation': set(), 'test': set()}
    for source_ids in by_size.values():
        shuffled = sorted(source_ids)
        rng.shuffle(shuffled)
        validation_count = max(1, round(len(shuffled) * validation_fraction))
        for source_id in shuffled[:validation_count]:
            split['validation'].update(cluster_members[source_id])
        for source_id in shuffled[validation_count:]:
            split['train'].update(cluster_members[source_id])
    return split


def namespace_external_test_data(
    samples: Sequence[GroupGraph],
    instances: Mapping[str, HistoricalInstance],
) -> tuple[list[GroupGraph], dict[str, HistoricalInstance]]:
    """为外部测试批次添加身份前缀；输入原样本，输出不会与训练历史冲突的数据。"""

    renamed_instances = {
        f'test::{instance_id}': replace(
            instance,
            instance_id=f'test::{instance_id}',
            source_instance_id=f'test::{instance.source_instance_id or instance_id}',
        )
        for instance_id, instance in instances.items()
    }
    renamed_samples = [
        replace(
            sample,
            instance_id=f'test::{sample.instance_id}',
            source_instance_id=f'test::{sample.source_instance_id or sample.instance_id}',
        )
        for sample in samples
    ]
    return renamed_samples, renamed_instances


def build_benchmark_split(
    primary_instances: Mapping[str, HistoricalInstance],
    external_test_instances: Mapping[str, HistoricalInstance] | None,
    *,
    seed: int,
    validation_fraction: float,
    test_fraction: float,
) -> dict[str, set[str]]:
    """建立完整实例级切分；输入历史与可选外部测试实例，输出三集合身份字典。"""

    if external_test_instances is None:
        return split_instance_ids(
            primary_instances,
            seed=seed,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
        )
    split = _stratified_train_validation_split(
        primary_instances,
        seed,
        validation_fraction,
    )
    split['test'] = set(external_test_instances)
    return split


def limit_split_for_quick_run(
    split: Mapping[str, set[str]],
    instances: Mapping[str, HistoricalInstance],
) -> dict[str, set[str]]:
    """缩小冒烟测试身份集合；输入正式切分，输出每规模少量确定性实例。"""

    limits = {'train': 3, 'validation': 1, 'test': 1}
    limited: dict[str, set[str]] = {name: set() for name in limits}
    for split_name, per_size_limit in limits.items():
        by_size: dict[int, list[str]] = {}
        for instance_id in split[split_name]:
            by_size.setdefault(len(instances[instance_id].cities), []).append(instance_id)
        for instance_ids in by_size.values():
            limited[split_name].update(sorted(instance_ids)[:per_size_limit])
    return limited


def split_counts(
    split: Mapping[str, set[str]],
    instances: Mapping[str, HistoricalInstance],
    samples: Sequence[GroupGraph],
) -> dict:
    """统计各切分实例与仓库组数量；输入身份集合和样本，输出按规模明细。"""

    report = {}
    for split_name, instance_ids in split.items():
        by_size = {}
        for customer_size in sorted({len(instances[item].cities) for item in instance_ids}):
            ids = {item for item in instance_ids if len(instances[item].cities) == customer_size}
            by_size[str(customer_size)] = {
                'instance_count': len(ids),
                'source_instance_count': len({
                    instances[item].source_instance_id or item for item in ids
                }),
                'group_sample_count': sum(sample.instance_id in ids for sample in samples),
            }
        report[split_name] = {
            'instance_count': len(instance_ids),
            'source_instance_count': len({
                instances[item].source_instance_id or item for item in instance_ids
            }),
            'group_sample_count': sum(sample.instance_id in instance_ids for sample in samples),
            'by_customer_size': by_size,
        }
    return report


def regression_metrics(actual_values: Sequence[float], predicted_values: Sequence[float]) -> dict:
    """计算统一绝对成本指标；输入真实值和预测值，输出误差、拟合与排序统计。"""

    actual = np.asarray(actual_values, dtype=float)
    predicted = np.asarray(predicted_values, dtype=float)
    errors = predicted - actual
    denominator = float(np.sum((actual - actual.mean()) ** 2)) if len(actual) else 0.0
    spearman = None
    if len(actual) > 1 and np.ptp(actual) > 0 and np.ptp(predicted) > 0:
        value = float(spearmanr(actual, predicted).statistic)
        spearman = value if np.isfinite(value) else None
    return {
        'count': int(len(actual)),
        'mae': float(np.mean(np.abs(errors))) if len(actual) else None,
        'rmse': float(np.sqrt(np.mean(errors ** 2))) if len(actual) else None,
        'mape_percent': (
            float(np.mean(np.abs(errors) / np.maximum(np.abs(actual), 1e-9)) * 100.0)
            if len(actual) else None
        ),
        'wape_percent': (
            float(np.sum(np.abs(errors)) / max(np.sum(np.abs(actual)), 1e-9) * 100.0)
            if len(actual) else None
        ),
        'r2': 1.0 - float(np.sum(errors ** 2)) / denominator if denominator > 0 else None,
        'spearman': spearman,
        'bias': float(np.mean(errors)) if len(actual) else None,
    }


def group_prediction_rows(
    samples: Sequence[GroupGraph],
    predictions: Sequence[float],
    instances: Mapping[str, HistoricalInstance],
) -> list[dict]:
    """构造仓库组预测明细；输入测试样本和预测，输出可写入 CSV 的逐组记录。"""

    rows = []
    for sample, predicted in zip(samples, predictions):
        actual = float(sample.target_cost)
        rows.append({
            'instance_id': sample.instance_id,
            'source_instance_id': sample.source_instance_id or sample.instance_id,
            'partition_name': sample.partition_name,
            'customer_size': len(instances[sample.instance_id].cities),
            'depot_index': sample.depot_index,
            'depot_node': sample.depot_node,
            'group_customer_count': len(sample.customer_nodes),
            'actual_cost': actual,
            'predicted_cost': float(predicted),
            'error': float(predicted - actual),
            'absolute_error': float(abs(predicted - actual)),
        })
    return rows


def aggregate_partition_rows(group_rows: Sequence[dict]) -> list[dict]:
    """按完整实例求和仓库组成本；输入逐组记录，输出逐分区真实值与预测值。"""

    aggregates: dict[str, dict] = {}
    for row in group_rows:
        record = aggregates.setdefault(row['instance_id'], {
            'instance_id': row['instance_id'],
            'source_instance_id': row.get('source_instance_id', row['instance_id']),
            'partition_name': row.get('partition_name', 'mst'),
            'customer_size': row['customer_size'],
            'nonempty_group_count': 0,
            'actual_cost': 0.0,
            'predicted_cost': 0.0,
        })
        record['nonempty_group_count'] += 1
        record['actual_cost'] += row['actual_cost']
        record['predicted_cost'] += row['predicted_cost']
    rows = []
    for instance_id in sorted(aggregates):
        record = aggregates[instance_id]
        record['error'] = record['predicted_cost'] - record['actual_cost']
        record['absolute_error'] = abs(record['error'])
        rows.append(record)
    return rows


def _within_instance_spearman(group_rows: Sequence[dict]) -> dict:
    """计算同一分区内仓库组排序；输入逐组记录，输出有效实例数和平均相关系数。"""

    grouped: dict[str, list[dict]] = {}
    for row in group_rows:
        grouped.setdefault(row['instance_id'], []).append(row)
    values = []
    for rows in grouped.values():
        actual = np.asarray([row['actual_cost'] for row in rows], dtype=float)
        predicted = np.asarray([row['predicted_cost'] for row in rows], dtype=float)
        if len(rows) < 2 or np.ptp(actual) <= 0 or np.ptp(predicted) <= 0:
            continue
        value = float(spearmanr(actual, predicted).statistic)
        if np.isfinite(value):
            values.append(value)
    return {
        'valid_instance_count': len(values),
        'mean_spearman': float(np.mean(values)) if values else None,
    }


def evaluate_prediction_rows(group_rows: Sequence[dict], partition_rows: Sequence[dict]) -> dict:
    """汇总组级与分区级指标；输入两类明细，输出总体和分层评价字典。"""

    def metrics(rows: Sequence[dict]) -> dict:
        return regression_metrics(
            [row['actual_cost'] for row in rows],
            [row['predicted_cost'] for row in rows],
        )

    customer_sizes = sorted({int(row['customer_size']) for row in group_rows})
    group_by_size = {
        str(size): metrics([row for row in group_rows if row['customer_size'] == size])
        for size in customer_sizes
    }
    partition_by_size = {
        str(size): metrics([row for row in partition_rows if row['customer_size'] == size])
        for size in customer_sizes
    }
    group_by_bin = {}
    for label, lower, upper in GROUP_SIZE_BINS:
        rows = [
            row for row in group_rows
            if lower <= row['group_customer_count'] <= upper
        ]
        if rows:
            group_by_bin[label] = metrics(rows)
    partition_names = sorted({
        str(row.get('partition_name', 'mst')) for row in partition_rows
    })
    group_by_partition = {
        name: metrics([
            row for row in group_rows if str(row.get('partition_name', 'mst')) == name
        ])
        for name in partition_names
    }
    partition_by_name = {
        name: metrics([
            row for row in partition_rows
            if str(row.get('partition_name', 'mst')) == name
        ])
        for name in partition_names
    }
    return {
        'group': {
            'overall': metrics(group_rows),
            'by_customer_size': group_by_size,
            'by_group_customer_count': group_by_bin,
            'by_partition_name': group_by_partition,
            'within_instance_spearman': _within_instance_spearman(group_rows),
        },
        'partition_sum': {
            'overall': metrics(partition_rows),
            'by_customer_size': partition_by_size,
            'by_partition_name': partition_by_name,
        },
    }


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    """写出 UTF-8 CSV；输入路径和同构记录，输出可直接复制分析的表格文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_method(method: str, train_samples, validation_samples, args) -> TrainedSurrogate:
    """按论文核心机制训练一个绝对成本代理；输入共享数据，输出统一预测器与训练记录。"""

    start = time.perf_counter()
    diagnostics = {}
    if method == 'learn_to_formulate':
        predictor = SparseLinearCostPredictor(seed=args.seed).fit(train_samples)
        diagnostics = predictor.diagnostics()
        training = {'train_sample_count': len(train_samples)}
    elif method == 'neo_lrp':
        model, training = train_torch_cost_model(
            DeepSetsCostRegressor(hidden_dim=64), train_samples, validation_samples,
            batch_size=args.batch_size, learning_rate=args.learning_rate,
            max_epochs=args.max_epochs, patience=args.patience,
            seed=args.seed, device=args.device,
        )
        predictor = TorchCostPredictor(model, batch_size=args.batch_size, device=args.device)
    elif method == 'sablea':
        rng = np.random.default_rng(args.seed)
        archive_size = min(args.kriging_initial_archive, len(train_samples))
        selected = np.sort(rng.choice(len(train_samples), size=archive_size, replace=False))
        predictor = KrigingCostPredictor(seed=args.seed).fit(
            [train_samples[int(index)] for index in selected]
        )
        diagnostics = predictor.diagnostics()
        training = {
            'available_training_samples': len(train_samples),
            'archive_size': archive_size,
        }
    elif method == 'districting_routing':
        model, training = train_torch_cost_model(
            DistrictingGCNCostRegressor(hidden_dim=64, layers=2),
            train_samples, validation_samples,
            batch_size=args.batch_size, learning_rate=args.learning_rate,
            max_epochs=args.max_epochs, patience=args.patience,
            seed=args.seed, device=args.device,
        )
        predictor = TorchCostPredictor(model, batch_size=args.batch_size, device=args.device)
    elif method == 'gancp':
        model, training = train_graph_cost_regressor(
            train_samples, validation_samples, hidden_dim=64, message_layers=2,
            batch_size=args.batch_size, learning_rate=args.learning_rate,
            max_epochs=args.max_epochs, patience=args.patience,
            seed=args.seed, device=args.device,
        )
        predictor = TorchCostPredictor(model, batch_size=args.batch_size, device=args.device)
    elif method == 'decision_focused_ltr':
        model, training = train_pairwise_ranking_model(
            train_samples, validation_samples, hidden_dim=64, message_layers=2,
            learning_rate=min(args.learning_rate, 5e-4),
            max_epochs=args.max_epochs, patience=args.patience,
            seed=args.seed, device=args.device,
        )
        predictor = TorchCostPredictor(model, batch_size=args.batch_size, device=args.device)
    elif method == 'learning_to_delegate':
        model, training = train_torch_cost_model(
            DelegationCostRegressor(hidden_dim=64), train_samples, validation_samples,
            batch_size=args.batch_size, learning_rate=args.learning_rate,
            max_epochs=args.max_epochs, patience=args.patience,
            seed=args.seed, device=args.device,
        )
        predictor = TorchCostPredictor(model, batch_size=args.batch_size, device=args.device)
    else:
        raise ValueError(f'未知方法：{method}')

    training = dict(training)
    training['elapsed_seconds'] = time.perf_counter() - start
    return TrainedSurrogate(method, predictor, training, diagnostics)


def save_predictor(method_dir: Path, trained: TrainedSurrogate) -> str:
    """保存代理检查点；输入方法目录和训练结果，输出相对检查点文件名。"""

    if isinstance(trained.predictor, TorchCostPredictor):
        path = method_dir / 'surrogate.pt'
        torch.save({
            'method': trained.method,
            'model_class': type(trained.predictor.model).__name__,
            'state_dict': trained.predictor.model.state_dict(),
            'training': trained.training,
        }, path)
    else:
        path = method_dir / 'surrogate.joblib'
        joblib.dump(trained.predictor, path)
    return path.name


def format_number(value, digits: int = 4) -> str:
    """把可空指标格式化为 Markdown；输入数值，输出固定精度文本。"""

    return '—' if value is None else f'{float(value):.{digits}f}'


def write_summary(path: Path, report: dict) -> None:
    """写出人类可读汇总；输入总报告，输出包含七方法核心指标的 Markdown。"""

    lines = [
        '# 七种成本代理统一预测基准结果',
        '',
        f"- 状态：{report['status']}",
        f"- 路网：{report['data']['graph_path']}",
        f"- 测试来源：{report['data']['test_mode']}",
        '- 预测单元：单个仓库及其客户组；完整分区成本为非空仓库组预测之和。',
        f"- 进程内存上限：{report['training_configuration']['memory_limit_mb']} MB。",
        '',
        '| 方法 | 组级 MAE | 组级 R² | 组级 Spearman | 分区和 MAE | 分区和 WAPE | 训练秒数 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for method in report['requested_methods']:
        result = report['methods'].get(method)
        if not result:
            continue
        group = result['metrics']['group']['overall']
        partition = result['metrics']['partition_sum']['overall']
        lines.append(
            f"| {method} | {format_number(group['mae'])} | {format_number(group['r2'])} | "
            f"{format_number(group['spearman'])} | {format_number(partition['mae'])} | "
            f"{format_number(partition['wape_percent'])}% | "
            f"{format_number(result['training']['elapsed_seconds'], 1)} |"
        )
    if report['data']['single_partition_per_instance']:
        boundary_text = (
            '当前数据每个源客户实例只包含一个分区，因此本报告主要比较普通成本预测可靠性。'
        )
    else:
        boundary_text = (
            '当前数据包含同一源客户实例的多种分区，可同时检验跨分区绝对成本预测；'
            '源实例级切分保证这些分区不会跨训练、验证和测试集合。'
        )
    lines.extend([
        '',
        '## 结论边界',
        '',
        boundary_text,
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None) -> dict:
    """运行七方法统一成本预测基准；输入可选参数序列，输出并落盘完整实验报告。"""

    args = build_parser().parse_args(argv)
    if args.quick:
        args.max_epochs = min(args.max_epochs, 2)
        args.patience = 1
        args.kriging_initial_archive = min(args.kriging_initial_archive, 20)
        args.minimum_test_instances_per_size = 1
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = args.output_dir or (RESULTS_DIR / 'seven_cost_surrogate_benchmark' / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / 'experiment_report.json'
    state_path = output_dir / 'run_state.json'
    start_time = time.perf_counter()

    primary_files = _discover_result_files(args.history_dir, args.customer_sizes)
    if not primary_files:
        raise FileNotFoundError(f'未找到训练历史 NPZ：{args.history_dir}')
    test_files = None
    if args.test_history_dir is not None:
        test_files = _discover_result_files(args.test_history_dir, args.customer_sizes)
        if not test_files:
            raise FileNotFoundError(f'未找到外部测试 NPZ：{args.test_history_dir}')
    training_manifest = load_dataset_manifest(args.history_dir)
    test_manifest = load_dataset_manifest(args.test_history_dir)
    verify_matching_label_protocols(training_manifest, test_manifest)

    _write_json(state_path, {
        'status': 'preparing_road_network',
        'started_at': datetime.now().isoformat(timespec='seconds'),
        'output_dir': str(output_dir),
        'peak_memory_mb': peak_memory_mb(),
    })
    graph, distance, distance_stats = prepare_manhattan_road_network(args.graph_path)
    feature_builder = GroupFeatureBuilder(graph, distance)
    primary_samples, primary_instances = load_historical_group_graphs(
        primary_files, feature_builder
    )

    external_samples = []
    external_instances = None
    if test_files is not None:
        raw_samples, raw_instances = load_historical_group_graphs(test_files, feature_builder)
        external_samples, external_instances = namespace_external_test_data(
            raw_samples, raw_instances
        )
    all_samples = [*primary_samples, *external_samples]
    all_instances = dict(primary_instances)
    if external_instances is not None:
        all_instances.update(external_instances)

    split = build_benchmark_split(
        primary_instances,
        external_instances,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
    )
    if args.quick:
        split = limit_split_for_quick_run(split, all_instances)
    counts = split_counts(split, all_instances, all_samples)
    for customer_size in args.customer_sizes:
        size_ids = {
            instance_id for instance_id in split['test']
            if len(all_instances[instance_id].cities) == customer_size
        }
        count = len({
            all_instances[instance_id].source_instance_id or instance_id
            for instance_id in size_ids
        })
        if count < args.minimum_test_instances_per_size:
            raise ValueError(
                f'{customer_size} 客户测试实例只有 {count} 个，低于要求的 '
                f'{args.minimum_test_instances_per_size} 个。'
            )

    train_samples = [sample for sample in all_samples if sample.instance_id in split['train']]
    validation_samples = [
        sample for sample in all_samples if sample.instance_id in split['validation']
    ]
    test_samples = [sample for sample in all_samples if sample.instance_id in split['test']]
    input_files = [*primary_files, *(test_files or [])]
    report = {
        'status': 'running',
        'started_at': datetime.now().isoformat(timespec='seconds'),
        'requested_methods': list(args.methods),
        'methods': {},
        'data': {
            'graph_path': str(args.graph_path),
            'history_dir': str(args.history_dir),
            'test_history_dir': None if args.test_history_dir is None else str(args.test_history_dir),
            'test_mode': 'external_heldout_batch' if test_files is not None else 'internal_split',
            'customer_sizes': list(args.customer_sizes),
            'split_seed': args.seed,
            'split_counts': counts,
            'single_partition_per_instance': all(
                len({
                    instance.partition_name
                    for instance in all_instances.values()
                    if (instance.source_instance_id or instance.instance_id) == source_id
                }) == 1
                for source_id in {
                    instance.source_instance_id or instance.instance_id
                    for instance in all_instances.values()
                }
            ),
            'input_files': [
                {'path': str(path), 'sha256': sha256_file(path)} for path in input_files
            ],
            'distance_initialization': distance_stats,
            'training_dataset_manifest': training_manifest,
            'test_dataset_manifest': test_manifest,
        },
        'training_configuration': {
            'device': args.device,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'max_epochs': args.max_epochs,
            'patience': args.patience,
            'kriging_initial_archive': args.kriging_initial_archive,
            'memory_limit_mb': args.process_memory_limit_mb,
        },
        'environment': {
            'python': platform.python_version(),
            'python_executable': sys.executable,
            'platform': platform.platform(),
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'scikit_learn': sklearn.__version__,
            'torch': torch.__version__,
            'torch_cuda_available': torch.cuda.is_available(),
            'git': git_metadata(),
        },
        'peak_memory_mb': peak_memory_mb(),
    }

    for method in args.methods:
        method_dir = output_dir / 'methods' / method
        method_dir.mkdir(parents=True, exist_ok=True)
        method_report_path = method_dir / 'method_report.json'
        if args.resume and method_report_path.exists():
            with method_report_path.open('r', encoding='utf-8') as handle:
                report['methods'][method] = json.load(handle)
            print(f'[跳过] 已完成成本代理：{method}', flush=True)
            continue

        _write_json(state_path, {
            'status': 'training',
            'current_method': method,
            'completed_methods': list(report['methods']),
            'peak_memory_mb': peak_memory_mb(),
        })
        print(f'[训练] 开始成本代理：{method}', flush=True)
        trained = train_method(method, train_samples, validation_samples, args)
        checkpoint = save_predictor(method_dir, trained)
        predictions = np.asarray(trained.predictor.predict(test_samples), dtype=float)
        group_rows = group_prediction_rows(test_samples, predictions, all_instances)
        partition_rows = aggregate_partition_rows(group_rows)
        write_csv(method_dir / 'group_predictions.csv', group_rows)
        write_csv(method_dir / 'partition_predictions.csv', partition_rows)
        method_report = {
            'method': method,
            'metadata': METHOD_METADATA[method],
            'checkpoint': checkpoint,
            'training': trained.training,
            'diagnostics': trained.diagnostics,
            'metrics': evaluate_prediction_rows(group_rows, partition_rows),
            'peak_memory_mb': peak_memory_mb(),
        }
        _write_json(method_report_path, method_report)
        report['methods'][method] = method_report
        report['peak_memory_mb'] = peak_memory_mb()
        _write_json(report_path, report)
        print(
            f"[完成] {method}，组级 MAE="
            f"{method_report['metrics']['group']['overall']['mae']:.6f}，"
            f"训练用时={trained.training['elapsed_seconds']:.1f}s",
            flush=True,
        )

    report.update({
        'status': 'completed',
        'completed_at': datetime.now().isoformat(timespec='seconds'),
        'elapsed_seconds': time.perf_counter() - start_time,
        'peak_memory_mb': peak_memory_mb(),
    })
    _write_json(report_path, report)
    write_summary(output_dir / 'summary.md', report)
    _write_json(state_path, {
        'status': 'completed',
        'completed_methods': list(report['methods']),
        'experiment_report': str(report_path),
        'summary': str(output_dir / 'summary.md'),
        'peak_memory_mb': peak_memory_mb(),
    })
    return report


if __name__ == '__main__':
    main()
