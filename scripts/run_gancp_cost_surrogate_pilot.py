"""
运行 Manhattan 1K 上的 GANCP 式 Phase 2+3 成本代理实验。

实验先从历史精确结果构造实例隔离的组级图数据，训练成本代理，再在测试实例上
执行代理驱动的客户分区搜索，最后调用原始 Phase 2+3 真实复核 Top-K 候选。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from problem import prepare_manhattan_road_network
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.gancp_partition_search import (
    Phase23Oracle,
    SurrogatePartitionEvaluator,
    run_gancp_partition_search,
    validate_top_candidates,
)
from src.phase23_cost_surrogate import (
    GroupFeatureBuilder,
    load_historical_group_graphs,
    predict_group_costs,
    regression_metrics,
    save_surrogate_checkpoint,
    split_instance_ids,
    train_graph_cost_regressor,
)


DEFAULT_HISTORY_DIR = (
    RESULTS_DIR
    / '服务器运行结果下载'
    / '260826_55k_master_results'
    / 'manhattan'
    / 'data'
)


def _jsonable(value):
    """
    把 NumPy 标量、数组和路径递归转换为标准 JSON 数据。

    输入：任意实验结果对象。
    输出：可由 `json.dump` 直接编码的对象。
    逻辑：只转换运行结果中会出现的少量科学计算类型。
    """

    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload):
    """
    原子语义地写出 UTF-8 JSON 实验结果。

    输入：目标路径和结果对象。
    输出：无返回值，创建父目录并覆盖目标文件。
    逻辑：统一缩进和中文编码，便于长实验中间状态直接检查。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    # 先完整写入同目录临时文件，再替换目标，避免监测端读到半个 JSON。
    temporary_path = path.with_name(f'.{path.name}.tmp')
    with temporary_path.open('w', encoding='utf-8') as handle:
        json.dump(_jsonable(payload), handle, ensure_ascii=False, indent=2, allow_nan=False)
    temporary_path.replace(path)


def _discover_result_files(history_dir: Path, customer_sizes: Sequence[int]) -> list[Path]:
    """
    发现指定客户规模的 Manhattan 1K 历史真值文件。

    输入：历史结果目录和客户规模序列。
    输出：按路径排序且去重的 NPZ 文件列表。
    逻辑：文件名必须以 `manhattan_1k-规模.npz` 结尾，避免混入 55K 或剪枝实验。
    """

    files = []
    for customer_size in customer_sizes:
        files.extend(history_dir.glob(f'*-manhattan_1k-{customer_size}.npz'))
    return sorted(set(files))


def _select_search_instance(instances, test_ids, customer_count: int, explicit_id: str | None):
    """
    从严格测试集合中选择一个 GANCP 搜索实例。

    输入：实例字典、测试身份、目标客户数和可选显式身份。
    输出：对应的 `HistoricalInstance`。
    逻辑：显式身份仍必须位于测试集；未指定时选择排序后的第一个匹配实例。
    """

    if explicit_id is not None:
        if explicit_id not in test_ids:
            raise ValueError(f'搜索实例不在测试集合中：{explicit_id}')
        return instances[explicit_id]
    candidates = [
        instances[instance_id]
        for instance_id in sorted(test_ids)
        if len(instances[instance_id].cities) == customer_count
    ]
    if not candidates:
        raise ValueError(f'测试集合中没有 {customer_count} 客户实例')
    return candidates[0]


def _build_partition_evaluator(model, feature_builder, instance, args):
    """
    根据命令行配置构造代理分区评价器。

    输入：成本代理、特征构造器、搜索实例和已解析参数。
    输出：携带批量、设备及可达性信任域配置的 `SurrogatePartitionEvaluator`。
    逻辑：集中维护搜索专属参数，避免误传给普通测试集预测接口。
    """

    return SurrogatePartitionEvaluator(
        model,
        feature_builder,
        instance,
        batch_size=max(args.batch_size, 32),
        device=args.device,
        max_access_ratio=args.max_access_ratio,
    )


def build_parser() -> argparse.ArgumentParser:
    """
    构造命令行参数解析器。

    输入：无。
    输出：覆盖数据、训练、搜索和真实复核配置的 `ArgumentParser`。
    逻辑：默认规模用于夜间最小可行实验，所有关键预算均可从命令行缩小做冒烟测试。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-dir', type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--customer-sizes', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--search-customer-count', type=int, default=50)
    parser.add_argument('--search-instance-id', default=None)
    parser.add_argument('--seed', type=int, default=261123)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--message-layers', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--max-epochs', type=int, default=180)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--population-size', type=int, default=40)
    parser.add_argument('--generations', type=int, default=25)
    parser.add_argument('--mutation-rate', type=float, default=0.05)
    parser.add_argument('--diversity-weight', type=float, default=0.05)
    parser.add_argument('--max-access-ratio', type=float, default=None)
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--set-tsp-time-limit', type=float, default=120.0)
    parser.add_argument('--train-only', action='store_true')
    return parser


def main(argv=None) -> dict:
    """
    执行完整的成本代理训练、GANCP 搜索和 Top-K 真实复核。

    输入：可选命令行参数序列。
    输出：完整实验报告字典，同时写出检查点、阶段状态和最终 JSON。
    逻辑：严格按实例划分数据；训练完成后才选择测试搜索实例，确保仓库组不泄漏到训练集。
    """

    args = build_parser().parse_args(argv)
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = args.output_dir or (RESULTS_DIR / 'gancp_cost_surrogate_pilot' / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / 'run_state.json'
    report_path = output_dir / 'experiment_report.json'
    checkpoint_path = output_dir / 'graph_cost_surrogate.pt'
    start_time = time.perf_counter()

    result_files = _discover_result_files(args.history_dir, args.customer_sizes)
    if not result_files:
        raise FileNotFoundError(f'未找到 Manhattan 1K 历史结果：{args.history_dir}')
    _write_json(state_path, {
        'status': 'preparing_road_network',
        'started_at': timestamp,
        'result_files': result_files,
    })

    graph, distance, distance_stats = prepare_manhattan_road_network(
        args.graph_path,
        show_distance_progress=False,
    )
    base_builder = GroupFeatureBuilder(graph, distance)
    samples, instances = load_historical_group_graphs(result_files, base_builder)
    split = split_instance_ids(instances, seed=args.seed)
    train_samples = [sample for sample in samples if sample.instance_id in split['train']]
    validation_samples = [sample for sample in samples if sample.instance_id in split['validation']]
    test_samples = [sample for sample in samples if sample.instance_id in split['test']]

    _write_json(state_path, {
        'status': 'training_surrogate',
        'sample_count': len(samples),
        'instance_count': len(instances),
        'split_instance_counts': {key: len(value) for key, value in split.items()},
    })
    model, training_report = train_graph_cost_regressor(
        train_samples,
        validation_samples,
        hidden_dim=args.hidden_dim,
        message_layers=args.message_layers,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
    )
    # 训练完成立即保存检查点，避免后续评价或搜索失败时丢失已训练模型。
    save_surrogate_checkpoint(checkpoint_path, model, training_report, split)
    _write_json(state_path, {
        'status': 'evaluating_surrogate',
        'test_group_count': len(test_samples),
        'checkpoint': checkpoint_path,
    })
    test_predictions = predict_group_costs(
        model,
        test_samples,
        batch_size=max(args.batch_size, 32),
        device=args.device,
    )
    test_metrics = regression_metrics(test_samples, test_predictions)

    report = {
        'objective': 'final_delivery_cost_only',
        'generalization_scope': 'same_manhattan_1k_road_network_new_instances',
        'configuration': vars(args),
        'data': {
            'result_files': result_files,
            'group_sample_count': len(samples),
            'instance_count': len(instances),
            'split_instance_counts': {key: len(value) for key, value in split.items()},
            'split_group_counts': {
                'train': len(train_samples),
                'validation': len(validation_samples),
                'test': len(test_samples),
            },
            'distance_initialization': distance_stats,
        },
        'training': training_report,
        'test_metrics': test_metrics,
        'checkpoint': checkpoint_path,
    }
    if args.train_only:
        report['status'] = 'train_only_complete'
        report['elapsed_seconds'] = time.perf_counter() - start_time
        _write_json(report_path, report)
        _write_json(state_path, {'status': 'complete', 'report': report_path})
        return report

    search_instance = _select_search_instance(
        instances,
        split['test'],
        args.search_customer_count,
        args.search_instance_id,
    )
    _write_json(state_path, {
        'status': 'surrogate_partition_search',
        'search_instance_id': search_instance.instance_id,
        'customer_count': len(search_instance.cities),
    })
    evaluator = _build_partition_evaluator(
        model,
        base_builder,
        search_instance,
        args,
    )
    candidates, search_history = run_gancp_partition_search(
        evaluator,
        search_instance.baseline_assignment,
        population_size=args.population_size,
        generations=args.generations,
        mutation_rate=args.mutation_rate,
        diversity_weight=args.diversity_weight,
        seed=args.seed,
    )

    MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = args.set_tsp_time_limit
    true_model = MultiAgentFlyingSidekickTSP(
        graph,
        list(search_instance.depots),
        list(search_instance.cities),
        distance,
        search_instance.drone_count,
        limit=search_instance.drone_limit,
        speed=search_instance.drone_speed,
        theta=search_instance.theta,
    )
    oracle = Phase23Oracle(true_model)
    _write_json(state_path, {
        'status': 'exact_top_k_validation',
        'search_instance_id': search_instance.instance_id,
        'top_k': args.top_k,
        'candidate_count': len(candidates),
    })
    exact_validation = validate_top_candidates(
        candidates,
        search_instance.baseline_assignment,
        oracle,
        top_k=args.top_k,
    )

    report.update({
        'status': 'complete',
        'search': {
            'instance_id': search_instance.instance_id,
            'customer_count': len(search_instance.cities),
            'historical_baseline_cost': search_instance.baseline_cost,
            'candidate_count': len(candidates),
            'max_access_ratio': args.max_access_ratio,
            'history': search_history,
        },
        'exact_validation': exact_validation,
        'elapsed_seconds': time.perf_counter() - start_time,
    })
    _write_json(report_path, report)
    _write_json(state_path, {'status': 'complete', 'report': report_path})
    return report


if __name__ == '__main__':
    main()
