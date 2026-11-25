"""审计 150 客户大仓库组在不同 CP-SAT 时限与线程配置下的可重复性。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from problem import prepare_manhattan_road_network
from scripts.run_gancp_cost_surrogate_pilot import DEFAULT_HISTORY_DIR, _discover_result_files, _write_json
from scripts.run_seven_method_comparison import _build_oracle, _environment_report
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.phase23_cost_surrogate import GroupFeatureBuilder, load_historical_group_graphs, split_instance_ids


DEFAULT_INSTANCE_IDS = [
    '20260825-112859-manhattan_1k-150__0000',
    '20260825-112859-manhattan_1k-150__0003',
    '20260825-112859-manhattan_1k-150__0007',
]


def build_parser() -> argparse.ArgumentParser:
    """构造稳定性审计命令行参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-dir', type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--instance-ids', nargs='+', default=list(DEFAULT_INSTANCE_IDS))
    parser.add_argument('--customer-sizes', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--time-limits', type=float, nargs='+', default=[120.0, 300.0, 600.0])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=261123)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--quick', action='store_true')
    return parser


def build_audit_configurations(time_limits: list[float]) -> list[dict]:
    """构造当前自动并行基准与固定单线程时限矩阵。

    输入：需要审计的时限列表。
    输出：配置名称、秒数和 CP-SAT 线程数列表。
    逻辑：自动并行只在最短时限运行，单线程依次覆盖全部时限，控制总计算量。
    """

    configurations = [{
        'name': f'auto_workers_{time_limits[0]:g}s',
        'time_limit_seconds': float(time_limits[0]),
        'num_search_workers': 0,
    }]
    configurations.extend({
        'name': f'single_worker_{time_limit:g}s',
        'time_limit_seconds': float(time_limit),
        'num_search_workers': 1,
    } for time_limit in time_limits)
    return configurations


def select_largest_baseline_group(instance) -> tuple[int, tuple[int, ...]]:
    """返回历史基线中客户数最多的仓库下标及客户下标。

    输入：包含客户和基线分区的历史实例。
    输出：仓库下标与按客户序列定义的下标元组。
    逻辑：大仓库组最容易触发 Set-TSP 时限，最适合暴露重复求解波动。
    """

    assignment = np.asarray(instance.baseline_assignment, dtype=np.int64)
    depot_count = len(instance.depots)
    counts = np.bincount(assignment, minlength=depot_count)
    depot_index = int(np.argmax(counts))
    customer_indices = tuple(int(index) for index in np.flatnonzero(assignment == depot_index))
    return depot_index, customer_indices


def summarize_trials(trials: list[dict]) -> list[dict]:
    """按实例和配置汇总成功率、成本波动、gap 与访问顺序一致性。"""

    summaries = []
    keys = sorted({(trial['instance_id'], trial['configuration']) for trial in trials})
    for instance_id, configuration in keys:
        group = [
            trial for trial in trials
            if trial['instance_id'] == instance_id and trial['configuration'] == configuration
        ]
        successful = [trial for trial in group if trial['success']]
        costs = [float(trial['group_cost']) for trial in successful]
        gaps = [
            float(trial['set_tsp_diagnostics']['relative_gap'])
            for trial in successful
            if trial.get('set_tsp_diagnostics', {}).get('relative_gap') is not None
        ]
        route_signatures = {
            tuple(trial['visit_route']) for trial in successful
        }
        mean_cost = float(np.mean(costs)) if costs else None
        std_cost = float(np.std(costs)) if costs else None
        coefficient_of_variation = None
        if costs and abs(mean_cost) > 1e-9:
            coefficient_of_variation = std_cost / abs(mean_cost)
        summaries.append({
            'instance_id': instance_id,
            'configuration': configuration,
            'trial_count': len(group),
            'successful_trial_count': len(successful),
            'success_rate': len(successful) / max(len(group), 1),
            'mean_group_cost': mean_cost,
            'min_group_cost': min(costs) if costs else None,
            'max_group_cost': max(costs) if costs else None,
            'cost_range': max(costs) - min(costs) if costs else None,
            'cost_coefficient_of_variation': coefficient_of_variation,
            'mean_relative_gap': float(np.mean(gaps)) if gaps else None,
            'max_relative_gap': max(gaps) if gaps else None,
            'unique_visit_route_count': len(route_signatures),
        })
    return summaries


def completed_trial_keys(trials: list[dict]) -> set[tuple[str, str, int]]:
    """返回已经完整落盘的“实例—配置—重复编号”身份集合。

    输入：报告中的试验记录列表。
    输出：可用于断点跳过的稳定身份集合。
    逻辑：成功和失败都属于已完成试验；只有死机时尚未写入报告的当前试验才会重做。
    """

    return {
        (
            str(trial['instance_id']),
            str(trial['configuration']),
            int(trial['repeat_index']),
        )
        for trial in trials
    }


def main(argv=None) -> dict:
    """逐配置重复求解三个大仓库组，并在每次试验后原子保存结果。"""

    args = build_parser().parse_args(argv)
    if args.quick:
        args.instance_ids = args.instance_ids[:1]
        args.time_limits = [2.0]
        args.repeats = 1

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = args.output_dir or (RESULTS_DIR / 'phase2_determinism_audit' / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / 'experiment_report.json'
    state_path = output_dir / 'run_state.json'
    configurations = build_audit_configurations(args.time_limits)
    existing = None
    if args.resume and report_path.exists():
        with report_path.open('r', encoding='utf-8') as handle:
            existing = json.load(handle)

    _write_json(state_path, {'status': 'preparing_data', 'resume': existing is not None})
    result_files = _discover_result_files(args.history_dir, args.customer_sizes)
    graph, distance, distance_stats = prepare_manhattan_road_network(
        args.graph_path,
        show_distance_progress=False,
    )
    feature_builder = GroupFeatureBuilder(graph, distance)
    _, instances = load_historical_group_graphs(result_files, feature_builder)
    split = split_instance_ids(instances, seed=args.seed)
    selected = []
    for instance_id in args.instance_ids:
        if instance_id not in split['test']:
            raise ValueError(f'审计实例不属于严格测试集：{instance_id}')
        selected.append(instances[instance_id])

    if existing is None:
        report = {
            'status': 'running',
            'objective': 'phase2_repeatability_and_solution_quality',
            'branch': '261125-phase2-determinism-audit',
            'environment': _environment_report(),
            'configuration': vars(args),
            'solver_configurations': configurations,
            'data': {
                'result_files': result_files,
                'instance_count': len(instances),
                'split_instance_counts': {key: len(value) for key, value in split.items()},
                'selected_instance_ids': [instance.instance_id for instance in selected],
                'distance_initialization': distance_stats,
            },
            'groups': {},
            'trials': [],
            'summaries': [],
        }
        for instance in selected:
            depot_index, customer_indices = select_largest_baseline_group(instance)
            report['groups'][instance.instance_id] = {
                'customer_count': len(instance.cities),
                'depot_index': depot_index,
                'depot_node': int(instance.depots[depot_index]),
                'group_customer_count': len(customer_indices),
                'customer_indices': list(customer_indices),
            }
    else:
        report = existing
        report['status'] = 'running'
        report['configuration']['resume'] = True
        report['solver_configurations'] = configurations
    _write_json(report_path, report)

    total_trials = len(selected) * len(configurations) * args.repeats
    completed_keys = completed_trial_keys(report.get('trials', []))
    trial_index = 0
    for instance in selected:
        group = report['groups'][instance.instance_id]
        customer_indices = tuple(group['customer_indices'])
        for configuration in configurations:
            for repeat_index in range(1, args.repeats + 1):
                trial_index += 1
                trial_key = (instance.instance_id, configuration['name'], repeat_index)
                if trial_key in completed_keys:
                    continue
                _write_json(state_path, {
                    'status': 'running_trial',
                    'trial_index': trial_index,
                    'trial_count': total_trials,
                    'instance_id': instance.instance_id,
                    'configuration': configuration['name'],
                    'repeat_index': repeat_index,
                })
                MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED = args.seed
                MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS = (
                    configuration['num_search_workers']
                )
                MultiAgentFlyingSidekickTSP.SET_TSP_RELATIVE_GAP = args.relative_gap
                oracle = _build_oracle(
                    graph,
                    distance,
                    instance,
                    configuration['time_limit_seconds'],
                )
                started = time.perf_counter()
                trial = {
                    'instance_id': instance.instance_id,
                    'configuration': configuration['name'],
                    'time_limit_seconds': configuration['time_limit_seconds'],
                    'num_search_workers': configuration['num_search_workers'],
                    'random_seed': args.seed,
                    'repeat_index': repeat_index,
                }
                try:
                    result = oracle._evaluate_group(group['depot_index'], customer_indices)
                    trial.update({
                        'success': True,
                        'group_cost': result['cost'],
                        'phase2_seconds': result['phase2_seconds'],
                        'phase3_seconds': result['phase3_seconds'],
                        'visit_route': result['visit_route'],
                        'set_tsp_diagnostics': result['set_tsp_diagnostics'],
                        'error': None,
                    })
                except Exception as error:
                    trial.update({
                        'success': False,
                        'group_cost': None,
                        'phase2_seconds': None,
                        'phase3_seconds': None,
                        'visit_route': None,
                        'set_tsp_diagnostics': oracle.model.last_set_tsp_diagnostics,
                        'error': f'{type(error).__name__}: {error}',
                    })
                trial['elapsed_seconds'] = time.perf_counter() - started
                report['trials'].append(trial)
                completed_keys.add(trial_key)
                report['summaries'] = summarize_trials(report['trials'])
                _write_json(report_path, report)

    report['status'] = 'complete'
    report['completed_trial_count'] = len(report['trials'])
    report['all_trials_successful'] = all(trial['success'] for trial in report['trials'])
    report['all_finite_costs'] = all(
        trial['group_cost'] is None or math.isfinite(float(trial['group_cost']))
        for trial in report['trials']
    )
    _write_json(report_path, report)
    _write_json(state_path, {'status': 'complete', 'report': report_path})
    return report


if __name__ == '__main__':
    main()
