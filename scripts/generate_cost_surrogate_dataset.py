"""生成七种成本代理统一使用的 MA-FSTSP 仓库组真实成本数据。"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from experiment_results import _save_stsp_batch_result, _solve_model_with_process_data
from problem import prepare_manhattan_road_network, sample_multiagent_instances
from scripts.run_gancp_cost_surrogate_pilot import _write_json
from src.fstsp import MultiAgentFlyingSidekickTSP


def build_parser() -> argparse.ArgumentParser:
    """构造数据生成命令行接口；输入为运行参数，输出为参数解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--customer-sizes', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--instances-per-size', type=int, default=50)
    parser.add_argument('--seed', type=int, default=261128)
    parser.add_argument('--solver-seed', type=int, default=261123)
    parser.add_argument('--run-prefix', default='heldout')
    parser.add_argument('--set-tsp-time-limit', type=float, default=300.0)
    parser.add_argument('--max-memory-mb', type=int, default=1_000_000)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--num-search-workers', type=int, default=max(os.cpu_count() or 1, 1))
    parser.add_argument('--resume', action='store_true')
    return parser


def peak_memory_mb() -> float | None:
    """读取当前进程峰值常驻内存；输入为空，Linux 输出 MiB，其他平台尽力返回。"""

    try:
        import resource

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == 'darwin':
            peak /= 1024.0
        return peak / 1024.0
    except (ImportError, AttributeError, ValueError):
        return None


def configure_solver_protocol(args) -> dict:
    """配置统一 Phase 2 协议；输入命令行参数，输出可写入清单的协议字典。"""

    # 正数设置固定时限；仅在显式传入非正数时取消时限，并始终保留内存保护。
    MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = (
        None if args.set_tsp_time_limit <= 0 else float(args.set_tsp_time_limit)
    )
    MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB = int(args.max_memory_mb)
    MultiAgentFlyingSidekickTSP.SET_TSP_RELATIVE_GAP = float(args.relative_gap)
    MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED = int(args.solver_seed)
    MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS = int(args.num_search_workers)
    return {
        'set_tsp_time_limit_seconds': MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS,
        'set_tsp_max_memory_mb': MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB,
        'memory_policy': 'capped',
        'set_tsp_relative_gap': MultiAgentFlyingSidekickTSP.SET_TSP_RELATIVE_GAP,
        'set_tsp_random_seed': MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED,
        'set_tsp_num_search_workers': MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS,
    }


def result_file_is_complete(path: Path) -> bool:
    """检查单实例 NPZ 是否完整；输入文件路径，输出是否含成本、标签和输入字段。"""

    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {'depots', 'cities', 'stsp_cost', 'phase_costs', 'phase2_orders_json'}
            return required.issubset(data.files) and len(np.asarray(data['stsp_cost'])) == 1
    except (OSError, ValueError, KeyError):
        return False


def validate_resume_manifest(previous: dict | None, expected: dict) -> None:
    """核对续跑协议；输入旧清单和本次配置，协议或数据身份变化时拒绝混合结果。"""

    if previous is None:
        return
    compared_fields = (
        'graph_path',
        'customer_sizes',
        'instances_per_size',
        'sampling_seed',
        'run_prefix',
        'solver_protocol',
    )
    mismatches = [
        field for field in compared_fields
        if previous.get(field) != expected.get(field)
    ]
    if mismatches:
        raise ValueError(
            f'续跑配置与已有数据不一致：{mismatches}。请使用新的运行编号和输出目录。'
        )


def save_single_instance(
    path: Path,
    result,
    depots,
    cities,
    distance,
    distance_stats,
) -> None:
    """原子保存单个实例；输入求解结果与原始实例，输出一个兼容历史加载器的 NPZ。"""

    temporary_path = path.with_name(f'.{path.stem}.tmp.npz')
    cost, elapsed, _, _ = result
    _save_stsp_batch_result(
        temporary_path,
        [result],
        [depots],
        [cities],
        distance,
        3,
        {'hc': [], 'stsp': [cost], 'lp': []},
        {'hc': [], 'stsp': [elapsed], 'lp': []},
        distance_initialization_stats=distance_stats,
    )
    temporary_path.replace(path)


def main(argv=None) -> dict:
    """顺序生成可断点续跑的真实标签；输入可选参数序列，输出最终数据清单。"""

    args = build_parser().parse_args(argv)
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = args.output_dir or (RESULTS_DIR / 'cost_surrogate_dataset' / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / 'dataset_manifest.json'
    protocol = configure_solver_protocol(args)
    started_at = datetime.now().isoformat(timespec='seconds')
    start_time = time.perf_counter()

    manifest = {
        'status': 'preparing_road_network',
        'started_at': started_at,
        'output_dir': str(output_dir),
        'graph_path': str(args.graph_path),
        'customer_sizes': list(args.customer_sizes),
        'instances_per_size': args.instances_per_size,
        'sampling_seed': args.seed,
        'run_prefix': args.run_prefix,
        'solver_protocol': protocol,
        'environment': {
            'python': platform.python_version(),
            'python_executable': sys.executable,
            'platform': platform.platform(),
            'numpy': np.__version__,
            'torch': torch.__version__,
        },
        'completed_files': [],
        'current': None,
    }
    previous_manifest = None
    if args.resume and manifest_path.exists():
        with manifest_path.open('r', encoding='utf-8') as handle:
            previous_manifest = json.load(handle)
    validate_resume_manifest(previous_manifest, manifest)
    _write_json(manifest_path, manifest)

    graph, distance, distance_stats = prepare_manhattan_road_network(args.graph_path)
    completed_files: list[str] = []
    try:
        for customer_size in args.customer_sizes:
            depot_instances, city_instances = sample_multiagent_instances(
                graph,
                args.instances_per_size,
                5,
                customer_size,
                seed=args.seed + customer_size,
            )
            for instance_index, (depots, cities) in enumerate(
                zip(depot_instances, city_instances)
            ):
                result_path = output_dir / (
                    f'{args.run_prefix}-i{instance_index:03d}-manhattan_1k-'
                    f'{customer_size}.npz'
                )
                if args.resume and result_file_is_complete(result_path):
                    completed_files.append(result_path.name)
                    print(f'[跳过] 已完成 {customer_size} 客户实例 {instance_index + 1}/'
                          f'{args.instances_per_size}: {result_path.name}', flush=True)
                    continue

                manifest.update({
                    'status': 'solving',
                    'current': {
                        'customer_size': customer_size,
                        'instance_index': instance_index,
                        'result_file': result_path.name,
                    },
                    'completed_files': completed_files,
                    'peak_memory_mb': peak_memory_mb(),
                })
                _write_json(manifest_path, manifest)
                print(
                    f'[开始] {customer_size} 客户实例 {instance_index + 1}/'
                    f'{args.instances_per_size}，时间={datetime.now().isoformat(timespec="seconds")}',
                    flush=True,
                )
                model = MultiAgentFlyingSidekickTSP(
                    graph,
                    depots,
                    cities,
                    distance,
                    3,
                    theta=(0.5, 0.5),
                )
                solve_start = time.perf_counter()
                solution, cost, process_data = _solve_model_with_process_data(model)
                # 与历史 NPZ 结构保持一致：成本、总耗时、最终路线、三阶段过程记录。
                result = (
                    cost,
                    time.perf_counter() - solve_start,
                    solution,
                    process_data,
                )
                save_single_instance(
                    result_path,
                    result,
                    depots,
                    cities,
                    distance,
                    distance_stats,
                )
                completed_files.append(result_path.name)
                print(
                    f'[完成] {result_path.name}，成本={cost:.6f}，'
                    f'用时={result[1]:.1f}s，峰值内存={peak_memory_mb()} MiB',
                    flush=True,
                )
                del model, result
                gc.collect()

        manifest.update({
            'status': 'completed',
            'completed_at': datetime.now().isoformat(timespec='seconds'),
            'elapsed_seconds': time.perf_counter() - start_time,
            'completed_files': completed_files,
            'current': None,
            'peak_memory_mb': peak_memory_mb(),
            'distance_initialization': distance_stats,
        })
        _write_json(manifest_path, manifest)
        return manifest
    except BaseException as error:
        manifest.update({
            'status': 'failed',
            'failed_at': datetime.now().isoformat(timespec='seconds'),
            'elapsed_seconds': time.perf_counter() - start_time,
            'completed_files': completed_files,
            'peak_memory_mb': peak_memory_mb(),
            'error_type': type(error).__name__,
            'error_message': str(error),
        })
        _write_json(manifest_path, manifest)
        raise


if __name__ == '__main__':
    main()
