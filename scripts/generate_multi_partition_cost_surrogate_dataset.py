"""并行生成同一客户实例多种分区的 Phase 2+3 真实成本标签。"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from problem import prepare_manhattan_road_network, sample_multiagent_instances
from scripts.run_gancp_cost_surrogate_pilot import _write_json
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.gancp_partition_search import Phase23Oracle


# 每个进程只初始化一次路网，随后顺序处理分配给该进程的源客户实例。
_WORKER_GRAPH = None
_WORKER_DISTANCE = None


def build_parser() -> argparse.ArgumentParser:
    """构造多分区标签生成参数；输入为空，输出参数解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--customer-sizes', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--instances-per-size', type=int, default=50)
    parser.add_argument('--seed', type=int, default=261202)
    parser.add_argument('--solver-seed', type=int, default=261123)
    parser.add_argument('--run-prefix', default='multi-partition')
    parser.add_argument(
        '--partition-strategies',
        nargs='+',
        default=['mst', 'nearest', 'balanced', 'perturb', 'random_balanced'],
        choices=['mst', 'nearest', 'balanced', 'perturb', 'random_balanced'],
    )
    parser.add_argument('--perturb-fraction', type=float, default=0.10)
    parser.add_argument('--parallel-instances', type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument('--set-tsp-time-limit', type=float, default=300.0)
    parser.add_argument('--max-memory-mb-per-process', type=int, default=62_500)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--num-search-workers', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    return parser


def _solver_protocol(args) -> dict:
    """整理求解协议；输入参数对象，输出可写入清单并传给子进程的字典。"""

    return {
        'set_tsp_time_limit_seconds': (
            None if args.set_tsp_time_limit <= 0 else float(args.set_tsp_time_limit)
        ),
        'set_tsp_max_memory_mb': int(args.max_memory_mb_per_process),
        'set_tsp_relative_gap': float(args.relative_gap),
        'set_tsp_random_seed': int(args.solver_seed),
        'set_tsp_num_search_workers': int(args.num_search_workers),
    }


def _apply_solver_protocol(protocol: Mapping) -> None:
    """应用 Phase 2 协议；输入协议字典，无返回值。"""

    MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = protocol[
        'set_tsp_time_limit_seconds'
    ]
    MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB = int(
        protocol['set_tsp_max_memory_mb']
    )
    MultiAgentFlyingSidekickTSP.SET_TSP_RELATIVE_GAP = float(
        protocol['set_tsp_relative_gap']
    )
    MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED = int(
        protocol['set_tsp_random_seed']
    )
    MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS = int(
        protocol['set_tsp_num_search_workers']
    )


def _initialize_worker(graph_path: str, protocol: Mapping) -> None:
    """初始化标签子进程；输入路网路径和协议，缓存共享只读路网距离。"""

    global _WORKER_GRAPH, _WORKER_DISTANCE
    _apply_solver_protocol(protocol)
    _WORKER_GRAPH, _WORKER_DISTANCE, _ = prepare_manhattan_road_network(Path(graph_path))


def _assignment_cost_matrix(model, convex_sets: Mapping[int, Sequence[int]]) -> np.ndarray:
    """计算客户分仓库的廉价结构代价；输入模型和候选集合，输出 `[客户,仓库]` 矩阵。"""

    costs = np.zeros((len(model.cities), len(model.depots)), dtype=float)
    for customer_index, city in enumerate(model.cities):
        candidates = convex_sets[city]
        for depot_index, depot in enumerate(model.depots):
            direct = float(model.distance['truck'][depot][city])
            assisted = min(
                (
                    float(model.distance['truck'][depot][node])
                    + float(model.distance['drone'][node][city]) / model.speed * model.const
                    for node in candidates
                ),
                default=direct,
            )
            costs[customer_index, depot_index] = min(direct, assisted)
    return costs


def _balanced_assignment(costs: np.ndarray) -> np.ndarray:
    """生成容量近似均衡的低成本分区；输入客户仓库代价，输出仓库下标数组。"""

    customer_count, depot_count = costs.shape
    capacities = np.full(depot_count, customer_count // depot_count, dtype=int)
    capacities[:customer_count % depot_count] += 1
    ordered_costs = np.sort(costs, axis=1)
    regrets = ordered_costs[:, 1] - ordered_costs[:, 0]
    customer_order = np.argsort(-regrets, kind='stable')
    assignment = np.full(customer_count, -1, dtype=np.int64)
    for customer_index in customer_order:
        available = np.flatnonzero(capacities > 0)
        depot_index = min(
            available,
            key=lambda depot: (costs[customer_index, depot], int(depot)),
        )
        assignment[customer_index] = int(depot_index)
        capacities[depot_index] -= 1
    return assignment


def _perturb_assignment(
    base_assignment: np.ndarray,
    costs: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """局部扰动 MST 分区；输入基线、代价和比例，输出保持非空组的邻近分区。"""

    assignment = base_assignment.copy()
    desired_moves = max(1, round(len(assignment) * fraction))
    counts = np.bincount(assignment, minlength=costs.shape[1]).astype(int)
    candidates = []
    for customer_index, current in enumerate(assignment):
        alternatives = [depot for depot in range(costs.shape[1]) if depot != current]
        target = min(alternatives, key=lambda depot: costs[customer_index, depot])
        penalty = costs[customer_index, target] - costs[customer_index, current]
        candidates.append((penalty + float(rng.uniform(0.0, 1e-6)), customer_index, target))
    for _, customer_index, target in sorted(candidates):
        if desired_moves <= 0:
            break
        current = int(assignment[customer_index])
        if counts[current] <= 1:
            continue
        assignment[customer_index] = int(target)
        counts[current] -= 1
        counts[target] += 1
        desired_moves -= 1
    return assignment


def generate_partition_assignments(
    model,
    convex_sets: Mapping[int, Sequence[int]],
    strategies: Sequence[str],
    *,
    perturb_fraction: float,
    seed: int,
) -> list[tuple[str, np.ndarray]]:
    """生成去重的多种客户分区；输入模型与策略，输出名称和客户仓库下标。"""

    rng = np.random.default_rng(seed)
    costs = _assignment_cost_matrix(model, convex_sets)
    model.set_mst(convex_sets)
    city_index = {int(city): index for index, city in enumerate(model.cities)}
    mst_assignment = np.full(len(model.cities), -1, dtype=np.int64)
    for depot_index, depot in enumerate(model.depots):
        for city in model.groups[depot]:
            mst_assignment[city_index[int(city)]] = depot_index

    candidates = {
        'mst': mst_assignment,
        'nearest': np.argmin(costs, axis=1).astype(np.int64),
        'balanced': _balanced_assignment(costs),
        'perturb': _perturb_assignment(
            mst_assignment,
            costs,
            perturb_fraction,
            rng,
        ),
    }
    noise_scale = max(float(np.median(costs)) * 0.20, 1e-6)
    noisy_costs = costs + rng.gumbel(0.0, noise_scale, size=costs.shape)
    candidates['random_balanced'] = _balanced_assignment(noisy_costs)

    output = []
    seen: set[bytes] = set()
    for strategy in strategies:
        assignment = candidates[strategy]
        key = assignment.tobytes()
        if key in seen:
            continue
        seen.add(key)
        output.append((strategy, assignment.copy()))
    return output


def _result_file_is_complete(path: Path) -> bool:
    """检查多分区标签文件；输入路径，输出是否含模型训练所需字段。"""

    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {
                'depots', 'cities', 'stsp_cost', 'phase_costs',
                'phase2_orders_json', 'source_instance_ids', 'partition_names',
            }
            return required.issubset(data.files) and len(np.asarray(data['stsp_cost'])) == 1
    except (OSError, ValueError, KeyError):
        return False


def _save_partition_result(
    path: Path,
    *,
    source_instance_id: str,
    partition_name: str,
    model,
    oracle: Phase23Oracle,
    exact: Mapping,
) -> None:
    """原子保存一个完整分区；输入真实求解记录，输出兼容七方法加载器的 NPZ。"""

    records = []
    phase_costs = np.zeros(len(model.depots), dtype=float)
    for group in exact['groups']:
        depot_index = int(group['depot_index'])
        customers = [int(city) for city in group['customers']]
        phase_costs[depot_index] = float(group['cost'])
        records.append({
            'depot_index': depot_index,
            'depot_node': int(group['depot_node']),
            'customers': customers,
            'convex_set_sizes': [1] + [len(oracle.convex_sets[city]) for city in customers],
            'set_tsp_solver': 'Set-TSP' if customers else 'none',
            'set_tsp_sequence': [],
            'visit_route': list(group['visit_route']),
            'set_tsp_diagnostics': group.get('set_tsp_diagnostics'),
            'set_tsp_seconds': float(group['phase2_seconds']),
            'local_search_seconds': float(group['phase3_seconds']),
            'objective_contribution': float(group['cost']),
        })

    temporary = path.with_name(f'.{path.stem}.tmp.npz')
    np.savez_compressed(
        temporary,
        result_schema_version=np.asarray(3, dtype=np.int64),
        depots=np.asarray([model.depots], dtype=np.int64),
        cities=np.asarray([model.cities], dtype=np.int64),
        drones_per_truck=np.asarray(model.drone, dtype=np.int64),
        drone_limit=np.asarray(model.limit, dtype=float),
        drone_speed=np.asarray(model.speed, dtype=float),
        theta=np.asarray(model.theta, dtype=float),
        stsp_cost=np.asarray([exact['cost']], dtype=float),
        stsp_time=np.asarray([exact['elapsed_seconds']], dtype=float),
        phase_costs=np.asarray([phase_costs], dtype=float),
        phase2_time=np.asarray(
            [[group['phase2_seconds'] for group in exact['groups']]], dtype=float
        ),
        phase3_time=np.asarray(
            [[group['phase3_seconds'] for group in exact['groups']]], dtype=float
        ),
        phase2_orders_json=np.asarray(
            [json.dumps(records, ensure_ascii=False)], dtype=np.str_
        ),
        source_instance_ids=np.asarray([source_instance_id], dtype=np.str_),
        partition_names=np.asarray([partition_name], dtype=np.str_),
        partition_assignments=np.asarray([exact['assignment']], dtype=np.int64),
    )
    temporary.replace(path)


def _restore_instance_nodes(task: Mapping) -> tuple[np.ndarray, np.ndarray]:
    """恢复求解器节点数组；输入进程任务，输出仓库和客户 NumPy 整数数组。

    进程任务使用普通列表以便稳定序列化，但原项目 `mst_partition` 依赖
    NumPy 逐元素比较，因此进入 `MultiAgentFlyingSidekickTSP` 前必须恢复数组类型。
    """

    depots = np.asarray(task['depots'], dtype=np.int64)
    cities = np.asarray(task['cities'], dtype=np.int64)
    return depots, cities


def _solve_source_instance(task: Mapping) -> dict:
    """求解一个源客户实例的全部分区；输入可序列化任务，输出完成文件摘要。"""

    if _WORKER_GRAPH is None or _WORKER_DISTANCE is None:
        raise RuntimeError('标签子进程尚未初始化路网。')
    depots, cities = _restore_instance_nodes(task)
    model = MultiAgentFlyingSidekickTSP(
        _WORKER_GRAPH,
        depots,
        cities,
        _WORKER_DISTANCE,
        3,
        theta=(0.5, 0.5),
    )
    oracle = Phase23Oracle(model)
    assignments = generate_partition_assignments(
        model,
        oracle.convex_sets,
        task['strategies'],
        perturb_fraction=float(task['perturb_fraction']),
        seed=int(task['partition_seed']),
    )
    output_dir = Path(task['output_dir'])
    completed_files = []
    for partition_index, (partition_name, assignment) in enumerate(assignments):
        result_path = output_dir / (
            f"{task['run_prefix']}-i{task['instance_index']:03d}-"
            f'p{partition_index:02d}-{partition_name}-manhattan_1k-'
            f"{task['customer_size']}.npz"
        )
        if task['resume'] and _result_file_is_complete(result_path):
            completed_files.append(result_path.name)
            continue
        print(
            f"[求解] {task['source_instance_id']} 分区={partition_name} "
            f"时间={datetime.now().isoformat(timespec='seconds')}",
            flush=True,
        )
        exact = oracle.evaluate(assignment)
        _save_partition_result(
            result_path,
            source_instance_id=task['source_instance_id'],
            partition_name=partition_name,
            model=model,
            oracle=oracle,
            exact=exact,
        )
        completed_files.append(result_path.name)
        print(
            f"[完成] {result_path.name} 成本={exact['cost']:.6f} "
            f"耗时={exact['elapsed_seconds']:.1f}s",
            flush=True,
        )
    del oracle, model
    gc.collect()
    return {
        'source_instance_id': task['source_instance_id'],
        'completed_files': completed_files,
        'partition_count': len(assignments),
    }


def _validate_resume_manifest(previous: dict | None, expected: Mapping) -> None:
    """核对续跑身份；输入旧清单和本次配置，关键配置变化时拒绝混合。"""

    if previous is None:
        return
    fields = (
        'graph_path', 'customer_sizes', 'instances_per_size', 'sampling_seed',
        'run_prefix', 'partition_strategies', 'perturb_fraction', 'solver_protocol',
    )
    mismatches = [field for field in fields if previous.get(field) != expected.get(field)]
    if mismatches:
        raise ValueError(f'续跑配置与已有多分区数据不一致：{mismatches}')


def main(argv=None) -> dict:
    """并行生成多分区标签；输入可选命令行参数，输出最终数据清单。"""

    args = build_parser().parse_args(argv)
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = args.output_dir or (RESULTS_DIR / 'multi_partition_dataset' / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / 'dataset_manifest.json'
    protocol = _solver_protocol(args)
    manifest = {
        'status': 'preparing',
        'started_at': datetime.now().isoformat(timespec='seconds'),
        'output_dir': str(output_dir),
        'graph_path': str(args.graph_path),
        'customer_sizes': list(args.customer_sizes),
        'instances_per_size': int(args.instances_per_size),
        'sampling_seed': int(args.seed),
        'run_prefix': args.run_prefix,
        'partition_strategies': list(args.partition_strategies),
        'perturb_fraction': float(args.perturb_fraction),
        'parallel_instances': int(args.parallel_instances),
        'solver_protocol': protocol,
        'environment': {
            'python': platform.python_version(),
            'python_executable': sys.executable,
            'platform': platform.platform(),
            'numpy': np.__version__,
            'torch': torch.__version__,
        },
        'completed_source_instances': [],
        'completed_files': [],
    }
    previous = None
    if args.resume and manifest_path.exists():
        with manifest_path.open('r', encoding='utf-8') as handle:
            previous = json.load(handle)
    _validate_resume_manifest(previous, manifest)
    _write_json(manifest_path, manifest)

    # 主进程只用路网对象进行确定性采样；真实求解所需距离由各子进程初始化一次。
    graph, sampling_distance, distance_stats = prepare_manhattan_road_network(args.graph_path)
    tasks = []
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
            source_instance_id = (
                f'{args.run_prefix}-i{instance_index:03d}-manhattan_1k-{customer_size}'
            )
            tasks.append({
                'output_dir': str(output_dir),
                'run_prefix': args.run_prefix,
                'source_instance_id': source_instance_id,
                'customer_size': int(customer_size),
                'instance_index': int(instance_index),
                'depots': [int(node) for node in depots],
                'cities': [int(node) for node in cities],
                'strategies': list(args.partition_strategies),
                'perturb_fraction': float(args.perturb_fraction),
                'partition_seed': int(args.seed + customer_size * 100_000 + instance_index),
                'resume': bool(args.resume),
            })
    # 子进程会各自初始化距离；主进程采样完成后立即释放大距离表，避免 fork 后重复占用。
    del sampling_distance, graph
    gc.collect()

    completed_sources = []
    completed_files = []
    start = time.perf_counter()
    try:
        manifest['status'] = 'solving'
        _write_json(manifest_path, manifest)
        if args.parallel_instances == 1:
            _initialize_worker(str(args.graph_path), protocol)
            results = (_solve_source_instance(task) for task in tasks)
            for result in results:
                completed_sources.append(result['source_instance_id'])
                completed_files.extend(result['completed_files'])
                manifest.update({
                    'completed_source_instances': completed_sources,
                    'completed_files': completed_files,
                    'elapsed_seconds': time.perf_counter() - start,
                })
                _write_json(manifest_path, manifest)
        else:
            with ProcessPoolExecutor(
                max_workers=args.parallel_instances,
                initializer=_initialize_worker,
                initargs=(str(args.graph_path), protocol),
            ) as executor:
                futures = [executor.submit(_solve_source_instance, task) for task in tasks]
                for future in as_completed(futures):
                    result = future.result()
                    completed_sources.append(result['source_instance_id'])
                    completed_files.extend(result['completed_files'])
                    manifest.update({
                        'completed_source_instances': sorted(completed_sources),
                        'completed_files': sorted(completed_files),
                        'elapsed_seconds': time.perf_counter() - start,
                    })
                    _write_json(manifest_path, manifest)

        manifest.update({
            'status': 'completed',
            'completed_at': datetime.now().isoformat(timespec='seconds'),
            'elapsed_seconds': time.perf_counter() - start,
            'completed_source_instances': sorted(completed_sources),
            'completed_files': sorted(completed_files),
            'distance_initialization': distance_stats,
        })
        _write_json(manifest_path, manifest)
        return manifest
    except BaseException as error:
        manifest.update({
            'status': 'failed',
            'failed_at': datetime.now().isoformat(timespec='seconds'),
            'elapsed_seconds': time.perf_counter() - start,
            'completed_source_instances': sorted(completed_sources),
            'completed_files': sorted(completed_files),
            'error_type': type(error).__name__,
            'error_message': str(error),
        })
        _write_json(manifest_path, manifest)
        raise


if __name__ == '__main__':
    main()
