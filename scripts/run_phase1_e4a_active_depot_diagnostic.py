"""为活跃仓库数一至五生成结构化候选并执行真实 Phase 2+3 诊断。"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH
from scripts.run_phase1_e2_reward_audit import (
    _evaluate_instance_task,
    _write_json,
)
from src.phase1_e2_balance import (
    generate_feasible_neighbors,
    project_scores_to_balanced_assignment,
)
from src.phase1_e2_protocol import partition_diagnostics
from src.phase1_e2_reward_audit import AuditCandidate
from src.phase1_e2_target import FrozenPartitionCostEvaluator, load_feature_record
from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


def build_parser() -> argparse.ArgumentParser:
    """构造 E4a 候选搜索、真实求解和续跑参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--target-run-dir', type=Path, required=True)
    parser.add_argument('--surrogate-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--instance-start', type=int, default=10)
    parser.add_argument('--instance-count', type=int, default=10)
    parser.add_argument('--proxy-top-subsets', type=int, default=2)
    parser.add_argument('--local-rounds', type=int, default=4)
    parser.add_argument('--neighbors-per-round', type=int, default=16)
    parser.add_argument('--seed', type=int, default=261212)
    parser.add_argument('--parallel-instances', type=int, default=5)
    parser.add_argument('--set-tsp-time-limit', type=float, default=600.0)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--solver-seed', type=int, default=261212)
    parser.add_argument('--solver-workers', type=int, default=8)
    parser.add_argument('--solver-memory-mb', type=int, default=10000)
    parser.add_argument('--resume', action='store_true')
    return parser


def active_nearest_assignment(
    pair_costs: np.ndarray,
    active_depots: tuple[int, ...],
) -> np.ndarray:
    """
    生成恰好使用指定仓库子集的道路最近划分。

    输入：客户—仓库道路往返成本和活跃仓库下标。
    输出：使用原始仓库下标的完整客户分配。
    逻辑：最小费用流要求每个活跃仓库至少接收一名客户，其他仓库不参与。
    """

    costs = np.asarray(pair_costs, dtype=np.float64)
    active = np.asarray(active_depots, dtype=np.int64)
    local_assignment = project_scores_to_balanced_assignment(
        -costs[:, active], lower_bound=1, upper_bound=len(costs)
    )
    return active[local_assignment]


def active_mst_repair_assignment(
    mst_assignment: np.ndarray,
    pair_costs: np.ndarray,
    active_depots: tuple[int, ...],
) -> np.ndarray:
    """
    在固定活跃仓库子集内尽量保留原始 MST 客户归属。

    输入：MST分配、道路成本和活跃仓库子集。
    输出：恰好启用该子集的修复分配。
    逻辑：保留奖励优先于全部道路次级项，同时强制每个活跃仓库非空。
    """

    original = np.asarray(mst_assignment, dtype=np.int64)
    costs = np.asarray(pair_costs, dtype=np.float64)
    active = np.asarray(active_depots, dtype=np.int64)
    subset_costs = costs[:, active]
    span = max(float(subset_costs.max() - subset_costs.min()), 1e-9)
    scores = -(subset_costs - subset_costs.min()) / span
    keep_bonus = float(len(original) + 1)
    for local_index, depot_index in enumerate(active):
        scores[original == depot_index, local_index] += keep_bonus
    local_assignment = project_scores_to_balanced_assignment(
        scores, lower_bound=1, upper_bound=len(original)
    )
    return active[local_assignment]


def _full_to_local(
    assignment: np.ndarray,
    active_depots: tuple[int, ...],
) -> np.ndarray:
    """把原始仓库下标分配转换为子集内连续下标。"""

    mapping = {depot: index for index, depot in enumerate(active_depots)}
    return np.asarray(
        [mapping[int(depot)] for depot in assignment], dtype=np.int64
    )


def search_active_subset_teacher(
    instance_id: str,
    mst_assignment: np.ndarray,
    pair_costs: np.ndarray,
    active_depots: tuple[int, ...],
    evaluator: FrozenPartitionCostEvaluator,
    *,
    seed: int,
    local_rounds: int,
    neighbors_per_round: int,
) -> dict:
    """
    在固定活跃仓库子集内搜索冻结代理成本较低的划分。

    输入：实例、MST、道路成本、活跃子集、代理与邻域预算。
    输出：教师分配、代理成本、道路最近分配及搜索诊断。
    逻辑：从道路最近和MST修复起步，只接受保持所有活跃仓库非空的改进邻域。
    """

    nearest = active_nearest_assignment(pair_costs, active_depots)
    repaired = active_mst_repair_assignment(
        mst_assignment, pair_costs, active_depots
    )
    starts = {
        tuple(int(value) for value in nearest): nearest,
        tuple(int(value) for value in repaired): repaired,
    }
    start_values = list(starts.values())
    start_costs = evaluator.score(
        [instance_id] * len(start_values), np.stack(start_values)
    )
    best_index = int(np.argmin(start_costs))
    best = np.asarray(start_values[best_index], dtype=np.int64)
    best_cost = float(start_costs[best_index])
    accepted_rounds = 0
    active = np.asarray(active_depots, dtype=np.int64)
    for round_index in range(int(local_rounds)):
        local = _full_to_local(best, active_depots)
        local_neighbors = generate_feasible_neighbors(
            local,
            depot_count=len(active_depots),
            lower_bound=1,
            upper_bound=len(local),
            seed=int(seed) + round_index,
            candidate_count=int(neighbors_per_round),
        )
        full_neighbors = {
            tuple(int(value) for value in active[item]): active[item]
            for item in local_neighbors
        }
        neighbors = list(full_neighbors.values())
        costs = evaluator.score(
            [instance_id] * len(neighbors), np.stack(neighbors)
        )
        candidate_index = int(np.argmin(costs))
        if float(costs[candidate_index]) < best_cost - 1e-8:
            best = np.asarray(neighbors[candidate_index], dtype=np.int64)
            best_cost = float(costs[candidate_index])
            accepted_rounds += 1
    nearest_road_cost = float(
        np.asarray(pair_costs)[np.arange(len(nearest)), nearest].sum()
    )
    return {
        'assignment': best,
        'proxy_cost': best_cost,
        'nearest_assignment': nearest,
        'nearest_road_cost': nearest_road_cost,
        'initial_candidate_count': len(start_values),
        'accepted_local_rounds': accepted_rounds,
    }


def _add_candidate(
    archive: dict[tuple[int, ...], AuditCandidate],
    assignment: np.ndarray,
    source: str,
    *,
    depot_count: int,
    source_metadata: dict,
) -> None:
    """按完整划分去重候选，并保留每个活跃仓库设计来源。"""

    key = tuple(int(value) for value in assignment)
    if key not in archive:
        archive[key] = AuditCandidate(
            candidate_id=f'candidate_{len(archive):02d}',
            assignment=key,
            sources=[source],
            metadata={
                'partition_diagnostics': partition_diagnostics(
                    key, depot_count
                ),
                'source_metadata': {source: dict(source_metadata)},
            },
        )
        return
    candidate = archive[key]
    if source not in candidate.sources:
        candidate.sources.append(source)
    candidate.metadata.setdefault('source_metadata', {})[source] = dict(
        source_metadata
    )


def prepare_active_depot_tasks(
    args: argparse.Namespace,
) -> tuple[list[dict], dict]:
    """
    为每个实例和活跃仓库数构造多子集候选及真实求解任务。

    输入：E4a 参数。
    输出：实例级求解任务和总清单。
    逻辑：k=1枚举全部仓库；k=2--4保留代理前若干子集及道路最佳子集；k=5保留教师和道路候选。
    """

    all_paths = sorted((Path(args.dataset_dir) / 'instances').glob('*.npz'))
    start = int(args.instance_start)
    selected_paths = all_paths[start:start + int(args.instance_count)]
    instances = {}
    records = []
    boundaries = {}
    mst_assignments = {}
    for instance_path in selected_paths:
        instance = PartitionInstance.load(instance_path)
        instances[instance.instance_id] = instance
        record = load_feature_record(
            Path(args.target_run_dir)
            / 'feature_cache'
            / 'validation'
            / f'{instance.instance_id}.npz'
        )
        records.append(record)
        boundaries[instance.instance_id] = record.boundary_sizes
        mst_assignments[instance.instance_id] = np.asarray(
            PartitionPrediction.load(
                Path(args.dataset_dir)
                / 'mst_baseline'
                / f'{instance.instance_id}.json'
            ).assignment,
            dtype=np.int64,
        )

    evaluator = FrozenPartitionCostEvaluator(
        args.surrogate_checkpoint,
        instances,
        boundaries,
        device='cpu',
        prediction_batch_size=128,
    )
    tasks = []
    candidate_manifest = {}
    generation_manifest = {}
    for instance_index, (instance_path, record) in enumerate(
        zip(selected_paths, records)
    ):
        instance = instances[record.instance_id]
        mst_assignment = mst_assignments[instance.instance_id]
        pair_costs = np.asarray(record.pair_features[..., 6], dtype=np.float64)
        archive: dict[tuple[int, ...], AuditCandidate] = {}
        _add_candidate(
            archive,
            mst_assignment,
            'mst',
            depot_count=instance.depot_count,
            source_metadata={'role': 'original_phase1_baseline'},
        )
        instance_generation = {}
        for active_count in range(1, instance.depot_count + 1):
            designs = []
            for subset_index, active_depots in enumerate(
                itertools.combinations(range(instance.depot_count), active_count)
            ):
                result = search_active_subset_teacher(
                    instance.instance_id,
                    mst_assignment,
                    pair_costs,
                    active_depots,
                    evaluator,
                    seed=(
                        int(args.seed)
                        + instance_index * 100000
                        + active_count * 1000
                        + subset_index * 10
                    ),
                    local_rounds=int(args.local_rounds),
                    neighbors_per_round=int(args.neighbors_per_round),
                )
                designs.append({
                    'active_count': active_count,
                    'active_depots': list(active_depots),
                    **result,
                })

            selected = []
            if active_count == 1:
                selected.extend(
                    ('proxy_subset', design) for design in designs
                )
            else:
                proxy_order = sorted(
                    designs, key=lambda item: float(item['proxy_cost'])
                )
                selected.extend(
                    ('proxy_subset', design)
                    for design in proxy_order[:int(args.proxy_top_subsets)]
                )
                road_best = min(
                    designs, key=lambda item: float(item['nearest_road_cost'])
                )
                selected.append(('road_subset', road_best))

            selected_keys = set()
            selected_records = []
            for selection_rank, (selection_mode, design) in enumerate(selected):
                assignment = (
                    design['nearest_assignment']
                    if selection_mode == 'road_subset'
                    else design['assignment']
                )
                key = tuple(int(value) for value in assignment)
                source = (
                    f'k{active_count}_{selection_mode}_{selection_rank:02d}'
                )
                metadata = {
                    'active_count': active_count,
                    'active_depots': design['active_depots'],
                    'selection_mode': selection_mode,
                    'subset_teacher_proxy_cost': float(design['proxy_cost']),
                    'nearest_road_cost': float(design['nearest_road_cost']),
                    'initial_candidate_count': int(
                        design['initial_candidate_count']
                    ),
                    'accepted_local_rounds': int(
                        design['accepted_local_rounds']
                    ),
                }
                _add_candidate(
                    archive,
                    assignment,
                    source,
                    depot_count=instance.depot_count,
                    source_metadata=metadata,
                )
                if key not in selected_keys:
                    selected_records.append({
                        'source': source,
                        **metadata,
                    })
                    selected_keys.add(key)
            instance_generation[str(active_count)] = selected_records

        candidates = list(archive.values())
        proxy_costs = evaluator.score(
            [instance.instance_id] * len(candidates),
            np.asarray([candidate.assignment for candidate in candidates]),
        )
        for candidate, proxy_cost in zip(candidates, proxy_costs):
            candidate.proxy_cost = float(proxy_cost)
        candidate_manifest[instance.instance_id] = [
            candidate.to_dict() for candidate in candidates
        ]
        generation_manifest[instance.instance_id] = instance_generation
        tasks.append({
            'stage': 'E4a-active-depot-diagnostic',
            'baseline_source': 'mst',
            'instance_path': str(instance_path),
            'graph_path': str(args.graph_path),
            'output_dir': str(args.output_dir),
            'candidates': candidate_manifest[instance.instance_id],
            'set_tsp_time_limit': float(args.set_tsp_time_limit),
            'relative_gap': float(args.relative_gap),
            'solver_seed': int(args.solver_seed),
            'solver_workers': int(args.solver_workers),
            'solver_memory_mb': int(args.solver_memory_mb),
            'export_hard_negatives': False,
            'resume': bool(args.resume),
        })

    manifest = {
        'schema_version': 1,
        'stage': 'E4a-active-depot-diagnostic',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'prepared',
        'scope': (
            '固定10个50客户策略验证实例的候选池诊断；每个k的观察最佳不是全局最优。'
        ),
        'dataset_dir': str(args.dataset_dir),
        'target_run_dir': str(args.target_run_dir),
        'surrogate_checkpoint': str(args.surrogate_checkpoint),
        'instance_start': start,
        'instance_count': len(selected_paths),
        'diagnostic_instance_ids': [record.instance_id for record in records],
        'active_counts': list(range(1, 6)),
        'candidate_protocol': {
            'k1_all_subsets': True,
            'proxy_top_subsets_per_k': int(args.proxy_top_subsets),
            'road_best_subset_per_k': 1,
            'local_rounds': int(args.local_rounds),
            'neighbors_per_round': int(args.neighbors_per_round),
        },
        'candidate_manifest': candidate_manifest,
        'generation_manifest': generation_manifest,
        'solver_protocol': {
            'set_tsp_time_limit': float(args.set_tsp_time_limit),
            'relative_gap': float(args.relative_gap),
            'solver_seed': int(args.solver_seed),
            'solver_workers': int(args.solver_workers),
            'solver_memory_mb': int(args.solver_memory_mb),
        },
        'instances': [],
    }
    return tasks, manifest


def run_active_depot_diagnostic(args: argparse.Namespace) -> dict:
    """并行真实评价 E4a 候选并持续保存断点。"""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks, manifest = prepare_active_depot_tasks(args)
    manifest_path = output_dir / 'active_depot_manifest.json'
    _write_json(manifest_path, manifest)
    manifest['status'] = 'running'
    _write_json(manifest_path, manifest)

    worker_count = max(1, min(int(args.parallel_instances), len(tasks)))
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(_evaluate_instance_task, task): task
            for task in tasks
        }
        for future in as_completed(futures):
            task = futures[future]
            try:
                result = future.result()
            except Exception as error:
                instance = PartitionInstance.load(Path(task['instance_path']))
                result = {
                    'instance_id': instance.instance_id,
                    'status': 'worker_failed',
                    'error_type': type(error).__name__,
                    'error_message': str(error),
                }
            manifest['instances'] = [
                item
                for item in manifest['instances']
                if item['instance_id'] != result['instance_id']
            ]
            manifest['instances'].append(result)
            manifest['instances'].sort(key=lambda item: item['instance_id'])
            _write_json(manifest_path, manifest)
            print(
                f'[E4a实例完成] {result["instance_id"]} / {result["status"]}',
                flush=True,
            )

    manifest['status'] = (
        'complete'
        if all(item.get('status') == 'complete' for item in manifest['instances'])
        else 'complete_with_failures'
    )
    manifest['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    """解析参数并运行 E4a 活跃仓库数诊断。"""

    args = build_parser().parse_args()
    manifest = run_active_depot_diagnostic(args)
    print(
        f'E4a诊断完成：状态={manifest["status"]}，'
        f'实例={len(manifest["instances"])}',
        flush=True,
    )


if __name__ == '__main__':
    main()
