"""以等额真实评价预算确认实例相关的仓库激活规律。"""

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
from scripts.run_phase1_e4a_active_depot_diagnostic import (
    _add_candidate,
    _full_to_local,
    active_mst_repair_assignment,
    active_nearest_assignment,
    search_active_subset_teacher,
)
from src.phase1_e2_balance import generate_feasible_neighbors
from src.phase1_e2_target import FrozenPartitionCostEvaluator, load_feature_record
from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


def build_parser() -> argparse.ArgumentParser:
    """构造 E4b 等额候选生成、真实求解与续跑参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--target-run-dir', type=Path, required=True)
    parser.add_argument('--surrogate-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--instance-start', type=int, default=20)
    parser.add_argument('--instance-count', type=int, default=20)
    parser.add_argument('--candidate-budget-per-k', type=int, default=5)
    parser.add_argument('--search-restarts', type=int, default=4)
    parser.add_argument('--local-rounds', type=int, default=4)
    parser.add_argument('--neighbors-per-round', type=int, default=16)
    parser.add_argument('--seed', type=int, default=261213)
    parser.add_argument('--parallel-instances', type=int, default=5)
    parser.add_argument('--set-tsp-time-limit', type=float, default=600.0)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--solver-seed', type=int, default=261213)
    parser.add_argument('--solver-workers', type=int, default=8)
    parser.add_argument('--solver-memory-mb', type=int, default=10000)
    parser.add_argument('--resume', action='store_true')
    return parser


def _pool_add(
    pool: dict[tuple[int, ...], dict],
    assignment: np.ndarray,
    *,
    active_depots: tuple[int, ...],
    generator: str,
    pair_costs: np.ndarray,
    mst_assignment: np.ndarray,
    accepted_local_rounds: int = 0,
) -> None:
    """
    向固定k候选池加入一个完整划分，并按完整客户分配去重。

    输入：候选池、分配、活跃仓库、生成器和道路/MST参照。
    输出：无；原地更新候选池。
    逻辑：重复分配合并生成来源，同时保存道路代价与MST修改量用于多样化选择。
    """

    values = np.asarray(assignment, dtype=np.int64)
    key = tuple(int(value) for value in values)
    if key not in pool:
        pool[key] = {
            'assignment': values,
            'active_count': len(active_depots),
            'active_depots': list(active_depots),
            'generators': [generator],
            'road_cost': float(
                np.asarray(pair_costs)[np.arange(len(values)), values].sum()
            ),
            'mst_changed_customers': int(
                np.count_nonzero(values != np.asarray(mst_assignment))
            ),
            'accepted_local_rounds': int(accepted_local_rounds),
        }
        return
    record = pool[key]
    if generator not in record['generators']:
        record['generators'].append(generator)
    record['accepted_local_rounds'] = max(
        int(record['accepted_local_rounds']), int(accepted_local_rounds)
    )


def build_equal_budget_pool(
    instance_id: str,
    mst_assignment: np.ndarray,
    pair_costs: np.ndarray,
    depot_count: int,
    evaluator: FrozenPartitionCostEvaluator,
    *,
    seed: int,
    search_restarts: int,
    local_rounds: int,
    neighbors_per_round: int,
    minimum_pool_size: int,
) -> dict[int, list[dict]]:
    """
    为每个活跃仓库数建立包含多子集、多起点的代理候选池。

    输入：实例特征、MST、冻结代理和固定搜索预算。
    输出：按k索引且已经计算代理成本的候选记录。
    逻辑：枚举全部仓库子集，合并道路最近、MST修复和多次代理局部搜索结果。
    """

    pools: dict[int, dict[tuple[int, ...], dict]] = {
        active_count: {} for active_count in range(1, depot_count + 1)
    }
    mst_active_depots = tuple(
        sorted(set(int(value) for value in np.asarray(mst_assignment)))
    )
    _pool_add(
        pools[len(mst_active_depots)],
        mst_assignment,
        active_depots=mst_active_depots,
        generator='mst_baseline',
        pair_costs=pair_costs,
        mst_assignment=mst_assignment,
    )
    for active_count in range(1, depot_count + 1):
        for subset_index, active_depots in enumerate(
            itertools.combinations(range(depot_count), active_count)
        ):
            nearest = active_nearest_assignment(pair_costs, active_depots)
            repaired = active_mst_repair_assignment(
                mst_assignment, pair_costs, active_depots
            )
            _pool_add(
                pools[active_count], nearest,
                active_depots=active_depots,
                generator='road_nearest',
                pair_costs=pair_costs,
                mst_assignment=mst_assignment,
            )
            _pool_add(
                pools[active_count], repaired,
                active_depots=active_depots,
                generator='mst_repair',
                pair_costs=pair_costs,
                mst_assignment=mst_assignment,
            )
            for restart_index in range(int(search_restarts)):
                search_seed = (
                    int(seed)
                    + active_count * 100000
                    + subset_index * 1000
                    + restart_index * 31
                )
                teacher = search_active_subset_teacher(
                    instance_id,
                    mst_assignment,
                    pair_costs,
                    active_depots,
                    evaluator,
                    seed=search_seed,
                    local_rounds=int(local_rounds),
                    neighbors_per_round=int(neighbors_per_round),
                )
                _pool_add(
                    pools[active_count], teacher['assignment'],
                    active_depots=active_depots,
                    generator=f'proxy_teacher_restart_{restart_index}',
                    pair_costs=pair_costs,
                    mst_assignment=mst_assignment,
                    accepted_local_rounds=int(
                        teacher['accepted_local_rounds']
                    ),
                )

        # 五仓等少数组合可能因多次搜索收敛到同一划分，需要补充可行邻域才能等额比较。
        refill_round = 0
        while len(pools[active_count]) < int(minimum_pool_size):
            base_record = min(
                pools[active_count].values(),
                key=lambda item: (
                    int(item['mst_changed_customers']), float(item['road_cost'])
                ),
            )
            active_depots = tuple(int(value) for value in base_record['active_depots'])
            local = _full_to_local(
                np.asarray(base_record['assignment']), active_depots
            )
            neighbors = generate_feasible_neighbors(
                local,
                depot_count=active_count,
                lower_bound=1,
                upper_bound=len(local),
                seed=int(seed) + active_count * 1000000 + refill_round,
                candidate_count=max(32, int(minimum_pool_size) * 8),
            )
            active = np.asarray(active_depots, dtype=np.int64)
            for neighbor in neighbors:
                _pool_add(
                    pools[active_count], active[neighbor],
                    active_depots=active_depots,
                    generator=f'feasible_refill_{refill_round}',
                    pair_costs=pair_costs,
                    mst_assignment=mst_assignment,
                )
            refill_round += 1

    scored: dict[int, list[dict]] = {}
    for active_count, pool in pools.items():
        records = list(pool.values())
        costs = evaluator.score(
            [instance_id] * len(records),
            np.stack([record['assignment'] for record in records]),
        )
        for record, proxy_cost in zip(records, costs):
            record['proxy_cost'] = float(proxy_cost)
        scored[active_count] = records
    return scored


def select_equal_budget_candidates(
    records: list[dict],
    budget: int,
    *,
    mandatory_assignment: np.ndarray | None = None,
) -> list[dict]:
    """
    从一个k的代理候选池选择固定数量且兼顾来源多样性的候选。

    输入：候选记录、真实评价预算和可选的MST强制候选。
    输出：去重后的等额候选列表。
    逻辑：依次保留MST、代理最佳、道路最佳、未覆盖子集最佳，再按代理成本补齐。
    """

    by_key = {
        tuple(int(value) for value in record['assignment']): record
        for record in records
    }
    selected: list[dict] = []
    selected_keys: set[tuple[int, ...]] = set()

    def add(record: dict, reason: str) -> None:
        """把未选记录加入结果并登记其入选原因。"""

        key = tuple(int(value) for value in record['assignment'])
        if key in selected_keys or len(selected) >= int(budget):
            return
        copied = dict(record)
        copied['selection_reason'] = reason
        selected.append(copied)
        selected_keys.add(key)

    if mandatory_assignment is not None:
        mandatory_key = tuple(int(value) for value in mandatory_assignment)
        if mandatory_key in by_key:
            add(by_key[mandatory_key], 'mst_mandatory')
    add(min(records, key=lambda item: float(item['proxy_cost'])), 'proxy_best')
    add(min(records, key=lambda item: float(item['road_cost'])), 'road_best')

    while len(selected) < int(budget):
        remaining = [
            item for item in records
            if tuple(int(value) for value in item['assignment'])
            not in selected_keys
        ]
        if not remaining:
            break
        covered_subsets = {
            tuple(int(value) for value in item['active_depots'])
            for item in selected
        }
        unseen = [
            item for item in remaining
            if tuple(int(value) for value in item['active_depots'])
            not in covered_subsets
        ]
        if unseen:
            add(
                min(unseen, key=lambda item: float(item['proxy_cost'])),
                'subset_coverage',
            )
        else:
            add(
                min(remaining, key=lambda item: float(item['proxy_cost'])),
                'proxy_fill',
            )
    if len(selected) != int(budget):
        raise RuntimeError(
            f'候选池只能提供{len(selected)}个唯一划分，无法满足预算{budget}'
        )
    return selected


def prepare_confirmation_tasks(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """
    为 E4b 新实例生成每k等额的真实评价任务。

    输入：E4b 命令行参数。
    输出：实例求解任务与实验清单。
    逻辑：使用i0020--i0039，MST计入其实际k的5个候选预算。
    """

    all_paths = sorted((Path(args.dataset_dir) / 'instances').glob('*.npz'))
    start = int(args.instance_start)
    selected_paths = all_paths[start:start + int(args.instance_count)]
    instances: dict[str, PartitionInstance] = {}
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
        prediction_batch_size=256,
    )
    tasks = []
    candidate_manifest = {}
    selection_manifest = {}
    for instance_index, (instance_path, record) in enumerate(
        zip(selected_paths, records)
    ):
        instance = instances[record.instance_id]
        mst_assignment = mst_assignments[instance.instance_id]
        pair_costs = np.asarray(record.pair_features[..., 6], dtype=np.float64)
        pools = build_equal_budget_pool(
            instance.instance_id,
            mst_assignment,
            pair_costs,
            instance.depot_count,
            evaluator,
            seed=int(args.seed) + instance_index * 10000000,
            search_restarts=int(args.search_restarts),
            local_rounds=int(args.local_rounds),
            neighbors_per_round=int(args.neighbors_per_round),
            minimum_pool_size=int(args.candidate_budget_per_k),
        )
        archive = {}
        _add_candidate(
            archive,
            mst_assignment,
            'mst',
            depot_count=instance.depot_count,
            source_metadata={'role': 'original_phase1_baseline'},
        )
        mst_active_count = len(set(int(value) for value in mst_assignment))
        instance_selection = {}
        for active_count in range(1, instance.depot_count + 1):
            selected = select_equal_budget_candidates(
                pools[active_count],
                int(args.candidate_budget_per_k),
                mandatory_assignment=(
                    mst_assignment if active_count == mst_active_count else None
                ),
            )
            instance_selection[str(active_count)] = []
            for rank, record_item in enumerate(selected):
                source = f'k{active_count}_equal_budget_{rank:02d}'
                metadata = {
                    'active_count': active_count,
                    'active_depots': record_item['active_depots'],
                    'selection_mode': 'equal_budget',
                    'selection_reason': record_item['selection_reason'],
                    'generators': record_item['generators'],
                    'pool_size': len(pools[active_count]),
                    'proxy_cost': float(record_item['proxy_cost']),
                    'road_cost': float(record_item['road_cost']),
                    'mst_changed_customers': int(
                        record_item['mst_changed_customers']
                    ),
                    'accepted_local_rounds': int(
                        record_item['accepted_local_rounds']
                    ),
                }
                _add_candidate(
                    archive,
                    record_item['assignment'],
                    source,
                    depot_count=instance.depot_count,
                    source_metadata=metadata,
                )
                instance_selection[str(active_count)].append({
                    'source': source,
                    **metadata,
                })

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
        selection_manifest[instance.instance_id] = instance_selection
        tasks.append({
            'stage': 'E4b-active-depot-confirmation',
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
        'stage': 'E4b-active-depot-confirmation',
        'experiment_label': 'E4b',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'prepared',
        'scope': (
            '固定未参与E4a的20个50客户验证实例；'
            '每k含MST在内恰好5个真实候选，观察最佳不代表全局最优。'
        ),
        'dataset_dir': str(args.dataset_dir),
        'target_run_dir': str(args.target_run_dir),
        'surrogate_checkpoint': str(args.surrogate_checkpoint),
        'instance_start': start,
        'instance_count': len(selected_paths),
        'diagnostic_instance_ids': [record.instance_id for record in records],
        'active_counts': list(range(1, 6)),
        'candidate_protocol': {
            'candidate_budget_per_k_including_mst': int(
                args.candidate_budget_per_k
            ),
            'all_depot_subsets_enumerated_for_proxy_pool': True,
            'search_restarts': int(args.search_restarts),
            'local_rounds': int(args.local_rounds),
            'neighbors_per_round': int(args.neighbors_per_round),
            'selection_order': [
                'mst_mandatory', 'proxy_best', 'road_best',
                'subset_coverage', 'proxy_fill',
            ],
        },
        'candidate_manifest': candidate_manifest,
        'selection_manifest': selection_manifest,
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


def run_confirmation(args: argparse.Namespace) -> dict:
    """并行执行 E4b 真实评价，并在每个实例结束后保存断点。"""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks, manifest = prepare_confirmation_tasks(args)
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
                item for item in manifest['instances']
                if item['instance_id'] != result['instance_id']
            ]
            manifest['instances'].append(result)
            manifest['instances'].sort(key=lambda item: item['instance_id'])
            _write_json(manifest_path, manifest)
            print(
                f'[E4b实例完成] {result["instance_id"]} / {result["status"]}',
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
    """解析参数并运行 E4b 等额活跃仓库确认实验。"""

    args = build_parser().parse_args()
    manifest = run_confirmation(args)
    print(
        f'E4b确认完成：状态={manifest["status"]}，'
        f'实例={len(manifest["instances"])}',
        flush=True,
    )


if __name__ == '__main__':
    main()
