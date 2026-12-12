"""生成 E2c 平衡候选并真实审计共同约束投影的成本与代理排序。"""

from __future__ import annotations

import argparse
import json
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
    BalanceProtocol,
    assignment_change_fraction,
    balance_diagnostics,
    balanced_nearest_assignment,
    generate_feasible_neighbors,
    load_policy_models,
    predict_policy_logits,
    project_scores_to_balanced_assignment,
    repair_assignment_minimum_change,
)
from src.phase1_e2_reward_audit import AuditCandidate
from src.phase1_e2_target import (
    E2_METHOD_SPECS,
    FrozenPartitionCostEvaluator,
    load_feature_record,
)
from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


def build_parser() -> argparse.ArgumentParser:
    """
    构造 E2c 平衡试验参数。

    输入：无。
    输出：数据、检查点、约束、代理搜索、真实求解和输出参数解析器。
    逻辑：默认跳过已用于硬负样本的前5个验证实例，再审计后续5个实例。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--target-run-dir', type=Path, required=True)
    parser.add_argument('--surrogate-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--stage-name', default='E2c-balance-pilot')
    parser.add_argument('--instance-start', type=int, default=5)
    parser.add_argument('--instance-count', type=int, default=5)
    parser.add_argument('--balance-tolerance', type=float, default=0.5)
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=[spec.key for spec in E2_METHOD_SPECS],
        default=[spec.key for spec in E2_METHOD_SPECS],
        help='需要经过共同约束投影并真实评价的 E2 方法。',
    )
    parser.add_argument(
        '--omit-original-mst',
        action='store_true',
        help='省略已在其他协议中完成真实评价的 Original-MST。',
    )
    parser.add_argument('--seed', type=int, default=261211)
    parser.add_argument('--random-candidates', type=int, default=16)
    parser.add_argument('--local-rounds', type=int, default=8)
    parser.add_argument('--neighbors-per-round', type=int, default=32)
    parser.add_argument('--parallel-instances', type=int, default=5)
    parser.add_argument('--set-tsp-time-limit', type=float, default=600.0)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--solver-seed', type=int, default=261211)
    parser.add_argument('--solver-workers', type=int, default=8)
    parser.add_argument('--solver-memory-mb', type=int, default=10000)
    parser.add_argument('--resume', action='store_true')
    return parser


def _add_candidate(
    archive: dict[tuple[int, ...], AuditCandidate],
    assignment: np.ndarray,
    source: str,
    *,
    source_metadata: dict,
    protocol: BalanceProtocol,
) -> None:
    """
    把候选加入按完整分配去重的档案。

    输入：档案、分配、来源、来源诊断和平衡协议。
    输出：无；原地新增候选或合并来源。
    逻辑：同一划分只真实求解一次，但每种模型的投影修改比例分别保留。
    """

    key = tuple(int(value) for value in assignment)
    lower, upper = protocol.bounds(len(key))
    diagnostics = balance_diagnostics(
        key, protocol.depot_count, lower, upper
    )
    if key not in archive:
        archive[key] = AuditCandidate(
            candidate_id=f'candidate_{len(archive):02d}',
            assignment=key,
            sources=[source],
            metadata={
                'balance': diagnostics,
                'source_metadata': {source: dict(source_metadata)},
            },
        )
    else:
        candidate = archive[key]
        if source not in candidate.sources:
            candidate.sources.append(source)
        candidate.metadata.setdefault('source_metadata', {})[source] = dict(
            source_metadata
        )


def _search_constrained_teacher(
    instance_id: str,
    initial_assignments: list[np.ndarray],
    evaluator: FrozenPartitionCostEvaluator,
    *,
    depot_count: int,
    lower_bound: int,
    upper_bound: int,
    seed: int,
    local_rounds: int,
    neighbors_per_round: int,
) -> tuple[np.ndarray, float, dict]:
    """
    在平衡可行域内搜索冻结代理成本最低的教师划分。

    输入：实例、初始可行候选、代理、边界和邻域预算。
    输出：教师分配、代理成本和搜索诊断。
    逻辑：每轮仅接受严格降低代理成本的 relocate/swap 邻域最优项。
    """

    unique = list({tuple(int(value) for value in item): item for item in initial_assignments}.values())
    costs = evaluator.score(
        [instance_id] * len(unique), np.stack(unique)
    )
    best_index = int(np.argmin(costs))
    best = np.asarray(unique[best_index], dtype=np.int64)
    best_cost = float(costs[best_index])
    accepted_rounds = 0
    for round_index in range(int(local_rounds)):
        neighbors = generate_feasible_neighbors(
            best,
            depot_count=depot_count,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            seed=seed + round_index,
            candidate_count=neighbors_per_round,
        )
        neighbor_costs = evaluator.score(
            [instance_id] * len(neighbors), np.stack(neighbors)
        )
        candidate_index = int(np.argmin(neighbor_costs))
        if float(neighbor_costs[candidate_index]) < best_cost - 1e-8:
            best = np.asarray(neighbors[candidate_index], dtype=np.int64)
            best_cost = float(neighbor_costs[candidate_index])
            accepted_rounds += 1
    return best, best_cost, {
        'initial_candidate_count': len(unique),
        'accepted_local_rounds': accepted_rounds,
    }


def prepare_balance_tasks(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """
    构造五实例平衡候选、代理成本和真实求解任务。

    输入：E2c 参数。
    输出：实例级真实求解任务和总清单。
    逻辑：十种模型只读取 E2a 检查点，统一经过最小费用流，不在本轮重新训练。
    """

    all_paths = sorted((Path(args.dataset_dir) / 'instances').glob('*.npz'))
    selected_paths = all_paths[
        int(args.instance_start):int(args.instance_start) + int(args.instance_count)
    ]
    methods = list(getattr(args, 'methods', [spec.key for spec in E2_METHOD_SPECS]))
    instances = {}
    records = []
    boundaries = {}
    baselines = {}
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
        baselines[instance.instance_id] = np.asarray(
            PartitionPrediction.load(
                Path(args.dataset_dir)
                / 'mst_baseline'
                / f'{instance.instance_id}.json'
            ).assignment,
            dtype=np.int64,
        )

    models = load_policy_models(args.target_run_dir, methods, device='cpu')
    logits_by_method = predict_policy_logits(models, records, device='cpu')
    evaluator = FrozenPartitionCostEvaluator(
        args.surrogate_checkpoint,
        instances,
        boundaries,
        device='cpu',
        prediction_batch_size=128,
    )
    protocol = BalanceProtocol(
        depot_count=next(iter(instances.values())).depot_count,
        tolerance=float(args.balance_tolerance),
    )
    tasks = []
    candidate_manifest = {}
    for instance_index, (instance_path, record) in enumerate(
        zip(selected_paths, records)
    ):
        instance = instances[record.instance_id]
        lower, upper = protocol.bounds(instance.customer_count)
        pair_costs = np.asarray(record.pair_features[..., 6], dtype=np.float64)
        original_mst = baselines[instance.instance_id]
        mst_repair = repair_assignment_minimum_change(
            original_mst, pair_costs, lower, upper
        )
        nearest = balanced_nearest_assignment(pair_costs, lower, upper)
        archive: dict[tuple[int, ...], AuditCandidate] = {}
        if not getattr(args, 'omit_original_mst', False):
            _add_candidate(
                archive,
                original_mst,
                'original_mst',
                source_metadata={'changed_fraction': 0.0},
                protocol=protocol,
            )
        _add_candidate(
            archive,
            mst_repair,
            'mst_repair',
            source_metadata={
                'changed_fraction': assignment_change_fraction(
                    original_mst, mst_repair
                )
            },
            protocol=protocol,
        )
        _add_candidate(
            archive,
            nearest,
            'balanced_nearest',
            source_metadata={
                'changed_fraction_vs_mst': assignment_change_fraction(
                    original_mst, nearest
                )
            },
            protocol=protocol,
        )

        feasible_initial = [mst_repair, nearest]
        for method in methods:
            logits = logits_by_method[method][instance_index]
            projected = project_scores_to_balanced_assignment(
                logits, lower, upper
            )
            raw_prediction = np.asarray(
                PartitionPrediction.load(
                    Path(args.target_run_dir)
                    / 'methods'
                    / method
                    / 'validation_predictions'
                    / instance.instance_id
                    / 'prediction.json'
                ).assignment,
                dtype=np.int64,
            )
            _add_candidate(
                archive,
                projected,
                method,
                source_metadata={
                    'raw_group_sizes': np.bincount(
                        raw_prediction, minlength=instance.depot_count
                    ).astype(int).tolist(),
                    'projection_changed_fraction': assignment_change_fraction(
                        raw_prediction, projected
                    ),
                },
                protocol=protocol,
            )
            feasible_initial.append(projected)

        rng = np.random.default_rng(
            int(args.seed) + instance_index * 10000
        )
        pair_scale = max(float(np.std(pair_costs)), 1e-6)
        for _ in range(int(args.random_candidates)):
            noisy_scores = -pair_costs + rng.gumbel(
                0.0, pair_scale, size=pair_costs.shape
            )
            feasible_initial.append(
                project_scores_to_balanced_assignment(
                    noisy_scores, lower, upper
                )
            )
        teacher, teacher_cost, teacher_search = _search_constrained_teacher(
            instance.instance_id,
            feasible_initial,
            evaluator,
            depot_count=instance.depot_count,
            lower_bound=lower,
            upper_bound=upper,
            seed=int(args.seed) + instance_index * 10000 + 1000,
            local_rounds=args.local_rounds,
            neighbors_per_round=args.neighbors_per_round,
        )
        _add_candidate(
            archive,
            teacher,
            'constrained_teacher',
            source_metadata={
                **teacher_search,
                'search_proxy_cost': teacher_cost,
            },
            protocol=protocol,
        )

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
        tasks.append({
            'stage': str(getattr(args, 'stage_name', 'E2c-balance-pilot')),
            'baseline_source': 'mst_repair',
            'instance_path': str(instance_path),
            'graph_path': str(args.graph_path),
            'output_dir': str(args.output_dir),
            'candidates': candidate_manifest[instance.instance_id],
            'set_tsp_time_limit': float(args.set_tsp_time_limit),
            'relative_gap': float(args.relative_gap),
            'solver_seed': int(args.solver_seed),
            'solver_workers': int(args.solver_workers),
            'solver_memory_mb': int(args.solver_memory_mb),
            'resume': bool(args.resume),
        })

    manifest = {
        'schema_version': 1,
        'stage': str(getattr(args, 'stage_name', 'E2c-balance-pilot')),
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'prepared',
        'dataset_dir': str(args.dataset_dir),
        'target_run_dir': str(args.target_run_dir),
        'surrogate_checkpoint': str(args.surrogate_checkpoint),
        'surrogate_metadata': evaluator.checkpoint_metadata,
        'balance_protocol': protocol.to_dict(
            next(iter(instances.values())).customer_count
        ),
        'instance_start': int(args.instance_start),
        'instance_count': len(selected_paths),
        'audit_instance_ids': [
            instances[record.instance_id].instance_id for record in records
        ],
        'methods': methods,
        'omit_original_mst': bool(getattr(args, 'omit_original_mst', False)),
        'candidate_manifest': candidate_manifest,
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


def run_balance_pilot(args: argparse.Namespace) -> dict:
    """
    并行真实评价 E2c 平衡候选。

    输入：完整试验参数。
    输出：持续落盘并最终完成的试验清单。
    逻辑：实例间并行、实例内共享组缓存；重复命令按候选续跑。
    """

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    tasks, manifest = prepare_balance_tasks(args)
    manifest_path = Path(args.output_dir) / 'balance_pilot_manifest.json'
    _write_json(manifest_path, manifest)
    (Path(args.output_dir) / 'balance_audit_instance_ids.txt').write_text(
        '\n'.join(manifest['audit_instance_ids']) + '\n', encoding='utf-8'
    )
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
                f'[E2c实例完成] {result["instance_id"]} / {result["status"]}',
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
    """解析参数并运行 E2c 平衡约束试验。"""

    args = build_parser().parse_args()
    manifest = run_balance_pilot(args)
    print(
        f'E2c 平衡试验完成：状态={manifest["status"]}，'
        f'实例={len(manifest["instances"])}',
        flush=True,
    )


if __name__ == '__main__':
    main()
