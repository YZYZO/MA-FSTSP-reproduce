"""在原始无平衡约束下真实诊断十种 E2 结构和两个基础基线。"""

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
from src.phase1_e2_protocol import partition_diagnostics
from src.phase1_e2_reward_audit import AuditCandidate
from src.phase1_e2_target import (
    E2_METHOD_SPECS,
    FrozenPartitionCostEvaluator,
    load_feature_record,
    nearest_assignment,
)
from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


def build_parser() -> argparse.ArgumentParser:
    """构造 E3a 数据、模型、真实求解和续跑参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--target-run-dir', type=Path, required=True)
    parser.add_argument('--surrogate-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--instance-start', type=int, default=10)
    parser.add_argument('--instance-count', type=int, default=40)
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=[spec.key for spec in E2_METHOD_SPECS],
        default=[spec.key for spec in E2_METHOD_SPECS],
    )
    parser.add_argument('--parallel-instances', type=int, default=8)
    parser.add_argument('--set-tsp-time-limit', type=float, default=600.0)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--solver-seed', type=int, default=261212)
    parser.add_argument('--solver-workers', type=int, default=8)
    parser.add_argument('--solver-memory-mb', type=int, default=10000)
    parser.add_argument('--resume', action='store_true')
    return parser


def _add_candidate(
    archive: dict[tuple[int, ...], AuditCandidate],
    assignment: np.ndarray,
    source: str,
    *,
    depot_count: int,
    source_metadata: dict,
) -> None:
    """
    把来源合并到按完整分配去重的候选档案。

    输入：候选档案、分配、来源、仓库数和来源元数据。
    输出：无；原地新增候选或合并来源。
    逻辑：十种方法若输出相同划分，只真实求解一次并保留全部来源。
    """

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


def prepare_diagnostic_tasks(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """
    读取剩余策略验证实例并构造无约束真实评价任务。

    输入：E3a 命令行参数。
    输出：实例级普通字典任务和总清单。
    逻辑：使用现有单种子检查点预测，E3a 不重新训练也不加入平衡投影。
    """

    all_paths = sorted((Path(args.dataset_dir) / 'instances').glob('*.npz'))
    start = int(args.instance_start)
    selected_paths = all_paths[start:start + int(args.instance_count)]
    methods = list(args.methods)
    instances: dict[str, PartitionInstance] = {}
    records = []
    boundaries = {}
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

    evaluator = FrozenPartitionCostEvaluator(
        args.surrogate_checkpoint,
        instances,
        boundaries,
        device='cpu',
        prediction_batch_size=128,
    )
    tasks = []
    candidate_manifest = {}
    nominal_source_count = 2 + len(methods)
    for instance_path, record in zip(selected_paths, records):
        instance = instances[record.instance_id]
        archive: dict[tuple[int, ...], AuditCandidate] = {}
        mst_prediction = PartitionPrediction.load(
            Path(args.dataset_dir)
            / 'mst_baseline'
            / f'{instance.instance_id}.json'
        )
        _add_candidate(
            archive,
            np.asarray(mst_prediction.assignment, dtype=np.int64),
            'mst',
            depot_count=instance.depot_count,
            source_metadata={'role': 'original_phase1_baseline'},
        )
        _add_candidate(
            archive,
            nearest_assignment(record),
            'nearest',
            depot_count=instance.depot_count,
            source_metadata={'role': 'directed_road_nearest_baseline'},
        )
        for method in methods:
            prediction_path = (
                Path(args.target_run_dir)
                / 'methods'
                / method
                / 'validation_predictions'
                / instance.instance_id
                / 'prediction.json'
            )
            prediction = PartitionPrediction.load(prediction_path)
            _add_candidate(
                archive,
                np.asarray(prediction.assignment, dtype=np.int64),
                method,
                depot_count=instance.depot_count,
                source_metadata={
                    'prediction_path': str(prediction_path),
                    'training_seed': prediction.seed,
                    'adaptation_level': prediction.metadata.get(
                        'adaptation_level'
                    ),
                    'training_mode': prediction.metadata.get('training_mode'),
                },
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
            'stage': 'E3a-unconstrained-diagnostic',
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
        'stage': 'E3a-unconstrained-diagnostic',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'prepared',
        'scope': (
            '单训练种子、50客户策略验证集诊断；不是正式十论文排行榜。'
        ),
        'dataset_dir': str(args.dataset_dir),
        'target_run_dir': str(args.target_run_dir),
        'surrogate_checkpoint': str(args.surrogate_checkpoint),
        'surrogate_metadata': evaluator.checkpoint_metadata,
        'instance_start': start,
        'instance_count': len(selected_paths),
        'diagnostic_instance_ids': [
            instance.instance_id for instance in instances.values()
        ],
        'methods': methods,
        'baselines': ['mst', 'nearest'],
        'nominal_source_count_per_instance': nominal_source_count,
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


def run_diagnostic(args: argparse.Namespace) -> dict:
    """
    并行运行 E3a 真实诊断并持续保存实例状态。

    输入：完整 E3a 参数。
    输出：最终总清单。
    逻辑：实例间并行、实例内共享仓库组缓存，同一命令支持候选级续跑。
    """

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks, manifest = prepare_diagnostic_tasks(args)
    manifest_path = output_dir / 'diagnostic_manifest.json'
    _write_json(manifest_path, manifest)
    (output_dir / 'diagnostic_instance_ids.txt').write_text(
        '\n'.join(manifest['diagnostic_instance_ids']) + '\n',
        encoding='utf-8',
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
                f'[E3a实例完成] {result["instance_id"]} / {result["status"]}',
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
    """解析参数并运行 E3a 无约束诊断。"""

    args = build_parser().parse_args()
    manifest = run_diagnostic(args)
    print(
        f'E3a诊断完成：状态={manifest["status"]}，'
        f'实例={len(manifest["instances"])}',
        flush=True,
    )


if __name__ == '__main__':
    main()
