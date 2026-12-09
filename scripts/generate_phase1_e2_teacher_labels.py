"""用冻结成本代理搜索 E2 监督方法共用的客户划分伪标签。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_e2_protocol import partition_diagnostics
from src.phase1_e2_target import (
    FrozenPartitionCostEvaluator,
    generate_initial_candidates,
    load_feature_record,
    local_search_candidates,
)
from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


def build_parser() -> argparse.ArgumentParser:
    """构造代理教师搜索参数；输入为空，输出命令行解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--feature-cache-dir', type=Path, required=True)
    parser.add_argument('--surrogate-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', default=['train', 'validation'])
    parser.add_argument('--seed', type=int, default=261209)
    parser.add_argument('--perturbations', type=int, default=24)
    parser.add_argument('--local-rounds', type=int, default=12)
    parser.add_argument('--candidates-per-round', type=int, default=32)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prediction-batch-size', type=int, default=128)
    parser.add_argument('--resume', action='store_true')
    return parser


def _write_json(path: Path, payload: dict) -> None:
    """原子化写入一份代理教师标签或运行清单。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def _deduplicate_candidates(candidates) -> list[tuple[str, np.ndarray]]:
    """按完整分配向量去重候选；输入带来源候选，输出保留首次来源的列表。"""

    unique = {}
    for source, assignment in candidates:
        key = tuple(int(value) for value in assignment)
        unique.setdefault(key, (source, np.asarray(assignment, dtype=np.int64)))
    return list(unique.values())


def load_e2_inputs(dataset_dir: Path, feature_cache_dir: Path, splits: list[str]):
    """
    加载教师搜索需要的统一实例、边界规模和缓存特征。

    输入：E2 数据、特征缓存目录和切分名称。
    输出：按实例标识索引的三个映射以及每个切分的有序标识。
    逻辑：模型输入和成本代理共用同一实例身份，避免标签错配。
    """

    instances = {}
    records = {}
    split_ids = {}
    for split in splits:
        identifiers = []
        for instance_path in sorted((dataset_dir / split / 'instances').glob('*.npz')):
            instance = PartitionInstance.load(instance_path)
            feature_path = feature_cache_dir / split / f'{instance.instance_id}.npz'
            record = load_feature_record(feature_path)
            instances[instance.instance_id] = instance
            records[instance.instance_id] = record
            identifiers.append(instance.instance_id)
        split_ids[split] = identifiers
    boundary_sizes = {
        instance_id: record.boundary_sizes for instance_id, record in records.items()
    }
    return instances, records, boundary_sizes, split_ids


def generate_teacher_labels(args: argparse.Namespace) -> dict:
    """
    为训练和验证实例搜索冻结代理成本最低的伪标签。

    输入：统一数据、冻结代理和随机邻域预算。
    输出：完整运行清单；每个实例另存一份标签 JSON。
    逻辑：均衡只作为候选来源，搜索空间允许空仓库，最终选择只比较代理总成本。
    """

    instances, records, boundary_sizes, split_ids = load_e2_inputs(
        args.dataset_dir, args.feature_cache_dir, list(args.splits)
    )
    evaluator = FrozenPartitionCostEvaluator(
        args.surrogate_checkpoint,
        instances,
        boundary_sizes,
        device=args.device,
        prediction_batch_size=args.prediction_batch_size,
    )
    manifest = {
        'schema_version': 1,
        'stage': 'E2-surrogate-teacher-search',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'dataset_dir': str(args.dataset_dir),
        'feature_cache_dir': str(args.feature_cache_dir),
        'surrogate_checkpoint': str(args.surrogate_checkpoint),
        'surrogate_metadata': evaluator.checkpoint_metadata,
        'seed': int(args.seed),
        'perturbations': int(args.perturbations),
        'local_rounds': int(args.local_rounds),
        'candidates_per_round': int(args.candidates_per_round),
        'splits': {},
        'status': 'running',
    }
    manifest_path = Path(args.output_dir) / 'manifest.json'
    _write_json(manifest_path, manifest)

    for split_index, split in enumerate(args.splits):
        completed = []
        for instance_index, instance_id in enumerate(split_ids[split]):
            label_path = Path(args.output_dir) / split / f'{instance_id}.json'
            if args.resume and label_path.exists():
                previous = json.loads(label_path.read_text(encoding='utf-8'))
                if previous.get('status') == 'complete':
                    completed.append(instance_id)
                    continue

            instance = instances[instance_id]
            baseline_path = (
                Path(args.dataset_dir) / split / 'mst_baseline' / f'{instance_id}.json'
            )
            mst_prediction = PartitionPrediction.load(baseline_path)
            search_seed = int(args.seed + split_index * 1_000_000 + instance_index)
            candidates = _deduplicate_candidates(
                generate_initial_candidates(
                    records[instance_id],
                    mst_prediction.assignment,
                    seed=search_seed,
                    perturbations=args.perturbations,
                )
            )
            initial_assignments = np.stack([assignment for _, assignment in candidates])
            initial_costs = evaluator.score(
                [instance_id] * len(candidates), initial_assignments
            )
            best_index = int(np.argmin(initial_costs))
            best_source = candidates[best_index][0]
            best_assignment = candidates[best_index][1]
            best_cost = float(initial_costs[best_index])
            mst_cost = float(
                evaluator.score(
                    [instance_id], np.asarray([mst_prediction.assignment], dtype=np.int64)
                )[0]
            )
            accepted_rounds = 0
            for round_index in range(int(args.local_rounds)):
                neighbors = local_search_candidates(
                    best_assignment,
                    depot_count=instance.depot_count,
                    seed=search_seed + 10_000 + round_index,
                    candidate_count=args.candidates_per_round,
                )
                neighbor_costs = evaluator.score(
                    [instance_id] * len(neighbors), np.stack(neighbors)
                )
                candidate_index = int(np.argmin(neighbor_costs))
                candidate_cost = float(neighbor_costs[candidate_index])
                if candidate_cost < best_cost - 1e-8:
                    best_cost = candidate_cost
                    best_assignment = neighbors[candidate_index]
                    best_source = f'local_round_{round_index + 1}'
                    accepted_rounds += 1

            payload = {
                'schema_version': 1,
                'status': 'complete',
                'instance_id': instance_id,
                'split': split,
                'teacher_assignment': [int(value) for value in best_assignment],
                'teacher_predicted_cost': best_cost,
                'mst_predicted_cost': mst_cost,
                'relative_improvement_vs_mst': float((mst_cost - best_cost) / mst_cost),
                'teacher_source': best_source,
                'initial_candidate_count': len(candidates),
                'accepted_local_rounds': accepted_rounds,
                'diagnostics': partition_diagnostics(
                    best_assignment, instance.depot_count
                ),
                'search_seed': search_seed,
            }
            _write_json(label_path, payload)
            completed.append(instance_id)
            print(
                f'[E2 教师] {split} {instance_index + 1}/{len(split_ids[split])} '
                f'improvement={payload["relative_improvement_vs_mst"]:.4%}',
                flush=True,
            )
            manifest['splits'][split] = {
                'expected': len(split_ids[split]),
                'completed': len(completed),
            }
            _write_json(manifest_path, manifest)

        manifest['splits'][split] = {
            'expected': len(split_ids[split]),
            'completed': len(completed),
        }

    manifest['status'] = 'complete'
    manifest['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    """解析参数并生成监督方法共用的代理教师标签。"""

    args = build_parser().parse_args()
    manifest = generate_teacher_labels(args)
    print(f'E2 教师搜索完成：{manifest["splits"]}', flush=True)


if __name__ == '__main__':
    main()
