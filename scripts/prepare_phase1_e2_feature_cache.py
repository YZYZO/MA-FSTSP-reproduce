"""为 E2 目标场景训练预计算策略输入与客户边界规模。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH
from problem import prepare_manhattan_road_network
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.phase1_e2_target import build_policy_features, save_feature_record
from src.phase1_partition_benchmark import PartitionInstance


def build_parser() -> argparse.ArgumentParser:
    """构造 E2 特征缓存参数；输入为空，输出命令行解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--splits', nargs='+', default=['train', 'validation'])
    parser.add_argument('--resume', action='store_true')
    return parser


def _write_json(path: Path, payload: dict) -> None:
    """原子化写入 UTF-8 JSON 清单。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def prepare_feature_cache(args: argparse.Namespace) -> dict:
    """
    预计算全部实例的策略张量和代理所需边界规模。

    输入：E2 数据目录、固定路网和输出目录。
    输出：缓存清单字典。
    逻辑：每个实例只构造一次候选边界，十种训练任务共享结果，避免重复扫描路网。
    """

    graph, distance, distance_stats = prepare_manhattan_road_network(args.graph_path)
    manifest = {
        'schema_version': 1,
        'stage': 'E2-target-feature-cache',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'dataset_dir': str(args.dataset_dir),
        'graph_path': str(args.graph_path),
        'distance_stats': distance_stats,
        'splits': {},
        'status': 'building',
    }
    manifest_path = Path(args.output_dir) / 'manifest.json'
    _write_json(manifest_path, manifest)

    for split in args.splits:
        input_paths = sorted((Path(args.dataset_dir) / split / 'instances').glob('*.npz'))
        output_split = Path(args.output_dir) / split
        records = []
        for index, instance_path in enumerate(input_paths, start=1):
            instance = PartitionInstance.load(instance_path)
            output_path = output_split / f'{instance.instance_id}.npz'
            if not (args.resume and output_path.exists()):
                node_ids = [int(value) for value in instance.node_ids]
                depots = node_ids[:instance.depot_count]
                customers = node_ids[instance.depot_count:]
                model = MultiAgentFlyingSidekickTSP(
                    graph,
                    depots,
                    customers,
                    distance,
                    instance.drone_count,
                    limit=instance.drone_limit,
                    speed=instance.drone_speed,
                    theta=instance.theta,
                )
                boundary_sets = model.get_boundary_convex_sets(instance.theta[0])
                boundary_sizes = [max(1, len(boundary_sets[customer])) for customer in customers]
                save_feature_record(
                    output_path,
                    build_policy_features(instance, boundary_sizes),
                )
            records.append(instance.instance_id)
            if index % 25 == 0 or index == len(input_paths):
                print(f'[E2 特征] {split} {index}/{len(input_paths)}', flush=True)
        manifest['splits'][split] = {
            'instance_count': len(records),
            'instance_ids': records,
        }
        _write_json(manifest_path, manifest)

    manifest['status'] = 'complete'
    manifest['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    """解析参数并构建 E2 共享特征缓存。"""

    args = build_parser().parse_args()
    manifest = prepare_feature_cache(args)
    print(
        'E2 特征缓存完成：'
        + ', '.join(f'{key}={value["instance_count"]}' for key, value in manifest['splits'].items()),
        flush=True,
    )


if __name__ == '__main__':
    main()
