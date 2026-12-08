"""生成 E2 目标场景训练与验证实例，并冻结统一目标协议。"""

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
from problem import prepare_manhattan_road_network, sample_multiagent_instances
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.phase1_e2_protocol import E2_OBJECTIVE_PROTOCOL, instance_signature, split_seed
from src.phase1_partition_benchmark import (
    PartitionInstance,
    PartitionPrediction,
    build_mst_assignment,
)


def build_parser() -> argparse.ArgumentParser:
    """
    构造 E2 数据准备参数。

    输入：无。
    输出：数据目录、训练/验证数量和主论文场景参数解析器。
    逻辑：首轮默认只生成 50 客户数据，后续可传入 50/100/150 混合规模。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--customer-sizes', nargs='+', type=int, default=[50])
    parser.add_argument('--train-instances-per-size', type=int, default=200)
    parser.add_argument('--validation-instances-per-size', type=int, default=50)
    parser.add_argument('--depot-count', type=int, default=5)
    parser.add_argument('--drone-count', type=int, default=3)
    parser.add_argument('--drone-limit', type=float, default=1.5)
    parser.add_argument('--drone-speed', type=float, default=1.6)
    parser.add_argument('--theta', nargs=2, type=float, default=[0.5, 0.5])
    parser.add_argument('--seed', type=int, default=261208)
    parser.add_argument('--resume', action='store_true')
    return parser


def _write_json(path: Path, payload: dict) -> None:
    """
    原子化写入 E2 数据清单。

    输入：目标路径和清单字典。
    输出：UTF-8 JSON 文件。
    逻辑：使用同目录临时文件替换，保证中断后仍可读取上一份完整清单。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + '.tmp')
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    temporary_path.replace(path)


def prepare_e2_data(args: argparse.Namespace) -> Path:
    """
    生成 E2 训练集、验证集及对应 MST 划分。

    输入：数据数量、随机种子和 MA-FSTSP 场景参数。
    输出：包含总清单的 E2 数据根目录。
    逻辑：路网距离只初始化一次，各切分使用独立随机流且禁止完整实例交叉重复。
    """

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    graph, distance, distance_stats = prepare_manhattan_road_network(args.graph_path)

    # 切分配置决定目录、实例标识前缀和独立随机流编号。
    split_specs = (
        ('train', int(args.train_instances_per_size), 0),
        ('validation', int(args.validation_instances_per_size), 1),
    )
    manifest = {
        'schema_version': 1,
        'stage': 'E2',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'building',
        'road_network': 'manhattan_1k',
        'graph_path': str(args.graph_path),
        'customer_sizes': [int(value) for value in args.customer_sizes],
        'depot_count': int(args.depot_count),
        'depot_sampling': '每个实例重新无放回抽取，与主论文实验程序一致',
        'drone_count': int(args.drone_count),
        'drone_limit': float(args.drone_limit),
        'drone_speed': float(args.drone_speed),
        'theta': [float(value) for value in args.theta],
        'base_seed': int(args.seed),
        'objective_protocol': E2_OBJECTIVE_PROTOCOL.to_dict(),
        'distance_stats': distance_stats,
        'splits': {},
    }
    manifest_path = output_dir / 'manifest.json'
    _write_json(manifest_path, manifest)

    # 完整节点序列签名只用于阻止训练/验证泄漏，不作为模型输入。
    seen_signatures: dict[tuple[str, ...], str] = {}
    for split_name, instances_per_size, split_index in split_specs:
        split_root = output_dir / split_name
        instance_dir = split_root / 'instances'
        baseline_dir = split_root / 'mst_baseline'
        instance_dir.mkdir(parents=True, exist_ok=True)
        baseline_dir.mkdir(parents=True, exist_ok=True)
        split_records = []

        for customer_size in args.customer_sizes:
            sampling_seed = split_seed(args.seed, split_index, customer_size)
            depot_instances, customer_instances = sample_multiagent_instances(
                graph,
                instances_per_size,
                args.depot_count,
                customer_size,
                seed=sampling_seed,
            )
            for instance_index, (depots, customers) in enumerate(
                zip(depot_instances, customer_instances)
            ):
                instance_id = (
                    f'manhattan_1k-e2-{split_name}-n{customer_size}-i{instance_index:04d}'
                )
                signature = instance_signature(depots, customers)
                if signature in seen_signatures:
                    raise RuntimeError(
                        f'完整实例重复：{instance_id} 与 {seen_signatures[signature]}'
                    )
                seen_signatures[signature] = instance_id

                instance_path = instance_dir / f'{instance_id}.npz'
                baseline_path = baseline_dir / f'{instance_id}.json'
                if not (args.resume and instance_path.exists() and baseline_path.exists()):
                    model = MultiAgentFlyingSidekickTSP(
                        graph,
                        depots,
                        customers,
                        distance,
                        args.drone_count,
                        limit=args.drone_limit,
                        speed=args.drone_speed,
                        theta=tuple(args.theta),
                    )
                    instance = PartitionInstance.from_model(
                        model,
                        instance_id,
                        metadata={
                            'stage': 'E2',
                            'split': split_name,
                            'customer_size': int(customer_size),
                            'instance_index': int(instance_index),
                            'sampling_seed': int(sampling_seed),
                        },
                    )
                    instance.save(instance_path)
                    mst_prediction = PartitionPrediction(
                        method='mst',
                        instance_id=instance_id,
                        assignment=build_mst_assignment(model),
                        seed=sampling_seed,
                        metadata={
                            'role': '同实例奖励归一化基线',
                            'empty_depots_allowed': True,
                        },
                    )
                    mst_prediction.validate(instance)
                    mst_prediction.save(baseline_path)

                split_records.append({
                    'instance_id': instance_id,
                    'customer_size': int(customer_size),
                    'sampling_seed': int(sampling_seed),
                })
                if len(split_records) % 25 == 0:
                    print(
                        f'[E2 数据] {split_name} 已完成 {len(split_records)} 个实例',
                        flush=True,
                    )

        manifest['splits'][split_name] = {
            'instances_per_size': int(instances_per_size),
            'instance_count': len(split_records),
            'instances': split_records,
        }
        _write_json(manifest_path, manifest)

    manifest['status'] = 'complete'
    manifest['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_json(manifest_path, manifest)
    return output_dir


def main() -> None:
    """解析参数并生成可供十种论文方法共用的 E2 数据。"""

    args = build_parser().parse_args()
    output_dir = prepare_e2_data(args)
    print(f'E2 数据已写入：{output_dir}', flush=True)


if __name__ == '__main__':
    main()
