"""生成十种第一阶段划分方法共用的 MA-FSTSP 实例文件。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from problem import prepare_manhattan_road_network, sample_multiagent_instances
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.phase1_partition_benchmark import (
    PartitionInstance,
    PartitionPrediction,
    build_mst_assignment,
)


def build_parser() -> argparse.ArgumentParser:
    """
    构造统一第一阶段数据集的命令行参数。

    输入：无。
    输出：包含地图、规模、实例数和主论文问题参数的解析器。
    逻辑：正式默认值与原论文 Manhattan 中型场景保持一致。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--run-name', default='phase1-ten-method-benchmark')
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--customer-sizes', nargs='+', type=int, default=[50, 100, 150])
    parser.add_argument('--instances-per-size', type=int, default=50)
    parser.add_argument('--depot-count', type=int, default=5)
    parser.add_argument('--drone-count', type=int, default=3)
    parser.add_argument('--drone-limit', type=float, default=1.5)
    parser.add_argument('--drone-speed', type=float, default=1.6)
    parser.add_argument('--theta', nargs=2, type=float, default=[0.5, 0.5])
    parser.add_argument('--seed', type=int, default=261206)
    parser.add_argument('--resume', action='store_true')
    return parser


def _write_json(path: Path, payload: dict) -> None:
    """
    将实验清单或基线结果写为 UTF-8 JSON。

    输入：目标路径和可序列化字典。
    输出：格式化 JSON 文件。
    逻辑：统一 ensure_ascii=False，便于直接阅读中文协议说明。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def build_dataset(args: argparse.Namespace) -> Path:
    """
    生成全部规模的统一输入和 MST 第一阶段基线。

    输入：已解析的实验参数。
    输出：本次数据集根目录。
    逻辑：每个规模独立按固定种子采样；仓库与客户均随实例重新抽取。
    """

    output_dir = args.output_dir or RESULTS_DIR / 'phase1_partition_benchmark' / args.run_name
    output_dir = Path(output_dir)
    instance_dir = output_dir / 'instances'
    baseline_dir = output_dir / 'mst_baseline'
    instance_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        'schema_version': 1,
        'run_name': args.run_name,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'road_network': 'manhattan_1k',
        'graph_path': str(args.graph_path),
        'customer_sizes': [int(value) for value in args.customer_sizes],
        'instances_per_size': int(args.instances_per_size),
        'depot_count': int(args.depot_count),
        'depot_sampling': '每个实例重新无放回随机抽取，与原论文一致',
        'drone_count': int(args.drone_count),
        'drone_limit': float(args.drone_limit),
        'drone_speed': float(args.drone_speed),
        'theta': [float(value) for value in args.theta],
        'seed': int(args.seed),
        'status': 'building',
        'instances': [],
    }
    manifest_path = output_dir / 'manifest.json'
    _write_json(manifest_path, manifest)

    graph, distance, distance_stats = prepare_manhattan_road_network(args.graph_path)
    for customer_size in args.customer_sizes:
        depot_instances, customer_instances = sample_multiagent_instances(
            graph,
            args.instances_per_size,
            args.depot_count,
            customer_size,
            seed=args.seed + customer_size,
        )
        for instance_index, (depots, customers) in enumerate(
            zip(depot_instances, customer_instances)
        ):
            instance_id = f'manhattan_1k-n{customer_size}-i{instance_index:03d}'
            instance_path = instance_dir / f'{instance_id}.npz'
            baseline_path = baseline_dir / f'{instance_id}.json'
            if args.resume and instance_path.exists() and baseline_path.exists():
                manifest['instances'].append(instance_id)
                continue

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
                    'customer_size': int(customer_size),
                    'instance_index': int(instance_index),
                    'sampling_seed': int(args.seed + customer_size),
                    'distance_stats': distance_stats,
                },
            )
            instance.save(instance_path)
            mst_prediction = PartitionPrediction(
                method='mst',
                instance_id=instance_id,
                assignment=build_mst_assignment(model),
                seed=args.seed + customer_size,
                metadata={'role': '主论文第一阶段基线，尚未执行 Phase 2+3'},
            )
            mst_prediction.validate(instance)
            mst_prediction.save(baseline_path)
            manifest['instances'].append(instance_id)
            _write_json(manifest_path, manifest)
            print(
                f'[完成] {instance_id}，仓库={args.depot_count}，客户={customer_size}',
                flush=True,
            )

    manifest['status'] = 'complete'
    manifest['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_json(manifest_path, manifest)
    return output_dir


def main() -> None:
    """解析参数并生成可直接交付给十个独立环境的实验数据集。"""

    args = build_parser().parse_args()
    output_dir = build_dataset(args)
    print(f'数据集已写入：{output_dir}', flush=True)


if __name__ == '__main__':
    main()
