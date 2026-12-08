"""用固定的原始 Phase 2+3 真实评价学习型方法输出的客户划分。"""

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

from config import MANHATTAN1k_GRAPH_PATH
from problem import prepare_manhattan_road_network
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.gancp_partition_search import Phase23Oracle
from src.phase1_e2_protocol import select_instance_paths
from src.phase1_partition_benchmark import (
    METHOD_BY_KEY,
    PartitionInstance,
    PartitionPrediction,
    evaluate_prediction,
)


def build_parser() -> argparse.ArgumentParser:
    """
    构造真实 Phase 2+3 复核参数。

    输入：无。
    输出：数据集、预测、求解协议和结果路径参数解析器。
    逻辑：正式默认取消单次 Set-TSP 时限，并固定单求解器随机性。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--prediction-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=list(METHOD_BY_KEY),
        default=list(METHOD_BY_KEY),
    )
    parser.add_argument(
        '--instance-limit',
        type=int,
        default=None,
        help='只复核排序后的前若干实例；省略表示复核全部实例。',
    )
    parser.add_argument('--set-tsp-time-limit', type=float, default=0.0)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--solver-seed', type=int, default=261206)
    parser.add_argument('--solver-workers', type=int, default=1)
    parser.add_argument('--solver-memory-mb', type=int, default=10000)
    parser.add_argument('--resume', action='store_true')
    return parser


def _json_default(value):
    """
    将 NumPy 对象转换成 JSON 原生类型。

    输入：json.dumps 无法直接编码的对象。
    输出：Python 标量或列表。
    逻辑：仅覆盖真实评价结果中实际出现的 NumPy 类型。
    """

    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'无法序列化类型：{type(value).__name__}')


def _write_json(path: Path, payload: dict) -> None:
    """
    原子化写入一份 UTF-8 JSON 结果。

    输入：目标路径和可序列化字典。
    输出：写入后的 JSON 文件。
    逻辑：先写同目录临时文件再替换，避免中断留下半个结果文件。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + '.tmp')
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding='utf-8',
    )
    temporary_path.replace(path)


def _configure_solver(args: argparse.Namespace) -> None:
    """
    设置所有方法共用的 Phase 2 Set-TSP 求解协议。

    输入：时限、gap、随机种子、线程和内存参数。
    输出：无；更新主论文模型的类级求解器配置。
    逻辑：时限小于等于零表示沿用 CP-SAT 无时限语义。
    """

    MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = args.set_tsp_time_limit
    MultiAgentFlyingSidekickTSP.SET_TSP_RELATIVE_GAP = args.relative_gap
    MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED = args.solver_seed
    MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS = args.solver_workers
    MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB = args.solver_memory_mb


def _new_instance_report(instance: PartitionInstance) -> dict:
    """
    创建一个可逐方法续跑的实例报告。

    输入：统一客户划分实例。
    输出：尚未包含方法评价的报告字典。
    逻辑：状态先置为 running，每完成一个方法就立即落盘。
    """

    return {
        'schema_version': 2,
        'instance_id': instance.instance_id,
        'customer_count': instance.customer_count,
        'depot_count': instance.depot_count,
        'evaluations': {},
        'status': 'running',
    }


def evaluate_all(args: argparse.Namespace) -> dict:
    """
    逐实例复核 MST 与指定论文方法的真实成本。

    输入：统一数据集、论文预测目录及固定求解协议。
    输出：总清单；每个实例另存详细路线结果。
    逻辑：同一实例共享 Phase23Oracle；续跑时按方法跳过已有完整结果。
    """

    _configure_solver(args)
    graph, distance, distance_stats = prepare_manhattan_road_network(args.graph_path)
    instance_paths = select_instance_paths(args.dataset_dir, args.instance_limit)
    summary = {
        'schema_version': 2,
        'started_at': datetime.now().isoformat(timespec='seconds'),
        'dataset_dir': str(args.dataset_dir),
        'prediction_dir': str(args.prediction_dir),
        'methods': list(args.methods),
        'instance_limit': args.instance_limit,
        'distance_stats': distance_stats,
        'solver_protocol': {
            'set_tsp_time_limit': args.set_tsp_time_limit,
            'relative_gap': args.relative_gap,
            'solver_seed': args.solver_seed,
            'solver_workers': args.solver_workers,
            'solver_memory_mb': args.solver_memory_mb,
        },
        'instances': [],
        'status': 'running',
    }
    summary_path = args.output_dir / 'exact_evaluation_manifest.json'
    _write_json(summary_path, summary)

    for instance_path in instance_paths:
        instance = PartitionInstance.load(instance_path)
        report_path = args.output_dir / 'instances' / f'{instance.instance_id}.json'
        if args.resume and report_path.exists():
            report = json.loads(report_path.read_text(encoding='utf-8'))
        else:
            report = _new_instance_report(instance)
        # 在首个耗时求解开始前落盘，使外部监控能够区分“尚未开始”和“正在求解”。
        _write_json(report_path, report)

        # 数据集保存的是规范化道路节点编号；重建原模型后才能调用原始 Phase 2+3。
        original_nodes = [int(value) for value in instance.node_ids]
        depots = original_nodes[:instance.depot_count]
        customers = original_nodes[instance.depot_count:]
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
        oracle = Phase23Oracle(model)

        # MST 始终先算；论文方法顺序由命令行决定，可把预计较慢的方法排在最后。
        prediction_paths = {
            'mst': args.dataset_dir / 'mst_baseline' / f'{instance.instance_id}.json',
            **{
                key: args.prediction_dir / key / instance.instance_id / 'prediction.json'
                for key in args.methods
            },
        }
        for method, prediction_path in prediction_paths.items():
            previous = report['evaluations'].get(method, {})
            if args.resume and previous.get('status') == 'complete':
                print(
                    f'[真实复核跳过] {instance.instance_id} / {method} 已完成',
                    flush=True,
                )
                continue
            if not prediction_path.exists():
                report['evaluations'][method] = {
                    'status': 'missing',
                    'prediction': str(prediction_path),
                }
                _write_json(report_path, report)
                continue
            prediction = PartitionPrediction.load(prediction_path)
            print(f'[真实复核开始] {instance.instance_id} / {method}', flush=True)
            try:
                exact = evaluate_prediction(oracle, instance, prediction)
            except Exception as error:
                # 单个划分超时后未找到可行解或触发求解错误时，保留失败并继续其他方法。
                report['evaluations'][method] = {
                    'status': 'failed',
                    'error_type': type(error).__name__,
                    'error_message': str(error),
                    'prediction': str(prediction_path),
                }
                _write_json(report_path, report)
                print(
                    f'[真实复核失败] {instance.instance_id} / {method}: '
                    f'{type(error).__name__}: {error}',
                    flush=True,
                )
                continue
            report['evaluations'][method] = {'status': 'complete', **exact}
            _write_json(report_path, report)
            print(
                f'[真实复核方法完成] {instance.instance_id} / {method}，'
                f'成本={exact["cost"]:.6f}，耗时={exact["elapsed_seconds"]:.1f}s',
                flush=True,
            )

        mst_cost = report['evaluations'].get('mst', {}).get('cost')
        if mst_cost is not None:
            for evaluation in report['evaluations'].values():
                if evaluation.get('status') == 'complete':
                    evaluation['relative_cost_vs_mst'] = (
                        float(evaluation['cost']) / float(mst_cost) - 1.0
                    )
        has_missing_prediction = any(
            evaluation.get('status') != 'complete'
            for evaluation in report['evaluations'].values()
        )
        report['status'] = 'complete_with_incomplete' if has_missing_prediction else 'complete'
        _write_json(report_path, report)
        summary['instances'].append({
            'instance_id': instance.instance_id,
            'report': str(report_path),
            'status': report['status'],
        })
        _write_json(summary_path, summary)
        print(f'[真实复核完成] {instance.instance_id}', flush=True)

    summary['status'] = 'complete'
    summary['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_json(summary_path, summary)
    return summary


def main() -> None:
    """解析参数并执行统一真实成本评价。"""

    args = build_parser().parse_args()
    evaluate_all(args)
    print(f'真实评价清单：{args.output_dir / "exact_evaluation_manifest.json"}', flush=True)


if __name__ == '__main__':
    main()
