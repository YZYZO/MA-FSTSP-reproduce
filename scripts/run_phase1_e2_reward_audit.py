"""真实复核 E2 极端分区，诊断代理排序反转并导出硬负样本。"""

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
from problem import prepare_manhattan_road_network
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.gancp_partition_search import Phase23Oracle
from src.phase1_e2_protocol import select_instance_paths
from src.phase1_e2_reward_audit import (
    AuditCandidate,
    build_reward_audit_candidates,
    group_sizes,
    save_hard_negative_npz,
    summarize_solver_quality,
)
from src.phase1_e2_target import FrozenPartitionCostEvaluator, load_feature_record
from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


def build_parser() -> argparse.ArgumentParser:
    """
    构造 E2 奖励审计参数。

    输入：无。
    输出：数据、E2 结果、代理、真实求解预算和输出参数解析器。
    逻辑：默认审计 5 个验证实例，并以实例级多进程共享 128 核服务器。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--target-run-dir', type=Path, required=True)
    parser.add_argument('--surrogate-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--instance-limit', type=int, default=5)
    parser.add_argument('--paper-methods', nargs='+', default=['glop', 'ncc'])
    parser.add_argument('--parallel-instances', type=int, default=5)
    parser.add_argument('--set-tsp-time-limit', type=float, default=600.0)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--solver-seed', type=int, default=261210)
    parser.add_argument('--solver-workers', type=int, default=8)
    parser.add_argument('--solver-memory-mb', type=int, default=10000)
    parser.add_argument('--resume', action='store_true')
    return parser


def _json_default(value):
    """把 NumPy 标量和数组转换成 JSON 原生类型。"""

    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'无法序列化类型：{type(value).__name__}')


def _write_json(path: Path, payload: dict) -> None:
    """原子化写入 UTF-8 JSON；输入路径和字典，输出完整报告文件。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding='utf-8',
    )
    temporary.replace(path)


def _configure_solver(task: dict) -> None:
    """把任务中的固定求解预算写入主问题类级配置。"""

    MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = task['set_tsp_time_limit']
    MultiAgentFlyingSidekickTSP.SET_TSP_RELATIVE_GAP = task['relative_gap']
    MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED = task['solver_seed']
    MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS = task['solver_workers']
    MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB = task['solver_memory_mb']


def _restore_group_cache(oracle: Phase23Oracle, report: dict) -> None:
    """
    从已完成候选恢复仓库组缓存。

    输入：新建真实评价器和断点报告。
    输出：无；原地恢复可复用组结果。
    逻辑：避免续跑时再次求解已完成候选中出现过的相同仓库客户组。
    """

    city_to_index = {
        int(city): index for index, city in enumerate(oracle.model.cities)
    }
    for evaluation in report.get('evaluations', {}).values():
        if evaluation.get('status') != 'complete':
            continue
        for group in evaluation.get('groups', []):
            customers = tuple(
                sorted(city_to_index[int(city)] for city in group.get('customers', []))
            )
            oracle.group_cache[(int(group['depot_index']), customers)] = group


def _new_instance_report(instance: PartitionInstance, candidates: list[dict], task: dict) -> dict:
    """创建单实例可续跑报告；输入实例、候选和协议，输出 running 状态字典。"""

    return {
        'schema_version': 1,
        'stage': str(task.get('stage', 'E2-reward-audit')),
        'instance_id': instance.instance_id,
        'customer_count': instance.customer_count,
        'depot_count': instance.depot_count,
        'candidates': candidates,
        'solver_protocol': {
            'set_tsp_time_limit': task['set_tsp_time_limit'],
            'relative_gap': task['relative_gap'],
            'solver_seed': task['solver_seed'],
            'solver_workers': task['solver_workers'],
            'solver_memory_mb': task['solver_memory_mb'],
        },
        'evaluations': {},
        'status': 'running',
    }


def _hard_negative_path(output_dir: Path, instance_id: str, evaluation: dict) -> Path:
    """生成稳定硬负样本路径；输入输出根、实例和评价，输出 NPZ 路径。"""

    primary_source = str(evaluation['sources'][0]).replace('/', '_')
    name = f'{instance_id}__{evaluation["candidate_id"]}__{primary_source}.npz'
    return Path(output_dir) / 'hard_negative_dataset' / name


def _export_completed_candidate(
    output_dir: Path,
    instance: PartitionInstance,
    model,
    oracle: Phase23Oracle,
    evaluation: dict,
) -> None:
    """把一个完整真实评价写成兼容成本代理的 NPZ 硬负样本。"""

    path = _hard_negative_path(output_dir, instance.instance_id, evaluation)
    save_hard_negative_npz(
        path,
        source_instance_id=instance.instance_id,
        partition_name=(
            f'{evaluation["candidate_id"]}__{evaluation["sources"][0]}'
        ),
        model=model,
        oracle=oracle,
        exact=evaluation,
        audit_metadata={
            'candidate_id': evaluation['candidate_id'],
            'sources': evaluation['sources'],
            'proxy_cost': evaluation['proxy_cost'],
            'solver_quality': evaluation['solver_quality'],
            'candidate_metadata': evaluation.get('candidate_metadata', {}),
            'role': 'reward_audit_hard_negative',
        },
    )


def _evaluate_instance_task(task: dict) -> dict:
    """
    在独立进程中真实评价一个实例的全部去重候选。

    输入：只含普通列表、标量和路径字符串的任务字典。
    输出：实例状态、候选完成数和报告路径。
    逻辑：同实例候选共享 Phase23Oracle 组缓存，每完成一个候选立即保存并导出 NPZ。
    """

    _configure_solver(task)
    graph, distance, _ = prepare_manhattan_road_network(Path(task['graph_path']))
    instance = PartitionInstance.load(Path(task['instance_path']))
    original_nodes = [int(value) for value in instance.node_ids]
    model = MultiAgentFlyingSidekickTSP(
        graph,
        np.asarray(original_nodes[:instance.depot_count], dtype=np.int64),
        np.asarray(original_nodes[instance.depot_count:], dtype=np.int64),
        distance,
        instance.drone_count,
        limit=instance.drone_limit,
        speed=instance.drone_speed,
        theta=instance.theta,
    )
    oracle = Phase23Oracle(model)
    output_dir = Path(task['output_dir'])
    report_path = output_dir / 'instances' / f'{instance.instance_id}.json'
    if task['resume'] and report_path.exists():
        report = json.loads(report_path.read_text(encoding='utf-8'))
    else:
        report = _new_instance_report(instance, task['candidates'], task)
    _write_json(report_path, report)
    _restore_group_cache(oracle, report)

    for candidate in task['candidates']:
        candidate_id = candidate['candidate_id']
        previous = report['evaluations'].get(candidate_id, {})
        if task['resume'] and previous.get('status') == 'complete':
            if task.get('export_hard_negatives', True):
                _export_completed_candidate(
                    output_dir, instance, model, oracle, previous
                )
            print(
                f'[奖励审计跳过] {instance.instance_id} / {candidate_id} 已完成',
                flush=True,
            )
            continue

        prediction = PartitionPrediction(
            method='e2_reward_audit',
            instance_id=instance.instance_id,
            assignment=[int(value) for value in candidate['assignment']],
            seed=task['solver_seed'],
            metadata={'sources': candidate['sources']},
        )
        prediction.validate(instance)
        print(
            f'[奖励审计开始] {instance.instance_id} / {candidate_id} '
            f'sources={candidate["sources"]}',
            flush=True,
        )
        try:
            exact = oracle.evaluate(prediction.assignment)
            evaluation = {
                'status': 'complete',
                'candidate_id': candidate_id,
                'sources': candidate['sources'],
                'proxy_cost': float(candidate['proxy_cost']),
                'candidate_metadata': dict(candidate.get('metadata', {})),
                'group_sizes': group_sizes(
                    prediction.assignment, instance.depot_count
                ),
                **exact,
            }
            evaluation['solver_quality'] = summarize_solver_quality(
                evaluation['groups']
            )
            report['evaluations'][candidate_id] = evaluation
            _write_json(report_path, report)
            if task.get('export_hard_negatives', True):
                _export_completed_candidate(
                    output_dir, instance, model, oracle, evaluation
                )
            print(
                f'[奖励审计完成] {instance.instance_id} / {candidate_id} '
                f'proxy={candidate["proxy_cost"]:.6f} exact={exact["cost"]:.6f}',
                flush=True,
            )
        except Exception as error:
            report['evaluations'][candidate_id] = {
                'status': 'failed',
                'candidate_id': candidate_id,
                'sources': candidate['sources'],
                'proxy_cost': float(candidate['proxy_cost']),
                'candidate_metadata': dict(candidate.get('metadata', {})),
                'assignment': [int(value) for value in candidate['assignment']],
                'error_type': type(error).__name__,
                'error_message': str(error),
            }
            _write_json(report_path, report)
            print(
                f'[奖励审计失败] {instance.instance_id} / {candidate_id}: '
                f'{type(error).__name__}: {error}',
                flush=True,
            )

    baseline_source = str(task.get('baseline_source', 'mst'))
    baseline = next(
        (
            value
            for value in report['evaluations'].values()
            if value.get('status') == 'complete'
            and baseline_source in value.get('sources', [])
        ),
        None,
    )
    if baseline is not None:
        for evaluation in report['evaluations'].values():
            if evaluation.get('status') != 'complete':
                continue
            evaluation['proxy_relative_improvement_vs_mst'] = (
                float(baseline['proxy_cost']) - float(evaluation['proxy_cost'])
            ) / float(baseline['proxy_cost'])
            evaluation['exact_relative_improvement_vs_mst'] = (
                float(baseline['cost']) - float(evaluation['cost'])
            ) / float(baseline['cost'])
            evaluation['ranking_reversal_vs_mst'] = bool(
                (evaluation['proxy_relative_improvement_vs_mst'] > 0)
                != (evaluation['exact_relative_improvement_vs_mst'] > 0)
            )

    complete_count = sum(
        value.get('status') == 'complete'
        for value in report['evaluations'].values()
    )
    failed_count = len(task['candidates']) - complete_count
    report['status'] = 'complete' if failed_count == 0 else 'complete_with_failures'
    report['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_json(report_path, report)
    return {
        'instance_id': instance.instance_id,
        'status': report['status'],
        'candidate_count': len(task['candidates']),
        'complete_count': complete_count,
        'failed_count': failed_count,
        'report': str(report_path),
    }


def prepare_audit_tasks(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """
    选择实例、去重候选并用冻结代理补充预测成本。

    输入：命令行参数。
    输出：实例级进程任务和审计总清单。
    逻辑：代理只在父进程加载一次；真实进程任务不携带 PyTorch 模型。
    """

    instance_paths = select_instance_paths(args.dataset_dir, args.instance_limit)
    instances = {}
    boundaries = {}
    candidates_by_instance: dict[str, list[AuditCandidate]] = {}
    for instance_path in instance_paths:
        instance = PartitionInstance.load(instance_path)
        instances[instance.instance_id] = instance
        record = load_feature_record(
            Path(args.target_run_dir)
            / 'feature_cache'
            / 'validation'
            / f'{instance.instance_id}.npz'
        )
        boundaries[instance.instance_id] = record.boundary_sizes
        candidates_by_instance[instance.instance_id] = build_reward_audit_candidates(
            instance,
            args.dataset_dir,
            args.target_run_dir,
            paper_methods=args.paper_methods,
        )

    evaluator = FrozenPartitionCostEvaluator(
        args.surrogate_checkpoint,
        instances,
        boundaries,
        device='cpu',
        prediction_batch_size=128,
    )
    tasks = []
    for instance_path in instance_paths:
        instance = PartitionInstance.load(instance_path)
        candidates = candidates_by_instance[instance.instance_id]
        proxy_costs = evaluator.score(
            [instance.instance_id] * len(candidates),
            np.asarray([candidate.assignment for candidate in candidates], dtype=np.int64),
        )
        for candidate, proxy_cost in zip(candidates, proxy_costs):
            candidate.proxy_cost = float(proxy_cost)
        task = {
            'instance_path': str(instance_path),
            'graph_path': str(args.graph_path),
            'output_dir': str(args.output_dir),
            'candidates': [candidate.to_dict() for candidate in candidates],
            'set_tsp_time_limit': float(args.set_tsp_time_limit),
            'relative_gap': float(args.relative_gap),
            'solver_seed': int(args.solver_seed),
            'solver_workers': int(args.solver_workers),
            'solver_memory_mb': int(args.solver_memory_mb),
            'resume': bool(args.resume),
        }
        tasks.append(task)

    manifest = {
        'schema_version': 1,
        'stage': 'E2-reward-audit',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'prepared',
        'dataset_dir': str(args.dataset_dir),
        'target_run_dir': str(args.target_run_dir),
        'surrogate_checkpoint': str(args.surrogate_checkpoint),
        'surrogate_metadata': evaluator.checkpoint_metadata,
        'paper_methods': list(args.paper_methods),
        'instance_limit': int(args.instance_limit),
        'parallel_instances': int(args.parallel_instances),
        'solver_protocol': {
            'set_tsp_time_limit': float(args.set_tsp_time_limit),
            'relative_gap': float(args.relative_gap),
            'solver_seed': int(args.solver_seed),
            'solver_workers': int(args.solver_workers),
            'solver_memory_mb': int(args.solver_memory_mb),
        },
        'audit_instance_ids': [
            PartitionInstance.load(path).instance_id for path in instance_paths
        ],
        'instances': [],
    }
    return tasks, manifest


def run_audit(args: argparse.Namespace) -> dict:
    """
    并行执行全部实例真实奖励审计。

    输入：审计参数。
    输出：完成后的总清单。
    逻辑：每个实例独占一个进程和一个 Phase23Oracle，实例内候选顺序求解以复用组缓存。
    """

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    tasks, manifest = prepare_audit_tasks(args)
    manifest_path = Path(args.output_dir) / 'audit_manifest.json'
    _write_json(manifest_path, manifest)
    (Path(args.output_dir) / 'audit_instance_ids.txt').write_text(
        '\n'.join(manifest['audit_instance_ids']) + '\n', encoding='utf-8'
    )
    worker_count = max(1, min(int(args.parallel_instances), len(tasks)))
    manifest['status'] = 'running'
    _write_json(manifest_path, manifest)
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
                value
                for value in manifest['instances']
                if value['instance_id'] != result['instance_id']
            ]
            manifest['instances'].append(result)
            manifest['instances'].sort(key=lambda value: value['instance_id'])
            _write_json(manifest_path, manifest)
            print(
                f'[实例审计结束] {result["instance_id"]} / {result["status"]}',
                flush=True,
            )

    manifest['status'] = (
        'complete'
        if all(value.get('status') == 'complete' for value in manifest['instances'])
        else 'complete_with_failures'
    )
    manifest['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    """解析参数并执行 E2 真实奖励审计。"""

    args = build_parser().parse_args()
    manifest = run_audit(args)
    print(
        f'E2 奖励审计结束：状态={manifest["status"]}，'
        f'实例={len(manifest["instances"])}',
        flush=True,
    )


if __name__ == '__main__':
    main()
