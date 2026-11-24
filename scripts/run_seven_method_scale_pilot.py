"""运行七种成本代理在 50/100/150 客户规模上的配对扩展实验。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from problem import prepare_manhattan_road_network
from scripts.run_gancp_cost_surrogate_pilot import (
    DEFAULT_HISTORY_DIR,
    _discover_result_files,
    _write_json,
)
from scripts.run_seven_method_comparison import (
    DEFAULT_EXACT_CACHE_REPORT,
    METHODS,
    METHOD_METADATA,
    _build_oracle,
    _environment_report,
    _preload_exact_group_cache,
    _run_method_search,
    _save_predictor,
    _train_method,
)
from src.phase23_cost_surrogate import (
    GraphCostRegressor,
    GroupFeatureBuilder,
    load_historical_group_graphs,
    split_instance_ids,
)
from src.seven_method_surrogates import (
    DeepSetsCostRegressor,
    DistrictingGCNCostRegressor,
    KrigingCostPredictor,
    SparseLinearCostPredictor,
    TorchCostPredictor,
    TrainedSurrogate,
    predictor_regression_metrics,
)


def build_parser() -> argparse.ArgumentParser:
    """构造扩规模实验参数，默认执行每种规模三个测试实例。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-dir', type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--customer-sizes', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--instances-per-size', type=int, default=3)
    parser.add_argument('--instance-ids', nargs='+', default=None)
    parser.add_argument('--seed', type=int, default=261123)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--max-epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=18)
    parser.add_argument('--population-size', type=int, default=40)
    parser.add_argument('--generations', type=int, default=25)
    parser.add_argument('--districting-iterations', type=int, default=1000)
    parser.add_argument('--max-access-ratio', type=float, default=2.0)
    parser.add_argument('--exact-budget', type=int, default=4)
    parser.add_argument('--set-tsp-time-limit', type=float, default=120.0)
    parser.add_argument('--kriging-initial-archive', type=int, default=120)
    parser.add_argument('--kriging-uncertainty-weight', type=float, default=0.5)
    parser.add_argument('--exact-cache-report', type=Path, default=DEFAULT_EXACT_CACHE_REPORT)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--quick', action='store_true')
    return parser


def select_scale_instances(instances, test_ids, customer_sizes, instances_per_size) -> dict[int, list]:
    """按客户规模选择排序稳定的严格测试实例。

    输入：完整实例字典、测试身份、规模列表和每规模数量。
    输出：规模到历史实例列表的映射。
    逻辑：只从测试集合选择，并按实例身份排序，保证中断恢复和不同方法使用同一配对样本。
    """

    selected = {}
    for customer_size in customer_sizes:
        candidates = [
            instances[instance_id]
            for instance_id in sorted(test_ids)
            if len(instances[instance_id].cities) == customer_size
        ]
        if len(candidates) < instances_per_size:
            raise ValueError(
                f'{customer_size} 客户测试实例不足：需要 {instances_per_size}，实际 {len(candidates)}'
            )
        selected[int(customer_size)] = candidates[:instances_per_size]
    return selected


def select_exact_test_instances(instances, test_ids, instance_ids) -> dict[int, list]:
    """从完整数据划分中按身份精确选择测试实例。

    输入：实例字典、严格测试身份集合和需要运行的身份顺序。
    输出：按客户规模分组、组内保持命令行顺序的实例映射。
    逻辑：校正实验仍先加载完整规模数据并生成原始划分，只缩小搜索任务，不改变训练集、
    测试集或代理模型所看到的数据。
    """

    selected: dict[int, list] = {}
    for instance_id in instance_ids:
        if instance_id not in instances:
            raise ValueError(f'指定实例不存在：{instance_id}')
        if instance_id not in test_ids:
            raise ValueError(f'指定实例不属于严格测试集：{instance_id}')
        instance = instances[instance_id]
        selected.setdefault(len(instance.cities), []).append(instance)
    return selected


def _load_torch_predictor(method: str, checkpoint_path: Path, device: str) -> TorchCostPredictor:
    """从扩规模模型检查点恢复对应 PyTorch 结构和权重。"""

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    class_name = checkpoint['model_class']
    if class_name == 'DeepSetsCostRegressor':
        model = DeepSetsCostRegressor(hidden_dim=64)
    elif class_name == 'DistrictingGCNCostRegressor':
        model = DistrictingGCNCostRegressor(hidden_dim=64, layers=2)
    elif class_name == 'GraphCostRegressor':
        model = GraphCostRegressor(hidden_dim=64, message_layers=2)
    else:
        raise ValueError(f'{method} 检查点模型类型未知：{class_name}')
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return TorchCostPredictor(model, device=device)


def load_trained_surrogate(method: str, model_record: dict, device: str) -> TrainedSurrogate:
    """恢复一次性训练的初始代理，供中断续跑和实例级独立复制。"""

    checkpoint_path = Path(model_record['checkpoint'])
    if checkpoint_path.suffix == '.pt':
        predictor = _load_torch_predictor(method, checkpoint_path, device)
    else:
        predictor = joblib.load(checkpoint_path)
    return TrainedSurrogate(
        method=method,
        predictor=predictor,
        training=model_record['training'],
        diagnostics=model_record.get('diagnostics', {}),
    )


def timeout_diagnostics(exact_validation: dict, time_limit: float) -> dict:
    """统计真实候选中 Phase 2 接近时限的仓库组。

    输入：统一真实复核结果和单组 Set-TSP 时限。
    输出：被报告组数、近时限次数和最大 Phase 2 用时。
    逻辑：现有求解器没有显式超时标记，因此以达到时限 98% 作为保守诊断，不改变成本。
    """

    phase2_values = [
        float(group['phase2_seconds'])
        for candidate in exact_validation.get('candidates', [])
        for group in candidate.get('groups', [])
        if group.get('customers')
    ]
    threshold = 0.98 * time_limit
    return {
        'reported_nonempty_group_count': len(phase2_values),
        'near_time_limit_group_count': sum(value >= threshold for value in phase2_values),
        'near_time_limit_threshold_seconds': threshold,
        'max_phase2_seconds': max(phase2_values, default=0.0),
    }


def preload_instance_report_cache(oracle, instance, instance_record: dict) -> dict:
    """把当前批量报告中已完成方法的真实仓库组恢复到新 Oracle。

    输入：新建的真实求解器、当前历史实例和该实例已经落盘的批量记录。
    输出：加载、重复、成本冲突和无法映射的仓库组数量。
    逻辑：断点恢复会重建 Oracle，因此按方法原始完成顺序恢复首次出现的真实结果；
    同一仓库组若在中断前后曾被重复求解，则保留首次落盘值并记录冲突，保证恢复后的
    所有后续方法继续共享同一真实成本基准。
    """

    city_to_index = {int(city): index for index, city in enumerate(instance.cities)}
    diagnostics = {
        'loaded_group_count': 0,
        'duplicate_group_count': 0,
        'conflicting_cost_count': 0,
        'unmapped_group_count': 0,
    }
    for method_record in instance_record.get('methods', {}).values():
        candidates = method_record.get('exact_validation', {}).get('candidates', [])
        for candidate in candidates:
            for group in candidate.get('groups', []):
                try:
                    customer_indices = tuple(sorted(
                        city_to_index[int(city)] for city in group.get('customers', [])
                    ))
                except KeyError:
                    diagnostics['unmapped_group_count'] += 1
                    continue
                key = (int(group['depot_index']), customer_indices)
                if key in oracle.group_cache:
                    diagnostics['duplicate_group_count'] += 1
                    existing_cost = float(oracle.group_cache[key]['cost'])
                    if abs(existing_cost - float(group['cost'])) > 1e-9:
                        diagnostics['conflicting_cost_count'] += 1
                    continue
                oracle.group_cache[key] = group
                diagnostics['loaded_group_count'] += 1
    return diagnostics


def _load_existing_report(report_path: Path) -> dict | None:
    """读取可恢复报告；文件不存在时返回空值。"""

    if not report_path.exists():
        return None
    with report_path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def main(argv=None) -> dict:
    """训练一次代理并依次执行九个配对实例，逐方法原子保存结果。"""

    args = build_parser().parse_args(argv)
    if args.quick:
        args.customer_sizes = [50]
        args.instances_per_size = 1
        args.max_epochs = min(args.max_epochs, 3)
        args.patience = min(args.patience, 2)
        args.population_size = min(args.population_size, 12)
        args.generations = min(args.generations, 3)
        args.districting_iterations = min(args.districting_iterations, 100)
        args.exact_budget = min(args.exact_budget, 1)
        args.kriging_initial_archive = min(args.kriging_initial_archive, 30)

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = args.output_dir or (RESULTS_DIR / 'seven_method_scale_pilot' / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / 'experiment_report.json'
    state_path = output_dir / 'run_state.json'
    existing = _load_existing_report(report_path) if args.resume else None
    start_time = time.perf_counter()

    _write_json(state_path, {'status': 'preparing_data', 'resume': bool(existing)})
    result_files = _discover_result_files(args.history_dir, args.customer_sizes)
    graph, distance, distance_stats = prepare_manhattan_road_network(
        args.graph_path,
        show_distance_progress=False,
    )
    feature_builder = GroupFeatureBuilder(graph, distance)
    samples, instances = load_historical_group_graphs(result_files, feature_builder)
    split = split_instance_ids(instances, seed=args.seed)
    train_samples = [sample for sample in samples if sample.instance_id in split['train']]
    validation_samples = [sample for sample in samples if sample.instance_id in split['validation']]
    test_samples = [sample for sample in samples if sample.instance_id in split['test']]
    if args.instance_ids:
        selected_by_size = select_exact_test_instances(
            instances,
            split['test'],
            args.instance_ids,
        )
        selected_instances = [instances[instance_id] for instance_id in args.instance_ids]
    else:
        selected_by_size = select_scale_instances(
            instances,
            split['test'],
            args.customer_sizes,
            args.instances_per_size,
        )
        selected_instances = [
            instance
            for customer_size in args.customer_sizes
            for instance in selected_by_size[int(customer_size)]
        ]

    if existing is None:
        report = {
            'status': 'running',
            'objective': 'final_delivery_cost_only',
            'generalization_scope': 'same_manhattan_1k_road_network_new_instances',
            'branch': '261124-seven-surrogate-scale-pilot',
            'environment': _environment_report(),
            'configuration': vars(args),
            'data': {
                'result_files': result_files,
                'instance_count': len(instances),
                'group_sample_count': len(samples),
                'split_instance_counts': {key: len(value) for key, value in split.items()},
                'split_group_counts': {
                    'train': len(train_samples),
                    'validation': len(validation_samples),
                    'test': len(test_samples),
                },
                'distance_initialization': distance_stats,
                'selected_instance_ids_by_size': {
                    str(size): [instance.instance_id for instance in chosen]
                    for size, chosen in selected_by_size.items()
                },
            },
            'method_metadata': METHOD_METADATA,
            'models': {},
            'instances': {},
        }
    else:
        report = existing
        report['status'] = 'running'
        report['configuration']['resume'] = True
    _write_json(report_path, report)

    # 七个代理只训练一次；SABLEA 的初始代理会在每个实例开始时做深拷贝。
    shared = {}
    trained_methods: dict[str, TrainedSurrogate] = {}
    for method_index, method in enumerate(args.methods, start=1):
        if method in report.get('models', {}):
            trained = load_trained_surrogate(method, report['models'][method], args.device)
            # GANCP 与 Learning to Delegate 共用同一个图成本模型；断点续跑时也恢复该共享关系。
            if method == 'gancp':
                shared['gancp'] = (trained.predictor, trained.training)
        else:
            _write_json(state_path, {
                'status': 'training_method',
                'method': method,
                'method_index': method_index,
                'method_count': len(args.methods),
            })
            trained = _train_method(method, train_samples, validation_samples, args, shared)
            model_dir = output_dir / 'models' / method
            model_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = _save_predictor(model_dir, trained)
            metrics_by_size = {}
            for customer_size in args.customer_sizes:
                ids = {
                    instance_id
                    for instance_id in split['test']
                    if len(instances[instance_id].cities) == customer_size
                }
                size_samples = [sample for sample in test_samples if sample.instance_id in ids]
                metrics_by_size[str(customer_size)] = predictor_regression_metrics(
                    trained.predictor,
                    size_samples,
                )
            report['models'][method] = {
                'training': trained.training,
                'diagnostics': trained.diagnostics,
                'checkpoint': checkpoint,
                'test_metrics_by_size': metrics_by_size,
            }
            _write_json(report_path, report)
        trained_methods[method] = trained

    total_jobs = len(selected_instances) * len(args.methods)
    completed_jobs = sum(
        len(instance_record.get('methods', {}))
        for instance_record in report.get('instances', {}).values()
    )
    for instance in selected_instances:
        instance_record = report['instances'].setdefault(instance.instance_id, {
            'customer_count': len(instance.cities),
            'historical_baseline_cost': instance.baseline_cost,
            'preloaded_exact_group_count': 0,
            'methods': {},
        })
        # 缓存只在当前实例的七种方法之间共享，实例切换后重新构造。
        oracle = _build_oracle(graph, distance, instance, args.set_tsp_time_limit)
        # 断点恢复时优先采用本批量报告已经落盘的真实值，再用外部历史报告补充缺失组。
        resume_cache = preload_instance_report_cache(oracle, instance, instance_record)
        external_cache_count = _preload_exact_group_cache(
            oracle,
            instance,
            args.exact_cache_report,
        )
        instance_record['resume_cache_diagnostics'] = resume_cache
        instance_record['preloaded_external_group_count'] = external_cache_count
        instance_record['preloaded_exact_group_count'] = len(oracle.group_cache)
        for method in args.methods:
            if method in instance_record['methods']:
                continue
            completed_jobs += 1
            _write_json(state_path, {
                'status': 'searching_and_exact_validation',
                'instance_id': instance.instance_id,
                'customer_count': len(instance.cities),
                'method': method,
                'job_index': completed_jobs,
                'job_count': total_jobs,
            })
            method_start = time.perf_counter()
            base_trained = trained_methods[method]
            if method == 'sablea':
                instance_trained = TrainedSurrogate(
                    method=method,
                    predictor=copy.deepcopy(base_trained.predictor),
                    training=dict(base_trained.training),
                    diagnostics=dict(base_trained.diagnostics),
                )
            else:
                instance_trained = base_trained
            search, exact = _run_method_search(
                method,
                instance_trained,
                feature_builder,
                instance,
                oracle,
                args,
            )
            method_dir = output_dir / 'instances' / instance.instance_id / method
            method_dir.mkdir(parents=True, exist_ok=True)
            method_report = {
                **METHOD_METADATA[method],
                'search': search,
                'exact_validation': exact,
                'phase2_timeout_diagnostics': timeout_diagnostics(
                    exact,
                    args.set_tsp_time_limit,
                ),
                'elapsed_seconds': time.perf_counter() - method_start,
            }
            if method == 'sablea':
                final_checkpoint = method_dir / 'surrogate_final.joblib'
                joblib.dump(instance_trained.predictor, final_checkpoint)
                method_report['final_checkpoint'] = str(final_checkpoint)
            instance_record['methods'][method] = method_report
            _write_json(method_dir / 'method_report.json', method_report)
            _write_json(report_path, report)

    report['status'] = 'complete'
    report['elapsed_seconds_this_process'] = time.perf_counter() - start_time
    _write_json(report_path, report)
    _write_json(state_path, {'status': 'complete', 'report': report_path})
    return report


if __name__ == '__main__':
    main()

