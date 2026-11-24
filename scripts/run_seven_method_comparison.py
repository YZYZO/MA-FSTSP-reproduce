"""在统一 MA-FSTSP 协议下比较七篇论文的成本代理方法。"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from problem import prepare_manhattan_road_network
from scripts.run_gancp_cost_surrogate_pilot import (
    DEFAULT_HISTORY_DIR,
    _discover_result_files,
    _select_search_instance,
    _write_json,
)
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.gancp_partition_search import Phase23Oracle, run_gancp_partition_search
from src.phase23_cost_surrogate import (
    GroupFeatureBuilder,
    load_historical_group_graphs,
    split_instance_ids,
    train_graph_cost_regressor,
)
from src.seven_method_search import (
    GenericPartitionEvaluator,
    kriging_lower_confidence_score,
    run_districting_ils,
    run_learning_to_delegate,
    run_sablea_active_search,
    validate_candidate_budget,
)
from src.seven_method_surrogates import (
    DeepSetsCostRegressor,
    DistrictingGCNCostRegressor,
    KrigingCostPredictor,
    SparseLinearCostPredictor,
    TorchCostPredictor,
    TrainedSurrogate,
    predictor_regression_metrics,
    train_pairwise_ranking_model,
    train_torch_cost_model,
)


METHODS = (
    'learn_to_formulate',
    'neo_lrp',
    'sablea',
    'districting_routing',
    'gancp',
    'decision_focused_ltr',
    'learning_to_delegate',
)

DEFAULT_EXACT_CACHE_REPORT = (
    RESULTS_DIR
    / 'gancp_cost_surrogate_pilot'
    / '261123-night-trust2-rerun'
    / 'experiment_report.json'
)


METHOD_METADATA = {
    'learn_to_formulate': {
        'paper': 'Learn to formulate: A surrogate model framework for generalized assignment problem with routing constraints',
        'adaptation': 'Lasso 稀疏组成本公式 + 受限遗传分区搜索',
    },
    'neo_lrp': {
        'paper': 'Neural Embedded Optimization for Location-Routing Problems',
        'adaptation': 'DeepSets 子问题成本嵌入 + 受限遗传分区搜索',
    },
    'sablea': {
        'paper': 'Surrogate-Assisted Bi-Level Evolutionary Algorithm',
        'adaptation': 'Kriging 均值/方差联合选择 + 真实标签主动回灌',
    },
    'districting_routing': {
        'paper': 'Deep Learning for Data-Driven Districting and Routing',
        'adaptation': '无向空间 GCN 成本代理 + 边界移动 ILS',
    },
    'gancp': {
        'paper': 'Genetic Algorithms with Neural Cost Predictor',
        'adaptation': '边感知图注意力成本代理 + 遗传分区搜索',
    },
    'decision_focused_ltr': {
        'paper': 'Decision-Focused Learning: Through the Lens of Learning to Rank',
        'adaptation': '实例内成对排序损失 + 弱成本校准 + 遗传分区搜索',
    },
    'learning_to_delegate': {
        'paper': 'Learning to Delegate for Large-scale Vehicle Routing',
        'adaptation': '代理排序局部迁移/交换子问题 + Phase 2+3 顺序委派',
    },
}


def build_parser() -> argparse.ArgumentParser:
    """构造七方法实验命令行接口，输出可独立复现实验的参数解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-dir', type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--customer-sizes', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--search-customer-count', type=int, default=50)
    parser.add_argument('--search-instance-id', default=None)
    # 沿用上一轮 GANCP 的切分种子，保证七方法与已报告基线严格配对。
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
    parser.add_argument('--exact-budget', type=int, default=6)
    parser.add_argument('--set-tsp-time-limit', type=float, default=120.0)
    parser.add_argument('--exact-cache-report', type=Path, default=DEFAULT_EXACT_CACHE_REPORT)
    parser.add_argument('--kriging-initial-archive', type=int, default=120)
    parser.add_argument('--kriging-uncertainty-weight', type=float, default=0.5)
    parser.add_argument('--quick', action='store_true')
    return parser


def _environment_report() -> dict:
    """记录实际执行解释器和核心依赖版本，避免混淆七个原论文环境。"""

    return {
        'python': platform.python_version(),
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'torch': torch.__version__,
        'torch_cuda_available': torch.cuda.is_available(),
        'numpy': np.__version__,
        'scikit_learn': sklearn.__version__,
    }


def _build_oracle(graph, distance, instance, time_limit: float) -> Phase23Oracle:
    """为单个方法创建独立真实 Phase 2+3 求解器，保证运行时间口径一致。"""

    MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = time_limit
    model = MultiAgentFlyingSidekickTSP(
        graph,
        list(instance.depots),
        list(instance.cities),
        distance,
        instance.drone_count,
        limit=instance.drone_limit,
        speed=instance.drone_speed,
        theta=instance.theta,
    )
    return Phase23Oracle(model)


def _preload_exact_group_cache(
    oracle: Phase23Oracle,
    instance,
    report_path: Path | None,
) -> int:
    """从上一轮同实例真实报告预载仓库组结果，避免重复计算已知基线。

    输入：当前真实求解器、搜索实例和可选历史报告。
    输出：成功写入缓存的唯一仓库组数量。
    逻辑：只接受实例身份完全一致的报告，并把客户节点编号转换成当前实例下标；
    缓存内容仍是原始 Phase 2+3 完整路线和成本，不使用代理预测。
    """

    if report_path is None or not report_path.exists():
        return 0
    with report_path.open('r', encoding='utf-8') as handle:
        previous = json.load(handle)
    previous_instance_id = (
        previous.get('search', {}).get('instance_id')
        or previous.get('data', {}).get('search_instance_id')
    )
    if previous_instance_id != instance.instance_id:
        return 0
    city_to_index = {int(city): index for index, city in enumerate(instance.cities)}
    records = previous.get('exact_validation', {}).get('candidates', [])
    if not records:
        records = [
            record
            for method in previous.get('methods', {}).values()
            for record in method.get('exact_validation', {}).get('candidates', [])
        ]
    loaded = 0
    for record in records:
        for group in record.get('groups', []):
            depot_index = int(group['depot_index'])
            try:
                customer_indices = tuple(sorted(city_to_index[int(city)] for city in group['customers']))
            except KeyError:
                continue
            key = (depot_index, customer_indices)
            if key not in oracle.group_cache:
                oracle.group_cache[key] = group
                loaded += 1
    return loaded


def _save_predictor(output_dir: Path, trained: TrainedSurrogate) -> str:
    """保存方法代理检查点，输出相对于方法目录的文件名。"""

    if isinstance(trained.predictor, TorchCostPredictor):
        path = output_dir / 'surrogate.pt'
        torch.save({
            'method': trained.method,
            'state_dict': trained.predictor.model.state_dict(),
            'model_class': type(trained.predictor.model).__name__,
            'training': trained.training,
        }, path)
    else:
        path = output_dir / 'surrogate.joblib'
        joblib.dump(trained.predictor, path)
    return str(path)


def _train_method(
    method: str,
    train_samples,
    validation_samples,
    args,
    shared: dict,
) -> TrainedSurrogate:
    """按论文核心机制训练一个代理，并复用委派方法所需的 GANCP 成本模型。"""

    start = time.perf_counter()
    diagnostics = {}
    if method == 'learn_to_formulate':
        predictor = SparseLinearCostPredictor(seed=args.seed).fit(train_samples)
        diagnostics = predictor.diagnostics()
        training = {'sample_count': len(train_samples)}
    elif method == 'neo_lrp':
        model, training = train_torch_cost_model(
            DeepSetsCostRegressor(hidden_dim=64),
            train_samples,
            validation_samples,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=args.seed,
            device=args.device,
        )
        predictor = TorchCostPredictor(model, device=args.device)
    elif method == 'sablea':
        rng = np.random.default_rng(args.seed)
        archive_size = min(args.kriging_initial_archive, len(train_samples))
        indices = np.sort(rng.choice(len(train_samples), size=archive_size, replace=False))
        archive = [train_samples[int(index)] for index in indices]
        predictor = KrigingCostPredictor(seed=args.seed).fit(archive)
        diagnostics = predictor.diagnostics()
        training = {
            'available_training_samples': len(train_samples),
            'initial_archive_size': archive_size,
        }
    elif method == 'districting_routing':
        model, training = train_torch_cost_model(
            DistrictingGCNCostRegressor(hidden_dim=64, layers=2),
            train_samples,
            validation_samples,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=args.seed,
            device=args.device,
        )
        predictor = TorchCostPredictor(model, device=args.device)
    elif method in {'gancp', 'learning_to_delegate'}:
        if 'gancp' not in shared:
            model, training = train_graph_cost_regressor(
                train_samples,
                validation_samples,
                hidden_dim=64,
                message_layers=2,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                max_epochs=args.max_epochs,
                patience=args.patience,
                seed=args.seed,
                device=args.device,
            )
            shared['gancp'] = (TorchCostPredictor(model, device=args.device), training)
        predictor, original_training = shared['gancp']
        training = dict(original_training)
        if method == 'learning_to_delegate':
            training['shared_cost_model_with'] = 'gancp'
    elif method == 'decision_focused_ltr':
        model, training = train_pairwise_ranking_model(
            train_samples,
            validation_samples,
            hidden_dim=64,
            message_layers=2,
            learning_rate=min(args.learning_rate, 5e-4),
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=args.seed,
            device=args.device,
        )
        predictor = TorchCostPredictor(model, device=args.device)
    else:
        raise ValueError(f'未知方法：{method}')

    training = dict(training)
    training['elapsed_seconds'] = time.perf_counter() - start
    return TrainedSurrogate(method, predictor, training, diagnostics)


def _run_method_search(
    method: str,
    trained: TrainedSurrogate,
    feature_builder,
    instance,
    oracle,
    args,
) -> tuple[dict, dict]:
    """按论文搜索机制产生候选，并用共享真实缓存完成固定预算复核。"""

    baseline = instance.baseline_assignment
    if method == 'sablea':
        exact, search = run_sablea_active_search(
            trained.predictor,
            feature_builder,
            instance,
            oracle,
            exact_budget=args.exact_budget,
            population_size=max(12, args.population_size // 2) if args.quick else args.population_size,
            generations_per_round=3 if args.quick else max(4, args.generations // 3),
            uncertainty_weight=args.kriging_uncertainty_weight,
            max_access_ratio=args.max_access_ratio,
            seed=args.seed,
        )
        return search, exact

    evaluator = GenericPartitionEvaluator(
        trained.predictor,
        feature_builder,
        instance,
        max_access_ratio=args.max_access_ratio,
    )
    if method == 'learning_to_delegate':
        exact, search = run_learning_to_delegate(
            evaluator,
            baseline,
            oracle,
            exact_budget=args.exact_budget,
            max_swap_candidates=30 if args.quick else 120,
            seed=args.seed,
        )
        return search, exact

    if method == 'districting_routing':
        candidates, history = run_districting_ils(
            evaluator,
            baseline,
            iterations=100 if args.quick else args.districting_iterations,
            restart_interval=20 if args.quick else 100,
            seed=args.seed,
        )
    else:
        if method == 'sablea':
            evaluator.score_function = kriging_lower_confidence_score(
                trained.predictor,
                args.kriging_uncertainty_weight,
            )
        candidates, history = run_gancp_partition_search(
            evaluator,
            baseline,
            population_size=12 if args.quick else args.population_size,
            generations=3 if args.quick else args.generations,
            mutation_rate=0.05,
            diversity_weight=0.05,
            seed=args.seed,
        )
    exact = validate_candidate_budget(
        candidates,
        baseline,
        oracle,
        exact_budget=args.exact_budget,
        evaluator=evaluator,
    )
    return {
        'generated_candidate_count': len(candidates),
        'history': history,
    }, exact


def main(argv=None) -> dict:
    """执行七方法统一实验并持续写出可恢复、可审计的部分结果。"""

    args = build_parser().parse_args(argv)
    if args.quick:
        args.max_epochs = min(args.max_epochs, 3)
        args.patience = min(args.patience, 2)
        args.exact_budget = min(args.exact_budget, 2)
        args.kriging_initial_archive = min(args.kriging_initial_archive, 30)
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = args.output_dir or (RESULTS_DIR / 'seven_method_comparison' / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / 'run_state.json'
    report_path = output_dir / 'experiment_report.json'
    experiment_start = time.perf_counter()

    _write_json(state_path, {'status': 'preparing_data', 'methods': args.methods})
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
    instance = _select_search_instance(
        instances,
        split['test'],
        args.search_customer_count,
        args.search_instance_id,
    )

    report = {
        'status': 'running',
        'objective': 'final_delivery_cost_only',
        'generalization_scope': 'same_manhattan_1k_road_network_new_instances',
        'branch': '261124-seven-surrogate-comparison',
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
            'search_instance_id': instance.instance_id,
            'search_customer_count': len(instance.cities),
            'historical_baseline_cost': instance.baseline_cost,
        },
        'method_metadata': METHOD_METADATA,
        'exact_oracle_cache_policy': (
            '七方法共享同一 Phase23Oracle 组缓存；每种方法仍按候选计入独立真实预算，'
            '相同仓库客户组不重复求解。运行时间不作为优化目标。'
        ),
        'methods': {},
    }
    _write_json(report_path, report)

    shared = {}
    # 真实成本与方法无关，共享组缓存可消除七方法对同一基线和重复客户组的无效计算。
    oracle = _build_oracle(graph, distance, instance, args.set_tsp_time_limit)
    preloaded_group_count = _preload_exact_group_cache(
        oracle,
        instance,
        args.exact_cache_report,
    )
    report['preloaded_exact_group_count'] = preloaded_group_count
    _write_json(report_path, report)
    for method_index, method in enumerate(args.methods, start=1):
        method_dir = output_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        _write_json(state_path, {
            'status': 'training_method',
            'method': method,
            'method_index': method_index,
            'method_count': len(args.methods),
            'completed_methods': list(report['methods']),
        })
        method_start = time.perf_counter()
        trained = _train_method(method, train_samples, validation_samples, args, shared)
        test_metrics = predictor_regression_metrics(trained.predictor, test_samples)
        checkpoint = _save_predictor(method_dir, trained)

        _write_json(state_path, {
            'status': 'searching_and_exact_validation',
            'method': method,
            'method_index': method_index,
            'method_count': len(args.methods),
            'completed_methods': list(report['methods']),
        })
        search, exact = _run_method_search(
            method,
            trained,
            feature_builder,
            instance,
            oracle,
            args,
        )
        # SABLEA 会在搜索中吸收真实组标签；搜索后再次保存，确保检查点包含最终主动档案。
        if method == 'sablea':
            checkpoint = _save_predictor(method_dir, trained)
        method_report = {
            **METHOD_METADATA[method],
            'training': trained.training,
            'test_metrics': test_metrics,
            'diagnostics': trained.diagnostics,
            'checkpoint': checkpoint,
            'search': search,
            'exact_validation': exact,
            'elapsed_seconds': time.perf_counter() - method_start,
        }
        report['methods'][method] = method_report
        _write_json(method_dir / 'method_report.json', method_report)
        _write_json(report_path, report)

    report['status'] = 'complete'
    report['elapsed_seconds'] = time.perf_counter() - experiment_start
    _write_json(report_path, report)
    _write_json(state_path, {'status': 'complete', 'report': report_path})
    return report


if __name__ == '__main__':
    main()

