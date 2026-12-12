"""汇总 E3a 无平衡约束下十种结构的真实成本与划分行为。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    """构造 E3a 审计目录和汇总输出目录参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--bootstrap-samples', type=int, default=5000)
    parser.add_argument('--bootstrap-seed', type=int, default=261212)
    return parser


def _write_json(path: Path, payload: dict) -> None:
    """写出格式化 UTF-8 JSON；输入路径和字典，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    """写出 UTF-8 BOM CSV；输入路径和字典行，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8-sig')
        return
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _partition_diagnostics(evaluation: dict) -> dict:
    """读取候选划分诊断；缺失时由真实报告中的组规模补算。"""

    metadata = evaluation.get('candidate_metadata', {})
    diagnostics = metadata.get('partition_diagnostics')
    if diagnostics is not None:
        return dict(diagnostics)
    sizes = np.asarray(evaluation.get('group_sizes', []), dtype=np.float64)
    customer_count = max(float(sizes.sum()), 1.0)
    mean_size = float(sizes.mean()) if len(sizes) else 0.0
    return {
        'group_sizes': sizes.astype(int).tolist(),
        'active_depots': int(np.count_nonzero(sizes)),
        'empty_depots': int(np.count_nonzero(sizes == 0)),
        'max_group_share': float(sizes.max(initial=0) / customer_count),
        'group_size_cv': (
            float(sizes.std() / mean_size) if mean_size > 0 else 0.0
        ),
    }


def _pairwise_order_accuracy(evaluations: list[dict]) -> dict:
    """计算一个实例中代理与真实成本的成对排序一致率。"""

    comparable = 0
    concordant = 0
    for first_index in range(len(evaluations)):
        for second_index in range(first_index + 1, len(evaluations)):
            first = evaluations[first_index]
            second = evaluations[second_index]
            proxy_delta = float(first['proxy_cost']) - float(second['proxy_cost'])
            exact_delta = float(first['cost']) - float(second['cost'])
            if abs(proxy_delta) <= 1e-9 or abs(exact_delta) <= 1e-9:
                continue
            comparable += 1
            concordant += int((proxy_delta > 0) == (exact_delta > 0))
    return {
        'comparable_pair_count': comparable,
        'concordant_pair_count': concordant,
        'accuracy': concordant / comparable if comparable else None,
    }


def _bootstrap_mean_interval(
    values: list[float],
    *,
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    """
    计算实例配对改进均值的百分位 Bootstrap 95%区间。

    输入：实例级数值、重复次数和种子。
    输出：下界和上界；空列表返回两个空值。
    """

    if not values:
        return None, None
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(int(samples), len(array)))
    means = array[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def _mean(rows: list[dict], key: str) -> float | None:
    """计算非空数值列均值；没有数值时返回空。"""

    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _render_readme(payload: dict) -> str:
    """将关键诊断结果渲染为中文 Markdown。"""

    def percent(value: float | None) -> str:
        return 'NA' if value is None else f'{100.0 * float(value):.2f}%'

    def number(value: float | None) -> str:
        return 'NA' if value is None else f'{float(value):.2f}'

    lines = [
        '# E3a 无平衡约束诊断',
        '',
        f'- 状态：{payload["status"]}',
        f'- 完成实例：{payload["instance_count"]}',
        f'- 名义来源评价数：{payload["nominal_source_evaluation_count"]}',
        f'- 去重后真实候选数：{payload["unique_candidate_count"]}',
        f'- 真实求解节省比例：{percent(payload["deduplication_saving_rate"])}',
        f'- 代理选择平均后悔：{percent(payload["mean_proxy_selection_regret"])}',
        f'- 代理成对排序准确率：{percent(payload["mean_pairwise_order_accuracy"])}',
        '',
        '| 来源 | 相对MST真实改进 | 95%区间 | 胜率 | 单仓率 | 平均活跃仓库 | 最大组占比 | 最优组率 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['source_summary']:
        interval = (
            'NA'
            if row['improvement_ci95_lower'] is None
            else f'[{percent(row["improvement_ci95_lower"])}, '
                 f'{percent(row["improvement_ci95_upper"])}]'
        )
        lines.append(
            f'| {row["source"]} '
            f'| {percent(row["mean_exact_improvement_vs_mst"])} '
            f'| {interval} '
            f'| {percent(row["win_rate_vs_mst"])} '
            f'| {percent(row["single_depot_rate"])} '
            f'| {number(row["mean_active_depots"])} '
            f'| {percent(row["mean_max_group_share"])} '
            f'| {percent(row["all_groups_optimal_rate"])} |'
        )
    lines.extend([
        '',
        '本结果来自一个训练种子和E2策略验证集，只用于结构缺陷诊断，不是十篇论文的最终排行榜。',
        '单仓率本身不是违规率；原始问题允许空仓库，必须结合真实成本判断是否属于退化行为。',
        '',
    ])
    return '\n'.join(lines)


def summarize_diagnostic(args: argparse.Namespace) -> dict:
    """
    生成逐来源、逐实例和总体 E3a 诊断。

    输入：E3a 审计目录、输出目录及 Bootstrap 参数。
    输出：总体报告字典。
    逻辑：共享同一划分的方法展开为多行，但真实求解成本只计一次。
    """

    audit_dir = Path(args.audit_dir)
    manifest = json.loads(
        (audit_dir / 'diagnostic_manifest.json').read_text(encoding='utf-8')
    )
    source_order = list(manifest.get('baselines', [])) + list(
        manifest.get('methods', [])
    )
    source_rows: list[dict] = []
    instance_rows: list[dict] = []
    failure_rows: list[dict] = []
    best_source_counts = {source: 0 for source in source_order}

    for report_path in sorted((audit_dir / 'instances').glob('*.json')):
        report = json.loads(report_path.read_text(encoding='utf-8'))
        evaluations = [
            item
            for item in report.get('evaluations', {}).values()
            if item.get('status') == 'complete'
        ]
        failures = [
            item
            for item in report.get('evaluations', {}).values()
            if item.get('status') != 'complete'
        ]
        for evaluation in failures:
            for source in evaluation.get('sources', []):
                failure_rows.append({
                    'instance_id': report['instance_id'],
                    'source': source,
                    'candidate_id': evaluation.get('candidate_id'),
                    'error_type': evaluation.get('error_type'),
                    'error_message': evaluation.get('error_message'),
                })
        baseline = next(
            (item for item in evaluations if 'mst' in item.get('sources', [])),
            None,
        )
        if baseline is None or not evaluations:
            continue
        proxy_order = sorted(evaluations, key=lambda item: float(item['proxy_cost']))
        exact_order = sorted(evaluations, key=lambda item: float(item['cost']))
        proxy_rank = {
            item['candidate_id']: rank
            for rank, item in enumerate(proxy_order, start=1)
        }
        exact_rank = {
            item['candidate_id']: rank
            for rank, item in enumerate(exact_order, start=1)
        }
        exact_best = exact_order[0]
        proxy_best = proxy_order[0]
        for source in exact_best.get('sources', []):
            if source in best_source_counts:
                best_source_counts[source] += 1

        baseline_cost = float(baseline['cost'])
        baseline_proxy = float(baseline['proxy_cost'])
        for evaluation in evaluations:
            diagnostics = _partition_diagnostics(evaluation)
            exact_improvement = (
                baseline_cost - float(evaluation['cost'])
            ) / baseline_cost
            proxy_improvement = (
                baseline_proxy - float(evaluation['proxy_cost'])
            ) / baseline_proxy
            for source in evaluation.get('sources', []):
                source_rows.append({
                    'instance_id': report['instance_id'],
                    'source': source,
                    'candidate_id': evaluation['candidate_id'],
                    'shared_source_count': len(evaluation.get('sources', [])),
                    'proxy_rank': proxy_rank[evaluation['candidate_id']],
                    'exact_rank': exact_rank[evaluation['candidate_id']],
                    'proxy_cost': float(evaluation['proxy_cost']),
                    'exact_cost': float(evaluation['cost']),
                    'proxy_improvement_vs_mst': proxy_improvement,
                    'exact_improvement_vs_mst': exact_improvement,
                    'ranking_reversal_vs_mst': (
                        (proxy_improvement > 0) != (exact_improvement > 0)
                    ),
                    'active_depots': int(diagnostics['active_depots']),
                    'empty_depots': int(diagnostics['empty_depots']),
                    'max_group_share': float(diagnostics['max_group_share']),
                    'group_size_cv': float(diagnostics['group_size_cv']),
                    'group_sizes': '-'.join(
                        str(value) for value in diagnostics['group_sizes']
                    ),
                    'single_depot': int(diagnostics['active_depots']) == 1,
                    'phase2_seconds': float(evaluation['phase2_seconds']),
                    'phase3_seconds': float(evaluation['phase3_seconds']),
                    'all_groups_optimal': bool(
                        evaluation['solver_quality']['all_groups_optimal']
                    ),
                    'max_solver_gap': float(
                        evaluation['solver_quality']['max_relative_gap']
                    ),
                })

        order = _pairwise_order_accuracy(evaluations)
        nominal_count = int(manifest['nominal_source_count_per_instance'])
        instance_rows.append({
            'instance_id': report['instance_id'],
            'nominal_source_count': nominal_count,
            'unique_candidate_count': len(evaluations) + len(failures),
            'deduplication_saving_rate': 1.0 - (
                len(evaluations) + len(failures)
            ) / nominal_count,
            'mst_exact_cost': baseline_cost,
            'exact_best_sources': '|'.join(exact_best.get('sources', [])),
            'exact_best_improvement_vs_mst': (
                baseline_cost - float(exact_best['cost'])
            ) / baseline_cost,
            'proxy_best_sources': '|'.join(proxy_best.get('sources', [])),
            'proxy_selected_exact_improvement_vs_mst': (
                baseline_cost - float(proxy_best['cost'])
            ) / baseline_cost,
            'proxy_selection_regret': (
                float(proxy_best['cost']) - float(exact_best['cost'])
            ) / float(exact_best['cost']),
            'pairwise_order_accuracy': order['accuracy'],
            'comparable_pair_count': order['comparable_pair_count'],
            'all_candidates_optimal': all(
                bool(item['solver_quality']['all_groups_optimal'])
                for item in evaluations
            ),
            'max_solver_gap': max(
                float(item['solver_quality']['max_relative_gap'])
                for item in evaluations
            ),
        })

    source_summary = []
    for source_index, source in enumerate(source_order):
        rows = [row for row in source_rows if row['source'] == source]
        failures = [row for row in failure_rows if row['source'] == source]
        improvements = [
            float(row['exact_improvement_vs_mst']) for row in rows
        ]
        ci_lower, ci_upper = _bootstrap_mean_interval(
            improvements,
            samples=int(args.bootstrap_samples),
            seed=int(args.bootstrap_seed) + source_index,
        )
        source_summary.append({
            'source': source,
            'complete_instance_count': len(rows),
            'failed_instance_count': len(failures),
            'mean_exact_cost': _mean(rows, 'exact_cost'),
            'mean_exact_improvement_vs_mst': (
                float(np.mean(improvements)) if improvements else None
            ),
            'median_exact_improvement_vs_mst': (
                float(np.median(improvements)) if improvements else None
            ),
            'improvement_ci95_lower': ci_lower,
            'improvement_ci95_upper': ci_upper,
            'win_rate_vs_mst': (
                sum(value > 1e-9 for value in improvements) / len(improvements)
                if improvements else None
            ),
            'mean_proxy_improvement_vs_mst': _mean(
                rows, 'proxy_improvement_vs_mst'
            ),
            'ranking_reversal_rate_vs_mst': (
                sum(bool(row['ranking_reversal_vs_mst']) for row in rows)
                / len(rows)
                if rows else None
            ),
            'single_depot_rate': (
                sum(bool(row['single_depot']) for row in rows) / len(rows)
                if rows else None
            ),
            'mean_active_depots': _mean(rows, 'active_depots'),
            'mean_max_group_share': _mean(rows, 'max_group_share'),
            'mean_group_size_cv': _mean(rows, 'group_size_cv'),
            'all_groups_optimal_rate': (
                sum(bool(row['all_groups_optimal']) for row in rows) / len(rows)
                if rows else None
            ),
            'mean_max_solver_gap': _mean(rows, 'max_solver_gap'),
            'exact_best_instance_count': best_source_counts[source],
            'shared_assignment_rate': (
                sum(int(row['shared_source_count']) > 1 for row in rows) / len(rows)
                if rows else None
            ),
        })

    expected_instances = len(manifest.get('diagnostic_instance_ids', []))
    complete = bool(
        instance_rows
        and len(instance_rows) == expected_instances
        and manifest.get('status') == 'complete'
        and not failure_rows
    )
    nominal_evaluations = sum(
        int(row['nominal_source_count']) for row in instance_rows
    )
    unique_candidates = sum(
        int(row['unique_candidate_count']) for row in instance_rows
    )
    payload = {
        'schema_version': 1,
        'stage': 'E3a-unconstrained-diagnostic-summary',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'complete' if complete else 'partial',
        'manifest_status': manifest.get('status'),
        'scope': manifest.get('scope'),
        'instance_count': len(instance_rows),
        'nominal_source_evaluation_count': nominal_evaluations,
        'unique_candidate_count': unique_candidates,
        'deduplication_saving_rate': (
            1.0 - unique_candidates / nominal_evaluations
            if nominal_evaluations else None
        ),
        'failed_source_evaluation_count': len(failure_rows),
        'mean_proxy_selection_regret': _mean(
            instance_rows, 'proxy_selection_regret'
        ),
        'mean_pairwise_order_accuracy': _mean(
            instance_rows, 'pairwise_order_accuracy'
        ),
        'mean_proxy_selected_exact_improvement_vs_mst': _mean(
            instance_rows, 'proxy_selected_exact_improvement_vs_mst'
        ),
        'mean_exact_best_improvement_vs_mst': _mean(
            instance_rows, 'exact_best_improvement_vs_mst'
        ),
        'all_candidate_optimal_instance_count': sum(
            bool(row['all_candidates_optimal']) for row in instance_rows
        ),
        'source_summary': source_summary,
        'instance_rows': instance_rows,
        'failure_rows': failure_rows,
        'interpretation_scope': (
            '一个训练种子的受控结构化适配诊断；不能写成十篇官方算法最终排名。'
        ),
    }

    output_dir = Path(args.output_dir)
    _write_json(output_dir / 'e3a_diagnostic_summary.json', payload)
    _write_csv(output_dir / 'e3a_diagnostic_sources.csv', source_rows)
    _write_csv(output_dir / 'e3a_diagnostic_source_summary.csv', source_summary)
    _write_csv(output_dir / 'e3a_diagnostic_instances.csv', instance_rows)
    _write_csv(output_dir / 'e3a_diagnostic_failures.csv', failure_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'README.md').write_text(
        _render_readme(payload), encoding='utf-8'
    )
    return payload


def main() -> None:
    """解析参数并汇总 E3a 诊断结果。"""

    args = build_parser().parse_args()
    payload = summarize_diagnostic(args)
    print(
        f'E3a汇总完成：状态={payload["status"]}，'
        f'实例={payload["instance_count"]}，'
        f'去重节省={payload["deduplication_saving_rate"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
