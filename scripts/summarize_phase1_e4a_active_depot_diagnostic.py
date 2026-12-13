"""汇总 E4a 不同活跃仓库数候选的真实成本曲线与选择后悔。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    """构造 E4a 审计目录和汇总输出目录参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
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


def _design_metadata(evaluation: dict) -> list[tuple[str, dict]]:
    """提取候选中所有受控活跃仓库设计来源及其元数据。"""

    metadata = evaluation.get('candidate_metadata', {}).get(
        'source_metadata', {}
    )
    return [
        (source, dict(metadata[source]))
        for source in evaluation.get('sources', [])
        if source.startswith('k') and source in metadata
    ]


def _evaluation_active_count(evaluation: dict) -> int | None:
    """提取一个真实评价实际使用的活跃仓库数。

    输入：单个候选的完整评价字典。
    输出：活跃仓库数；无法推断时返回空。
    逻辑：优先使用真实分组规模，再兼容旧报告中的来源元数据。
    """

    group_sizes = evaluation.get('group_sizes')
    if group_sizes is not None:
        return sum(int(size) > 0 for size in group_sizes)
    designs = _design_metadata(evaluation)
    if designs:
        return int(designs[0][1]['active_count'])
    quality = evaluation.get('solver_quality', {})
    if quality.get('nonempty_group_count') is not None:
        return int(quality['nonempty_group_count'])
    return None


def _evaluation_active_depots(evaluation: dict) -> list[int]:
    """提取候选实际使用的仓库下标列表。"""

    group_sizes = evaluation.get('group_sizes')
    if group_sizes is not None:
        return [
            index for index, size in enumerate(group_sizes) if int(size) > 0
        ]
    designs = _design_metadata(evaluation)
    if designs:
        return [int(value) for value in designs[0][1]['active_depots']]
    return []


def _mean(rows: list[dict], key: str) -> float | None:
    """计算非空数值列均值；没有数值时返回空。"""

    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _render_readme(payload: dict) -> str:
    """将 E4a 关键证据渲染为中文 Markdown。"""

    def percent(value: float | None) -> str:
        return 'NA' if value is None else f'{100.0 * float(value):.2f}%'

    lines = [
        f'# {payload["experiment_label"]} 活跃仓库数诊断',
        '',
        f'- 状态：{payload["status"]}',
        f'- 完成实例：{payload["instance_count"]}',
        f'- 生成候选真实评价数：{payload["controlled_candidate_count"]}',
        f'- 计入MST后的候选数：{payload["evaluated_candidate_count"]}',
        f'- 观察到的最佳活跃仓库数：{payload["observed_best_k_counts"]}',
        f'- 仓库激活层假设得到支持：{payload["hypothesis_test"]["supports_explicit_activation"]}',
        f'- 全局代理选择后悔：{percent(payload["mean_global_proxy_selection_regret"])}',
        '',
        '| 活跃仓库数k | 相对MST观察改进 | 胜率 | 成为实例最佳的次数 | k内代理选择后悔 | 全候选最优实例率 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['active_count_summary']:
        lines.append(
            f'| {row["active_count"]} '
            f'| {percent(row["mean_observed_improvement_vs_mst"])} '
            f'| {percent(row["win_rate_vs_mst"])} '
            f'| {row["observed_best_instance_count"]} '
            f'| {percent(row["mean_within_k_proxy_selection_regret"])} '
            f'| {percent(row["all_candidates_optimal_instance_rate"])} |'
        )
    lines.extend([
        '',
        '每个k只比较预设候选池中的观察最佳划分，不代表该k下的全局最优解。',
        '若部分Set-TSP达到600秒时限，相关成本按统一限时协议解释。',
        '',
    ])
    return '\n'.join(lines)


def summarize_active_depot_diagnostic(args: argparse.Namespace) -> dict:
    """
    生成逐候选、逐实例、逐活跃仓库数的 E4a 汇总。

    输入：E4a 审计目录和输出目录。
    输出：总体报告字典。
    逻辑：先在每个k内比较候选，再跨k判断观察最佳活跃仓库数是否随实例变化。
    """

    audit_dir = Path(args.audit_dir)
    manifest = json.loads(
        (audit_dir / 'active_depot_manifest.json').read_text(encoding='utf-8')
    )
    candidate_rows: list[dict] = []
    curve_rows: list[dict] = []
    instance_rows: list[dict] = []
    failure_rows: list[dict] = []

    for report_path in sorted((audit_dir / 'instances').glob('*.json')):
        report = json.loads(report_path.read_text(encoding='utf-8'))
        evaluations = [
            item
            for item in report.get('evaluations', {}).values()
            if item.get('status') == 'complete'
        ]
        for evaluation in report.get('evaluations', {}).values():
            if evaluation.get('status') == 'complete':
                continue
            failure_rows.append({
                'instance_id': report['instance_id'],
                'candidate_id': evaluation.get('candidate_id'),
                'sources': '|'.join(evaluation.get('sources', [])),
                'error_type': evaluation.get('error_type'),
                'error_message': evaluation.get('error_message'),
            })
        baseline = next(
            (item for item in evaluations if 'mst' in item.get('sources', [])),
            None,
        )
        if baseline is None:
            continue
        baseline_cost = float(baseline['cost'])
        controlled = [item for item in evaluations if _design_metadata(item)]
        if not controlled:
            continue
        # MST是一个已经真实评价的合法候选，必须计入其实际k的成本曲线。
        candidate_by_id = {
            item['candidate_id']: item for item in controlled
        }
        candidate_by_id[baseline['candidate_id']] = baseline
        evaluated = list(candidate_by_id.values())
        global_exact_best = min(
            evaluated, key=lambda item: float(item['cost'])
        )
        global_proxy_best = min(
            evaluated, key=lambda item: float(item['proxy_cost'])
        )
        observed_best_k = _evaluation_active_count(global_exact_best)
        if observed_best_k is None:
            continue
        instance_all_optimal = all(
            bool(item['solver_quality']['all_groups_optimal'])
            for item in evaluated
        )

        for active_count in manifest['active_counts']:
            active_candidates = [
                item for item in evaluated
                if _evaluation_active_count(item) == int(active_count)
            ]
            if not active_candidates:
                continue
            exact_best = min(
                active_candidates, key=lambda item: float(item['cost'])
            )
            proxy_best = min(
                active_candidates, key=lambda item: float(item['proxy_cost'])
            )
            curve_rows.append({
                'instance_id': report['instance_id'],
                'active_count': int(active_count),
                'candidate_count': len(active_candidates),
                'observed_best_cost': float(exact_best['cost']),
                'observed_best_improvement_vs_mst': (
                    baseline_cost - float(exact_best['cost'])
                ) / baseline_cost,
                'observed_best_sources': '|'.join(exact_best['sources']),
                'observed_best_active_depots': '-'.join(
                    str(value)
                    for value in _evaluation_active_depots(exact_best)
                ),
                'proxy_selected_cost': float(proxy_best['cost']),
                'within_k_proxy_selection_regret': (
                    float(proxy_best['cost']) - float(exact_best['cost'])
                ) / float(exact_best['cost']),
                'is_global_observed_best_k': int(active_count) == observed_best_k,
                'all_candidates_optimal': all(
                    bool(item['solver_quality']['all_groups_optimal'])
                    for item in active_candidates
                ),
                'max_solver_gap': max(
                    float(item['solver_quality']['max_relative_gap'])
                    for item in active_candidates
                ),
            })

        for evaluation in controlled:
            for source, metadata in _design_metadata(evaluation):
                candidate_rows.append({
                    'instance_id': report['instance_id'],
                    'candidate_id': evaluation['candidate_id'],
                    'source': source,
                    'active_count': int(metadata['active_count']),
                    'active_depots': '-'.join(
                        str(value) for value in metadata['active_depots']
                    ),
                    'selection_mode': metadata['selection_mode'],
                    'proxy_cost': float(evaluation['proxy_cost']),
                    'exact_cost': float(evaluation['cost']),
                    'exact_improvement_vs_mst': (
                        baseline_cost - float(evaluation['cost'])
                    ) / baseline_cost,
                    'all_groups_optimal': bool(
                        evaluation['solver_quality']['all_groups_optimal']
                    ),
                    'max_solver_gap': float(
                        evaluation['solver_quality']['max_relative_gap']
                    ),
                })

        instance_rows.append({
            'instance_id': report['instance_id'],
            'controlled_candidate_count': len(controlled),
            'evaluated_candidate_count': len(evaluated),
            'mst_cost': baseline_cost,
            'observed_best_active_count': observed_best_k,
            'observed_best_active_depots': '-'.join(
                str(value)
                for value in _evaluation_active_depots(global_exact_best)
            ),
            'observed_best_cost': float(global_exact_best['cost']),
            'observed_best_improvement_vs_mst': (
                baseline_cost - float(global_exact_best['cost'])
            ) / baseline_cost,
            'proxy_selected_active_count': int(
                _evaluation_active_count(global_proxy_best)
            ),
            'global_proxy_selection_regret': (
                float(global_proxy_best['cost'])
                - float(global_exact_best['cost'])
            ) / float(global_exact_best['cost']),
            'all_controlled_candidates_optimal': instance_all_optimal,
            'max_solver_gap': max(
                float(item['solver_quality']['max_relative_gap'])
                for item in evaluated
            ),
        })

    best_counts = Counter(
        int(row['observed_best_active_count']) for row in instance_rows
    )
    active_count_summary = []
    for active_count in manifest.get('active_counts', []):
        rows = [
            row
            for row in curve_rows
            if int(row['active_count']) == int(active_count)
        ]
        active_count_summary.append({
            'active_count': int(active_count),
            'instance_count': len(rows),
            'mean_observed_improvement_vs_mst': _mean(
                rows, 'observed_best_improvement_vs_mst'
            ),
            'median_observed_improvement_vs_mst': (
                float(np.median([
                    float(row['observed_best_improvement_vs_mst'])
                    for row in rows
                ])) if rows else None
            ),
            'win_rate_vs_mst': (
                sum(
                    float(row['observed_best_improvement_vs_mst']) > 1e-9
                    for row in rows
                ) / len(rows) if rows else None
            ),
            'observed_best_instance_count': int(
                best_counts.get(int(active_count), 0)
            ),
            'mean_within_k_proxy_selection_regret': _mean(
                rows, 'within_k_proxy_selection_regret'
            ),
            'all_candidates_optimal_instance_rate': (
                sum(bool(row['all_candidates_optimal']) for row in rows)
                / len(rows) if rows else None
            ),
            'mean_max_solver_gap': _mean(rows, 'max_solver_gap'),
        })

    distinct_best_k = sorted(best_counts)
    single_best_count = int(best_counts.get(1, 0))
    multi_best_count = sum(
        count for active_count, count in best_counts.items()
        if active_count > 1
    )
    supports_activation = bool(
        len(distinct_best_k) >= 2
        and single_best_count > 0
        and multi_best_count > 0
    )
    expected_count = len(manifest.get('diagnostic_instance_ids', []))
    complete = bool(
        instance_rows
        and len(instance_rows) == expected_count
        and manifest.get('status') == 'complete'
        and not failure_rows
    )
    experiment_label = str(manifest.get('experiment_label', 'E4a'))
    payload = {
        'schema_version': 1,
        'stage': f'{experiment_label}-active-depot-diagnostic-summary',
        'experiment_label': experiment_label,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'complete' if complete else 'partial',
        'manifest_status': manifest.get('status'),
        'scope': manifest.get('scope'),
        'instance_count': len(instance_rows),
        'controlled_candidate_count': sum(
            int(row['controlled_candidate_count']) for row in instance_rows
        ),
        'evaluated_candidate_count': sum(
            int(row['evaluated_candidate_count']) for row in instance_rows
        ),
        'observed_best_k_counts': {
            str(active_count): int(best_counts.get(active_count, 0))
            for active_count in manifest.get('active_counts', [])
        },
        'mean_observed_best_improvement_vs_mst': _mean(
            instance_rows, 'observed_best_improvement_vs_mst'
        ),
        'mean_global_proxy_selection_regret': _mean(
            instance_rows, 'global_proxy_selection_regret'
        ),
        'all_controlled_candidates_optimal_instance_count': sum(
            bool(row['all_controlled_candidates_optimal'])
            for row in instance_rows
        ),
        'hypothesis_test': {
            'supports_explicit_activation': supports_activation,
            'distinct_observed_best_active_counts': distinct_best_k,
            'single_depot_best_instance_count': single_best_count,
            'multi_depot_best_instance_count': multi_best_count,
            'criterion': (
                '至少两个不同k成为观察最佳，且单仓与多仓都至少在一个实例中最佳。'
            ),
        },
        'active_count_summary': active_count_summary,
        'instance_rows': instance_rows,
        'failure_rows': failure_rows,
        'interpretation_scope': (
            '结论只针对预设候选生成预算；不能称为各活跃仓库数下的全局最优。'
        ),
    }

    output_dir = Path(args.output_dir)
    _write_json(output_dir / 'active_depot_summary.json', payload)
    _write_csv(output_dir / 'active_depot_candidates.csv', candidate_rows)
    _write_csv(output_dir / 'active_depot_cost_curves.csv', curve_rows)
    _write_csv(output_dir / 'active_depot_instances.csv', instance_rows)
    _write_csv(output_dir / 'active_depot_failures.csv', failure_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'README.md').write_text(
        _render_readme(payload), encoding='utf-8'
    )
    return payload


def main() -> None:
    """解析参数并汇总 E4a 活跃仓库数诊断。"""

    args = build_parser().parse_args()
    payload = summarize_active_depot_diagnostic(args)
    print(
        f'E4a汇总完成：状态={payload["status"]}，'
        f'实例={payload["instance_count"]}，'
        f'支持激活层={payload["hypothesis_test"]["supports_explicit_activation"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
