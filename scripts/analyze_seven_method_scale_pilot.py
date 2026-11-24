"""汇总七种成本代理在 50/100/150 客户扩规模实验中的配对结果。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_gancp_cost_surrogate_pilot import _write_json


def _mean_finite(values) -> float | None:
    """返回有限数值均值；没有有限值时返回空值。"""

    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def analyze_scale_report(report: dict) -> dict:
    """生成实例级行、规模聚合和每实例真实优胜方法。

    输入：扩规模运行器的完整实验报告。
    输出：适合 JSON、CSV 和 Markdown 的统一分析结构。
    逻辑：所有统计均以同一实例的 MST 为基准；不同规模分开汇总，避免大规模绝对成本
    主导合并指标。三实例试验只报告描述统计，不执行显著性检验。
    """

    rows = []
    for instance_id, instance_record in report.get('instances', {}).items():
        customer_count = int(instance_record['customer_count'])
        for method, method_record in instance_record.get('methods', {}).items():
            exact = method_record['exact_validation']
            search = method_record.get('search', {})
            timeout = method_record.get('phase2_timeout_diagnostics', {})
            rows.append({
                'instance_id': instance_id,
                'customer_count': customer_count,
                'method': method,
                'baseline_true_cost': exact['baseline_true_cost'],
                'best_true_cost': exact['best_true_cost'],
                'improvement_percent': 100.0 * exact['cost_improvement_vs_baseline'],
                'success': exact['cost_improvement_vs_baseline'] > 1e-9,
                'selection_regret_percent': 100.0 * exact['selection_regret'],
                'exact_pool_spearman': exact.get('exact_pool_spearman'),
                'exact_evaluations': exact['evaluated_candidate_count'],
                'generated_candidates': search.get(
                    'generated_candidate_count',
                    search.get('generated_neighbor_count'),
                ),
                'near_time_limit_groups': timeout.get('near_time_limit_group_count', 0),
                'max_phase2_seconds': timeout.get('max_phase2_seconds', 0.0),
                'elapsed_seconds': method_record['elapsed_seconds'],
            })

    aggregates = []
    sizes = sorted({row['customer_count'] for row in rows})
    methods = list(report.get('configuration', {}).get('methods', []))
    for customer_count in sizes:
        for method in methods:
            group = [
                row for row in rows
                if row['customer_count'] == customer_count and row['method'] == method
            ]
            if not group:
                continue
            improvements = np.asarray([row['improvement_percent'] for row in group], dtype=float)
            aggregates.append({
                'customer_count': customer_count,
                'method': method,
                'instance_count': len(group),
                'mean_improvement_percent': float(np.mean(improvements)),
                'median_improvement_percent': float(np.median(improvements)),
                'std_improvement_percent': float(np.std(improvements)),
                'success_rate_percent': 100.0 * sum(row['success'] for row in group) / len(group),
                'mean_best_true_cost': float(np.mean([row['best_true_cost'] for row in group])),
                'mean_selection_regret_percent': float(np.mean([
                    row['selection_regret_percent'] for row in group
                ])),
                'mean_exact_pool_spearman': _mean_finite([
                    row['exact_pool_spearman'] for row in group
                ]),
                'total_near_time_limit_groups': int(sum(
                    row['near_time_limit_groups'] for row in group
                )),
                'max_phase2_seconds': float(max(row['max_phase2_seconds'] for row in group)),
            })

    winners = []
    for instance_id in sorted({row['instance_id'] for row in rows}):
        group = [row for row in rows if row['instance_id'] == instance_id]
        if not group:
            continue
        best_cost = min(row['best_true_cost'] for row in group)
        winners.append({
            'instance_id': instance_id,
            'customer_count': group[0]['customer_count'],
            'best_true_cost': best_cost,
            'winning_methods': [
                row['method'] for row in group
                if abs(row['best_true_cost'] - best_cost) <= 1e-9
            ],
        })

    baseline_consistency = []
    for instance_id in sorted({row['instance_id'] for row in rows}):
        group = [row for row in rows if row['instance_id'] == instance_id]
        costs_by_method = {
            row['method']: float(row['baseline_true_cost'])
            for row in group
        }
        baseline_costs = list(costs_by_method.values())
        cost_range = max(baseline_costs) - min(baseline_costs) if baseline_costs else 0.0
        baseline_consistency.append({
            'instance_id': instance_id,
            'customer_count': group[0]['customer_count'] if group else None,
            'consistent': cost_range <= 1e-9,
            'cost_range': cost_range,
            'costs_by_method': costs_by_method,
        })

    return {
        'objective': report.get('objective'),
        'status': report.get('status'),
        'instance_count': len({row['instance_id'] for row in rows}),
        'method_count': len(methods),
        'rows': rows,
        'aggregates': aggregates,
        'instance_winners': winners,
        'all_baselines_consistent': all(
            item['consistent'] for item in baseline_consistency
        ),
        'baseline_consistency': baseline_consistency,
        'model_test_metrics_by_size': {
            method: model.get('test_metrics_by_size', {})
            for method, model in report.get('models', {}).items()
        },
    }


def render_markdown(analysis: dict) -> str:
    """将扩规模聚合结果渲染为按客户规模分节的中文报告。"""

    lines = [
        '# 七种成本代理扩规模试验结果',
        '',
        f"- 完成实例数：{analysis['instance_count']}",
        f"- 方法数：{analysis['method_count']}",
        '- 优化目标：仅真实最终配送成本。',
        '- 每个规模只有三个实例，本报告只做描述统计，不声称显著性。',
        f"- 七方法基线一致性：{'通过' if analysis['all_baselines_consistent'] else '未通过'}。",
    ]
    inconsistent = [
        item for item in analysis['baseline_consistency']
        if not item['consistent']
    ]
    if inconsistent:
        lines.extend([
            '',
            '## 基线一致性警告',
            '',
            '以下实例不能直接比较方法改进率，应先统一真实求解缓存或重新运行：',
            '',
        ])
        for item in inconsistent:
            lines.append(
                f"- `{item['instance_id']}`：七方法基线成本范围 "
                f"{item['cost_range']:.4f}。"
            )
    sizes = sorted({row['customer_count'] for row in analysis['aggregates']})
    for customer_count in sizes:
        lines.extend([
            '',
            f'## {customer_count} 客户',
            '',
            '| 方法 | 平均改进 | 中位改进 | 成功率 | 平均选择后悔 | 候选池 Spearman | 近时限组数 |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ])
        group = sorted(
            [row for row in analysis['aggregates'] if row['customer_count'] == customer_count],
            key=lambda row: row['mean_improvement_percent'],
            reverse=True,
        )
        for row in group:
            spearman = row['mean_exact_pool_spearman']
            spearman_text = 'N/A' if spearman is None else f'{spearman:.4f}'
            lines.append(
                f"| {row['method']} | {row['mean_improvement_percent']:.2f}% "
                f"| {row['median_improvement_percent']:.2f}% | {row['success_rate_percent']:.1f}% "
                f"| {row['mean_selection_regret_percent']:.2f}% | {spearman_text} "
                f"| {row['total_near_time_limit_groups']} |"
            )

    lines.extend(['', '## 实例优胜方法', ''])
    for winner in analysis['instance_winners']:
        lines.append(
            f"- {winner['customer_count']} 客户 `{winner['instance_id']}`："
            f"{', '.join(winner['winning_methods'])}，真实成本 {winner['best_true_cost']:.4f}"
        )
    return '\n'.join(lines).rstrip() + '\n'


def write_analysis_outputs(report: dict, output_dir: Path) -> dict:
    """把内存报告分析后统一写出 JSON、Markdown 和实例级 CSV。"""

    analysis = analyze_scale_report(report)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / 'scale_analysis.json', analysis)
    (output_dir / 'scale_analysis.md').write_text(
        render_markdown(analysis),
        encoding='utf-8',
    )
    fieldnames = list(analysis['rows'][0]) if analysis['rows'] else []
    with (output_dir / 'scale_instance_table.csv').open(
        'w', encoding='utf-8-sig', newline=''
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(analysis['rows'])
    return analysis


def main(argv=None) -> dict:
    """读取批量报告并写出 JSON、CSV 与 Markdown 聚合产物。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_path', type=Path)
    args = parser.parse_args(argv)
    with args.report_path.open('r', encoding='utf-8') as handle:
        report = json.load(handle)
    return write_analysis_outputs(report, args.report_path.parent)


if __name__ == '__main__':
    main()

