"""汇总七种成本代理的真实决策表现并定位场景缺陷。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_gancp_cost_surrogate_pilot import _write_json


def _finite(value) -> bool:
    """判断 JSON 数值是否为有限实数，避免空 Spearman 参与缺陷判断。"""

    return isinstance(value, (int, float)) and math.isfinite(float(value))


def analyze_report(report: dict) -> dict:
    """从完整实验报告提取方法排名、诊断标记和可比较表格。

    输入：`run_seven_method_comparison.py` 生成的报告字典。
    输出：包含统一行记录、真实成本排名和各方法证据型缺陷的分析字典。
    逻辑：普通测试集与搜索候选池分开判断，避免用高 R² 掩盖决策错排。
    """

    rows = []
    for method, result in report.get('methods', {}).items():
        test = result['test_metrics']
        exact = result['exact_validation']
        search = result.get('search', {})
        row = {
            'method': method,
            'paper': result['paper'],
            'test_mae': test['mae'],
            'test_mape_percent': test['mape_percent'],
            'test_r2': test['r2'],
            'test_spearman': test['spearman'],
            'within_instance_spearman': test['within_instance_spearman'],
            'baseline_true_cost': exact['baseline_true_cost'],
            'best_true_cost': exact['best_true_cost'],
            'improvement_percent': 100.0 * exact['cost_improvement_vs_baseline'],
            'selection_regret_percent': 100.0 * exact['selection_regret'],
            'exact_pool_spearman': exact.get('exact_pool_spearman'),
            'exact_evaluations': exact['evaluated_candidate_count'],
            'generated_candidates': search.get(
                'generated_candidate_count',
                search.get('generated_neighbor_count'),
            ),
            'elapsed_seconds': result['elapsed_seconds'],
        }

        defects = []
        if test['r2'] < 0.5:
            defects.append('普通测试集成本拟合不足')
        if test['within_instance_spearman'] < 0.5:
            defects.append('历史实例内部排序能力不足')
        pool_spearman = exact.get('exact_pool_spearman')
        if _finite(pool_spearman) and float(pool_spearman) <= 0.0:
            defects.append('搜索后真实候选排序反向或失效')
        if exact['selection_regret'] > 0.02:
            if method == 'sablea':
                defects.append('早期主动轮次曾严重低估坏候选，跨轮预测不稳定')
            else:
                defects.append('代理第一名具有超过2%的选择后悔')
        if exact['cost_improvement_vs_baseline'] <= 1e-9:
            defects.append('固定真实预算内未超过MST基线')
        if exact['evaluated_candidate_count'] < exact['exact_budget']:
            defects.append('搜索未产生足够的不重复真实复核候选')

        if method == 'learn_to_formulate':
            defects.append('稀疏线性统计无法显式表达客户间路线协同')
        elif method == 'neo_lrp':
            defects.append('DeepSets忽略客户—客户有向道路边结构')
        elif method == 'sablea':
            defects.append('Kriging反复重建的时间和内存随真实档案快速增长')
        elif method == 'districting_routing':
            defects.append('无向紧凑地区偏置弱化单行道和无人机跨区服务信息')
        elif method == 'gancp':
            defects.append('遗传搜索会主动寻找代理低估区域')
        elif method == 'decision_focused_ltr':
            defects.append('实例内排序损失不保证不同客户组成本可直接相加')
        elif method == 'learning_to_delegate':
            steps = search.get('steps', [])
            rejected = sum(not step.get('accepted', False) for step in steps)
            if rejected:
                defects.append(f'{rejected}次委派未产生真实改善并消耗求解预算')
            defects.append('单次迁移/交换邻域难以发现全局重分区')
        row['defects'] = defects
        rows.append(row)

    ranking = sorted(rows, key=lambda row: (row['best_true_cost'], row['selection_regret_percent']))
    return {
        'objective': report.get('objective'),
        'search_instance_id': report.get('data', {}).get('search_instance_id'),
        'method_count': len(rows),
        'ranking_by_best_true_cost': [row['method'] for row in ranking],
        'rows': rows,
    }


def render_markdown(analysis: dict) -> str:
    """把七方法分析渲染成紧凑中文 Markdown 报告。"""

    lines = [
        '# 七种成本代理方法 MA-FSTSP 对比结果',
        '',
        f"- 搜索实例：`{analysis['search_instance_id']}`",
        f"- 完成方法数：{analysis['method_count']}",
        '- 排名只按真实 Phase 2+3 最佳成本，不使用预测成本或运行时间。',
        '',
        '| 方法 | 测试 R² | 实例内 Spearman | 最佳真实成本 | 相对基线 | 选择后悔 | 候选池 Spearman |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    by_method = {row['method']: row for row in analysis['rows']}
    for method in analysis['ranking_by_best_true_cost']:
        row = by_method[method]
        pool = row['exact_pool_spearman']
        pool_text = 'N/A' if not _finite(pool) else f'{pool:.4f}'
        lines.append(
            f"| {method} | {row['test_r2']:.4f} | {row['within_instance_spearman']:.4f} "
            f"| {row['best_true_cost']:.4f} | {row['improvement_percent']:.2f}% "
            f"| {row['selection_regret_percent']:.2f}% | {pool_text} |"
        )

    if 'sablea' in by_method:
        lines.extend([
            '',
            '> 注：SABLEA 每轮会更新 Kriging，表中候选预测来自不同模型版本；其选择后悔和候选池 Spearman 仅用于诊断跨轮稳定性，不能与静态代理完全等价。',
        ])

    lines.extend(['', '## 方法缺陷', ''])
    for method in analysis['ranking_by_best_true_cost']:
        row = by_method[method]
        lines.append(f'### {method}')
        lines.append('')
        for defect in row['defects']:
            lines.append(f'- {defect}')
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


def main(argv=None) -> dict:
    """读取实验 JSON，写出分析 JSON、CSV 和 Markdown 三种无状态产物。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_path', type=Path)
    args = parser.parse_args(argv)
    with args.report_path.open('r', encoding='utf-8') as handle:
        report = json.load(handle)
    analysis = analyze_report(report)
    output_dir = args.report_path.parent
    _write_json(output_dir / 'comparison_analysis.json', analysis)
    (output_dir / 'comparison_analysis.md').write_text(
        render_markdown(analysis),
        encoding='utf-8',
    )
    fieldnames = [key for key in analysis['rows'][0] if key != 'defects'] if analysis['rows'] else []
    with (output_dir / 'comparison_table.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in analysis['rows']:
            writer.writerow({key: row[key] for key in fieldnames})
    return analysis


if __name__ == '__main__':
    main()

