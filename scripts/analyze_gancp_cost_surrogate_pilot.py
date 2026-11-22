"""分析 GANCP 式 Phase 2+3 成本代理实验，并生成决策质量摘要。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def analyze_report(report: dict) -> dict:
    """
    从完整实验报告提取代理预测、搜索决策和求解器一致性指标。

    输入：`run_gancp_cost_surrogate_pilot.py` 生成的报告字典。
    输出：不包含大体积路线的紧凑分析字典。
    逻辑：分别评价普通测试集、真实复核候选内排序，以及历史/当前基线成本漂移。
    """

    test_metrics = dict(report['test_metrics'])
    search = report['search']
    validation = report['exact_validation']
    exact_candidates = validation['candidates']

    predicted = np.asarray([record['predicted_cost'] for record in exact_candidates], dtype=float)
    actual = np.asarray([record['cost'] for record in exact_candidates], dtype=float)
    finite_mask = np.isfinite(predicted) & np.isfinite(actual)
    finite_predicted = predicted[finite_mask]
    finite_actual = actual[finite_mask]

    if len(finite_actual) >= 2:
        if np.ptp(finite_actual) == 0.0 or np.ptp(finite_predicted) == 0.0:
            exact_spearman = None
        else:
            exact_spearman = float(spearmanr(finite_actual, finite_predicted).statistic)
        exact_mae = float(np.mean(np.abs(finite_predicted - finite_actual)))
        exact_mape = float(
            np.mean(np.abs(finite_predicted - finite_actual) / np.maximum(np.abs(finite_actual), 1e-9))
            * 100.0
        )
        predicted_best_index = int(np.argmin(finite_predicted))
        true_best_index = int(np.argmin(finite_actual))
        selected_true_cost = float(finite_actual[predicted_best_index])
        true_best_cost = float(finite_actual[true_best_index])
        exact_selection_regret = (selected_true_cost - true_best_cost) / max(true_best_cost, 1e-9)
        predicted_best_is_true_best = predicted_best_index == true_best_index
    elif len(finite_actual) == 1:
        exact_spearman = None
        exact_mae = float(abs(finite_predicted[0] - finite_actual[0]))
        exact_mape = float(exact_mae / max(abs(finite_actual[0]), 1e-9) * 100.0)
        selected_true_cost = float(finite_actual[0])
        true_best_cost = float(finite_actual[0])
        exact_selection_regret = 0.0
        predicted_best_is_true_best = True
    else:
        exact_spearman = None
        exact_mae = None
        exact_mape = None
        selected_true_cost = None
        true_best_cost = None
        exact_selection_regret = None
        predicted_best_is_true_best = None

    historical_baseline = float(search['historical_baseline_cost'])
    current_baseline = float(validation['baseline_true_cost'])
    baseline_oracle_drift = (current_baseline - historical_baseline) / max(abs(historical_baseline), 1e-9)
    improvement = float(validation['cost_improvement_vs_baseline'])

    # 诊断标志不是统一通过门槛，而是帮助定位需要改进的环节。
    diagnostic_flags = {
        'positive_test_r2': float(test_metrics['r2']) > 0.0,
        'useful_within_instance_ranking': float(test_metrics['within_instance_spearman']) >= 0.5,
        'predicted_best_is_true_best_in_exact_pool': predicted_best_is_true_best,
        'found_true_cost_improvement': improvement > 0.0,
        'historical_and_current_oracle_within_5_percent': abs(baseline_oracle_drift) <= 0.05,
    }

    return {
        'objective': report['objective'],
        'generalization_scope': report['generalization_scope'],
        'search_instance_id': search['instance_id'],
        'customer_count': search['customer_count'],
        'data': {
            'instance_count': report['data']['instance_count'],
            'group_sample_count': report['data']['group_sample_count'],
            'split_instance_counts': report['data']['split_instance_counts'],
        },
        'ordinary_test_prediction': test_metrics,
        'search_decision': {
            'max_access_ratio': search.get('max_access_ratio'),
            'generated_candidate_count': search['candidate_count'],
            'exact_candidate_count': validation['evaluated_candidate_count'],
            'baseline_true_cost': current_baseline,
            'best_true_cost': float(validation['best_true_cost']),
            'true_cost_improvement_vs_baseline': improvement,
            'predicted_best_selected_true_cost': selected_true_cost,
            'exact_pool_best_true_cost': true_best_cost,
            'exact_pool_selection_regret': exact_selection_regret,
            'exact_pool_spearman': exact_spearman,
            'exact_pool_mae': exact_mae,
            'exact_pool_mape_percent': exact_mape,
            'predicted_best_is_true_best': predicted_best_is_true_best,
        },
        'oracle_consistency': {
            'historical_baseline_cost': historical_baseline,
            'current_baseline_cost': current_baseline,
            'relative_drift': baseline_oracle_drift,
        },
        'diagnostic_flags': diagnostic_flags,
    }


def render_markdown(analysis: dict) -> str:
    """
    将紧凑分析渲染成可直接阅读的中文 Markdown。

    输入：`analyze_report` 返回的分析字典。
    输出：包含数据、预测、决策质量和缺陷诊断的 Markdown 字符串。
    逻辑：所有结论都由数值条件生成，不写入代码修改过程。
    """

    test = analysis['ordinary_test_prediction']
    decision = analysis['search_decision']
    oracle = analysis['oracle_consistency']
    flags = analysis['diagnostic_flags']
    trust_region = decision['max_access_ratio']
    trust_region_text = (
        '未启用'
        if trust_region is None
        else f'{trust_region:.2f}×最佳往返下界'
    )

    def percent(value):
        """输入小数比例，输出保留两位小数的百分数字符串。"""

        return '—' if value is None else f'{value * 100.0:.2f}%'

    def number(value, digits=4):
        """输入可选数值，输出定长小数字符串。"""

        return '—' if value is None or not math.isfinite(value) else f'{value:.{digits}f}'

    conclusions = []
    if flags['found_true_cost_improvement']:
        conclusions.append(
            f"代理搜索在真实复核后把最终配送成本降低了 {percent(decision['true_cost_improvement_vs_baseline'])}。"
        )
    else:
        conclusions.append('本次代理搜索没有在真实复核中超过 MST 基线。')
    if not flags['positive_test_r2'] and flags['useful_within_instance_ranking']:
        conclusions.append('代理的绝对成本校准不足，但实例内排序仍有信号，当前更适合筛选而非直接报成本。')
    elif flags['positive_test_r2']:
        conclusions.append('代理在普通测试集上已具备正的绝对成本解释能力。')
    if flags['predicted_best_is_true_best_in_exact_pool'] is False:
        conclusions.append('代理预测最优候选不是真实最优候选，存在搜索后排序误差。')
    if not flags['historical_and_current_oracle_within_5_percent']:
        conclusions.append('历史训练标签与当前 Phase 2+3 求解器的基线成本漂移超过 5%，需要统一标签求解配置。')

    lines = [
        '# GANCP 式 Phase 2+3 成本代理实验分析',
        '',
        f"- 搜索实例：`{analysis['search_instance_id']}`",
        f"- 客户数：{analysis['customer_count']}",
        f"- 历史实例：{analysis['data']['instance_count']}",
        f"- 非空仓库组样本：{analysis['data']['group_sample_count']}",
        '',
        '## 普通测试集预测',
        '',
        '| 指标 | 数值 |',
        '|---|---:|',
        f"| MAE | {number(test['mae'])} |",
        f"| MAPE | {number(test['mape_percent'], 2)}% |",
        f"| R² | {number(test['r2'])} |",
        f"| 全局 Spearman | {number(test['spearman'])} |",
        f"| 实例内 Spearman | {number(test['within_instance_spearman'])} |",
        '',
        '## 搜索与真实复核',
        '',
        f'- 可达性信任域：{trust_region_text}',
        '',
        '| 指标 | 数值 |',
        '|---|---:|',
        f"| 代理生成候选 | {decision['generated_candidate_count']} |",
        f"| 真实复核候选 | {decision['exact_candidate_count']} |",
        f"| MST 当前真实成本 | {number(decision['baseline_true_cost'])} |",
        f"| 最佳真实成本 | {number(decision['best_true_cost'])} |",
        f"| 相对 MST 改进 | {percent(decision['true_cost_improvement_vs_baseline'])} |",
        f"| 真实候选池 Spearman | {number(decision['exact_pool_spearman'])} |",
        f"| 真实候选池选择后悔 | {percent(decision['exact_pool_selection_regret'])} |",
        '',
        '## 标签求解器一致性',
        '',
        f"- 历史基线成本：{number(oracle['historical_baseline_cost'])}",
        f"- 当前基线成本：{number(oracle['current_baseline_cost'])}",
        f"- 相对漂移：{percent(oracle['relative_drift'])}",
        '',
        '## 结论',
        '',
    ]
    lines.extend(f'- {conclusion}' for conclusion in conclusions)
    lines.append('')
    return '\n'.join(lines)


def build_parser() -> argparse.ArgumentParser:
    """
    构造分析脚本命令行参数。

    输入：无。
    输出：接受实验报告和可选输出目录的参数解析器。
    逻辑：默认把分析 JSON 和 Markdown 写到原实验报告旁边。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output-dir', type=Path, default=None)
    return parser


def main(argv=None) -> dict:
    """
    读取实验报告并写出紧凑 JSON 与 Markdown 分析。

    输入：可选命令行参数序列。
    输出：分析字典。
    逻辑：输出目录默认为报告所在目录，不修改原始实验报告和模型检查点。
    """

    args = build_parser().parse_args(argv)
    with args.report.open('r', encoding='utf-8') as handle:
        report = json.load(handle)
    analysis = analyze_report(report)
    output_dir = args.output_dir or args.report.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'experiment_analysis.json').open('w', encoding='utf-8') as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2, allow_nan=False)
    (output_dir / 'experiment_analysis.md').write_text(
        render_markdown(analysis),
        encoding='utf-8',
    )
    return analysis


if __name__ == '__main__':
    main()
