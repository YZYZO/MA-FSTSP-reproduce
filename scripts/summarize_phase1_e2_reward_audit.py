"""汇总 E2 真实奖励审计、代理排序反转与硬负样本质量。"""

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
    """构造奖励审计汇总参数；输入为空，输出命令行解析器。"""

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


def _pairwise_order_accuracy(evaluations: list[dict]) -> dict:
    """
    计算同实例代理排序与真实排序的成对一致率。

    输入：已完成候选评价列表。
    输出：可比较对数、同序对数和一致率。
    逻辑：代理或真实成本近似相等的对不强行判定顺序。
    """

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
            concordant += (proxy_delta > 0) == (exact_delta > 0)
    return {
        'comparable_pair_count': comparable,
        'concordant_pair_count': concordant,
        'accuracy': concordant / comparable if comparable else None,
    }


def _candidate_row(instance_id: str, evaluation: dict, baseline: dict) -> dict:
    """把候选评价压平为 CSV 行，并计算相对 MST 的代理与真实改进。"""

    sizes = [int(value) for value in evaluation['group_sizes']]
    customer_count = sum(sizes)
    proxy_improvement = (
        float(baseline['proxy_cost']) - float(evaluation['proxy_cost'])
    ) / float(baseline['proxy_cost'])
    exact_improvement = (
        float(baseline['cost']) - float(evaluation['cost'])
    ) / float(baseline['cost'])
    return {
        'instance_id': instance_id,
        'candidate_id': evaluation['candidate_id'],
        'sources': '|'.join(evaluation['sources']),
        'proxy_cost': float(evaluation['proxy_cost']),
        'exact_cost': float(evaluation['cost']),
        'proxy_improvement_vs_mst': proxy_improvement,
        'exact_improvement_vs_mst': exact_improvement,
        'ranking_reversal_vs_mst': (proxy_improvement > 0) != (exact_improvement > 0),
        'active_depots': sum(value > 0 for value in sizes),
        'empty_depots': sum(value == 0 for value in sizes),
        'max_group_share': max(sizes, default=0) / max(customer_count, 1),
        'group_sizes': '-'.join(str(value) for value in sizes),
        'phase2_seconds': float(evaluation['phase2_seconds']),
        'phase3_seconds': float(evaluation['phase3_seconds']),
        'all_groups_optimal': bool(
            evaluation['solver_quality']['all_groups_optimal']
        ),
        'max_relative_gap': float(
            evaluation['solver_quality']['max_relative_gap']
        ),
    }


def summarize_reward_audit(args: argparse.Namespace) -> dict:
    """
    生成逐候选表、逐实例选择后悔和总体奖励可靠性结论。

    输入：真实审计目录和汇总输出目录。
    输出：总体报告字典。
    逻辑：代理最优与真实最优分开报告，不把限时可行解冒充严格最优值。
    """

    manifest_path = Path(args.audit_dir) / 'audit_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    candidate_rows = []
    instance_rows = []
    failed_candidates = []
    for report_path in sorted((Path(args.audit_dir) / 'instances').glob('*.json')):
        report = json.loads(report_path.read_text(encoding='utf-8'))
        evaluations = [
            value
            for value in report.get('evaluations', {}).values()
            if value.get('status') == 'complete'
        ]
        failed_candidates.extend(
            {
                'instance_id': report['instance_id'],
                'candidate_id': value.get('candidate_id'),
                'sources': value.get('sources', []),
                'error_type': value.get('error_type'),
                'error_message': value.get('error_message'),
            }
            for value in report.get('evaluations', {}).values()
            if value.get('status') != 'complete'
        )
        baseline = next(
            (value for value in evaluations if 'mst' in value.get('sources', [])),
            None,
        )
        if baseline is None:
            continue
        proxy_order = sorted(evaluations, key=lambda value: value['proxy_cost'])
        exact_order = sorted(evaluations, key=lambda value: value['cost'])
        proxy_rank = {
            value['candidate_id']: rank for rank, value in enumerate(proxy_order, start=1)
        }
        exact_rank = {
            value['candidate_id']: rank for rank, value in enumerate(exact_order, start=1)
        }
        for evaluation in evaluations:
            row = _candidate_row(report['instance_id'], evaluation, baseline)
            row['proxy_rank'] = proxy_rank[evaluation['candidate_id']]
            row['exact_rank'] = exact_rank[evaluation['candidate_id']]
            candidate_rows.append(row)

        proxy_best = proxy_order[0]
        exact_best = exact_order[0]
        collapsed = [
            value
            for value in evaluations
            if any(source.startswith('collapsed_') for source in value.get('sources', []))
        ]
        best_collapsed = min(collapsed, key=lambda value: value['cost']) if collapsed else None
        order_metric = _pairwise_order_accuracy(evaluations)
        instance_rows.append({
            'instance_id': report['instance_id'],
            'candidate_count': len(evaluations),
            'mst_exact_cost': float(baseline['cost']),
            'proxy_best_candidate': proxy_best['candidate_id'],
            'proxy_best_sources': '|'.join(proxy_best['sources']),
            'proxy_best_predicted_improvement': (
                float(baseline['proxy_cost']) - float(proxy_best['proxy_cost'])
            ) / float(baseline['proxy_cost']),
            'proxy_best_exact_improvement': (
                float(baseline['cost']) - float(proxy_best['cost'])
            ) / float(baseline['cost']),
            'exact_best_candidate': exact_best['candidate_id'],
            'exact_best_sources': '|'.join(exact_best['sources']),
            'exact_best_improvement': (
                float(baseline['cost']) - float(exact_best['cost'])
            ) / float(baseline['cost']),
            'selection_regret': (
                float(proxy_best['cost']) - float(exact_best['cost'])
            ) / float(exact_best['cost']),
            'best_collapsed_exact_improvement': (
                None
                if best_collapsed is None
                else (
                    float(baseline['cost']) - float(best_collapsed['cost'])
                ) / float(baseline['cost'])
            ),
            'pairwise_order_accuracy': order_metric['accuracy'],
            'comparable_pair_count': order_metric['comparable_pair_count'],
            'all_candidates_optimal': all(
                bool(value['solver_quality']['all_groups_optimal'])
                for value in evaluations
            ),
            'max_solver_gap': max(
                float(value['solver_quality']['max_relative_gap'])
                for value in evaluations
            ),
        })

    valid_order = [
        row['pairwise_order_accuracy']
        for row in instance_rows
        if row['pairwise_order_accuracy'] is not None
    ]
    valid_collapsed = [
        row['best_collapsed_exact_improvement']
        for row in instance_rows
        if row['best_collapsed_exact_improvement'] is not None
    ]
    hard_negative_paths = sorted(
        (Path(args.audit_dir) / 'hard_negative_dataset').glob('*.npz')
    )
    expected_instance_count = len(manifest.get('audit_instance_ids', []))
    summary_complete = (
        bool(instance_rows)
        and len(instance_rows) == expected_instance_count
        and not failed_candidates
        and manifest.get('status') == 'complete'
    )
    payload = {
        'schema_version': 1,
        'stage': 'E2-reward-audit-summary',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'complete' if summary_complete else 'partial',
        'audit_manifest_status': manifest.get('status'),
        'instance_count': len(instance_rows),
        'complete_candidate_count': len(candidate_rows),
        'failed_candidate_count': len(failed_candidates),
        'mean_pairwise_order_accuracy': float(np.mean(valid_order)) if valid_order else None,
        'mean_proxy_selection_regret': (
            float(np.mean([row['selection_regret'] for row in instance_rows]))
            if instance_rows else None
        ),
        'mean_proxy_selected_exact_improvement_vs_mst': (
            float(np.mean([row['proxy_best_exact_improvement'] for row in instance_rows]))
            if instance_rows else None
        ),
        'mean_exact_best_improvement_vs_mst': (
            float(np.mean([row['exact_best_improvement'] for row in instance_rows]))
            if instance_rows else None
        ),
        'mean_best_collapsed_exact_improvement_vs_mst': (
            float(np.mean(valid_collapsed)) if valid_collapsed else None
        ),
        'ranking_reversal_vs_mst_count': sum(
            bool(row['ranking_reversal_vs_mst']) for row in candidate_rows
        ),
        'all_candidate_optimal_instance_count': sum(
            bool(row['all_candidates_optimal']) for row in instance_rows
        ),
        'hard_negative_npz_count': len(hard_negative_paths),
        'audit_instance_ids': manifest.get('audit_instance_ids', []),
        'future_split_rule': (
            '这些实例一旦进入成本代理硬负样本训练，必须从后续策略验证集排除。'
        ),
        'instance_rows': instance_rows,
        'failed_candidates': failed_candidates,
    }

    output_dir = Path(args.output_dir)
    _write_json(output_dir / 'audit_summary.json', payload)
    if candidate_rows:
        with (output_dir / 'candidate_comparison.csv').open(
            'w', encoding='utf-8-sig', newline=''
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(candidate_rows[0]))
            writer.writeheader()
            writer.writerows(candidate_rows)
    if instance_rows:
        with (output_dir / 'instance_summary.csv').open(
            'w', encoding='utf-8-sig', newline=''
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(instance_rows[0]))
            writer.writeheader()
            writer.writerows(instance_rows)

    hard_negative_manifest = {
        'schema_version': 1,
        'role': 'cost_surrogate_hard_negative_dataset',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'npz_count': len(hard_negative_paths),
        'files': [str(path) for path in hard_negative_paths],
        'source_instance_ids': manifest.get('audit_instance_ids', []),
        'validation_exclusion_required': True,
        'solver_protocol': manifest.get('solver_protocol'),
    }
    _write_json(
        Path(args.audit_dir) / 'hard_negative_dataset' / 'manifest.json',
        hard_negative_manifest,
    )

    lines = [
        '# E2 真实奖励审计',
        '',
        '> 本报告比较冻结成本代理排序与限时真实 Phase 2+3 排序。',
        '',
        '| 实例 | 代理最优来源 | 代理预测改进 | 真实改进 | 选择后悔 | 成对排序准确率 | 最大求解 gap |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for row in instance_rows:
        lines.append(
            f'| {row["instance_id"]} | {row["proxy_best_sources"]} | '
            f'{row["proxy_best_predicted_improvement"]:.2%} | '
            f'{row["proxy_best_exact_improvement"]:.2%} | '
            f'{row["selection_regret"]:.2%} | '
            f'{row["pairwise_order_accuracy"]:.2%} | '
            f'{row["max_solver_gap"]:.2%} |'
        )
    lines.extend([
        '',
        '## 总体诊断',
        '',
        f'- 实例数：{payload["instance_count"]}。',
        f'- 完成候选：{payload["complete_candidate_count"]}；失败候选：{payload["failed_candidate_count"]}。',
        f'- 平均成对排序准确率：{payload["mean_pairwise_order_accuracy"]:.2%}。'
        if payload['mean_pairwise_order_accuracy'] is not None
        else '- 平均成对排序准确率：不可计算。',
        f'- 代理所选划分的平均真实改进：{payload["mean_proxy_selected_exact_improvement_vs_mst"]:.2%}。'
        if payload['mean_proxy_selected_exact_improvement_vs_mst'] is not None
        else '- 代理所选划分的平均真实改进：不可计算。',
        f'- 平均选择后悔：{payload["mean_proxy_selection_regret"]:.2%}。'
        if payload['mean_proxy_selection_regret'] is not None
        else '- 平均选择后悔：不可计算。',
        f'- 已导出硬负样本：{payload["hard_negative_npz_count"]} 个。',
        '',
        '> 审计实例若用于重训成本代理，必须从下一轮策略验证集中排除，避免数据泄漏。',
    ])
    (output_dir / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return payload


def main() -> None:
    """解析参数并生成 E2 奖励审计汇总。"""

    args = build_parser().parse_args()
    report = summarize_reward_audit(args)
    print(
        f'E2 奖励审计汇总：实例={report["instance_count"]}，'
        f'硬负样本={report["hard_negative_npz_count"]}，状态={report["status"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
