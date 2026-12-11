"""汇总 E2c 平衡约束试验的可行性、平衡代价与代理选择质量。"""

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
    """构造 E2c 汇总参数；输入为空，输出命令行参数解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser


def _write_json(path: Path, payload: dict) -> None:
    """写出 UTF-8 JSON；输入路径和字典，无返回值。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    """写出字典列表 CSV；空列表只创建空文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8-sig')
        return
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _relative_improvement(baseline_cost: float, candidate_cost: float) -> float:
    """计算候选相对基线的成本下降比例；正值表示候选更好。"""

    return (float(baseline_cost) - float(candidate_cost)) / float(baseline_cost)


def _pairwise_order_accuracy(evaluations: list[dict]) -> dict:
    """
    计算可行候选中代理成本与真实成本的成对顺序一致率。

    输入：完整候选评价列表。
    输出：可比较对、同序对和一致率。
    逻辑：代理或真实成本相等的候选对不参与分母。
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
            concordant += int((proxy_delta > 0) == (exact_delta > 0))
    return {
        'comparable_pair_count': comparable,
        'concordant_pair_count': concordant,
        'accuracy': concordant / comparable if comparable else None,
    }


def _source_metadata(evaluation: dict, source: str) -> dict:
    """读取某来源的投影诊断；不存在时返回空字典。"""

    return dict(
        evaluation.get('candidate_metadata', {})
        .get('source_metadata', {})
        .get(source, {})
    )


def _candidate_row(
    instance_id: str,
    evaluation: dict,
    repair_baseline: dict,
    proxy_rank: int,
    exact_rank: int,
) -> dict:
    """把一个候选压平为逐候选 CSV 行并计算相对修复基线的表现。"""

    balance = evaluation.get('candidate_metadata', {}).get('balance', {})
    sizes = [int(value) for value in evaluation.get('group_sizes', [])]
    return {
        'instance_id': instance_id,
        'candidate_id': evaluation['candidate_id'],
        'sources': '|'.join(evaluation.get('sources', [])),
        'balance_feasible': bool(balance.get('feasible', False)),
        'group_sizes': '-'.join(str(value) for value in sizes),
        'active_depots': int(sum(value > 0 for value in sizes)),
        'max_group_share': max(sizes, default=0) / max(sum(sizes), 1),
        'group_size_cv': balance.get('group_size_cv'),
        'proxy_cost': float(evaluation['proxy_cost']),
        'exact_cost': float(evaluation['cost']),
        'proxy_rank_among_feasible': proxy_rank,
        'exact_rank_among_feasible': exact_rank,
        'exact_improvement_vs_mst_repair': _relative_improvement(
            repair_baseline['cost'], evaluation['cost']
        ),
        'phase2_seconds': float(evaluation['phase2_seconds']),
        'phase3_seconds': float(evaluation['phase3_seconds']),
        'all_groups_optimal': bool(
            evaluation['solver_quality']['all_groups_optimal']
        ),
        'max_relative_gap': float(
            evaluation['solver_quality']['max_relative_gap']
        ),
    }


def _source_rows(
    instance_id: str,
    evaluations: list[dict],
    repair_baseline: dict,
) -> list[dict]:
    """
    展开候选共享来源，生成逐算法投影表现。

    输入：实例评价与修复基线。
    输出：每个来源一行，允许多个来源对应同一去重候选。
    """

    rows = []
    for evaluation in evaluations:
        balance = evaluation.get('candidate_metadata', {}).get('balance', {})
        for source in evaluation.get('sources', []):
            metadata = _source_metadata(evaluation, source)
            rows.append({
                'instance_id': instance_id,
                'source': source,
                'candidate_id': evaluation['candidate_id'],
                'balance_feasible': bool(balance.get('feasible', False)),
                'raw_group_sizes': '-'.join(
                    str(value) for value in metadata.get('raw_group_sizes', [])
                ),
                'projection_changed_fraction': metadata.get(
                    'projection_changed_fraction',
                    metadata.get('changed_fraction'),
                ),
                'proxy_cost': float(evaluation['proxy_cost']),
                'exact_cost': float(evaluation['cost']),
                'exact_improvement_vs_mst_repair': _relative_improvement(
                    repair_baseline['cost'], evaluation['cost']
                ),
            })
    return rows


def _mean(rows: list[dict], key: str) -> float | None:
    """计算非空数值列均值；没有数值时返回空。"""

    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _render_readme(payload: dict) -> str:
    """把总体指标渲染为便于下载后查看的中文摘要。"""

    def percent(value: float | None) -> str:
        return 'NA' if value is None else f'{100.0 * float(value):.2f}%'

    criteria = payload['success_criteria']
    return '\n'.join([
        '# E2c 客户数量平衡约束试验',
        '',
        f'- 状态：{payload["status"]}',
        f'- 完成实例：{payload["instance_count"]}',
        f'- 可行候选比例：{percent(payload["feasible_candidate_rate"])}',
        f'- MST 平衡修复平均成本变化：{percent(payload["mean_balance_price_vs_original_mst"])}',
        f'- 代理成对排序准确率：{percent(payload["mean_pairwise_order_accuracy"])}',
        f'- 代理选择后悔：{percent(payload["mean_proxy_selection_regret"])}',
        f'- 代理所选候选相对 MST-Repair 的真实改进：{percent(payload["mean_proxy_selected_exact_improvement_vs_mst_repair"])}',
        f'- 候选池真实最优相对 MST-Repair 的改进：{percent(payload["mean_exact_best_improvement_vs_mst_repair"])}',
        '',
        '## 预设判据',
        '',
        f'- 全部正式候选满足平衡约束：{criteria["all_formal_candidates_feasible"]}',
        f'- 代理排序准确率不低于 80%：{criteria["pairwise_accuracy_at_least_80_percent"]}',
        f'- 代理选择后悔不高于 2%：{criteria["selection_regret_at_most_2_percent"]}',
        f'- 平衡修复平均成本增加不高于 10%：{criteria["balance_price_at_most_10_percent"]}',
        '',
        'Original-MST 只用于测量加约束的代价；正式成本基线是 MST-Repair。',
        '十种方法本轮没有重新训练，结果只表示其原始 logits 经共同最小费用流投影后的表现。',
        '',
    ])


def summarize_balance_pilot(args: argparse.Namespace) -> dict:
    """
    汇总 E2c 实例报告并执行预设成功判据。

    输入：真实审计目录和汇总输出目录。
    输出：完整总体报告。
    逻辑：Original-MST 仅测平衡代价，所有排序和选择指标以可行候选及 MST-Repair 为准。
    """

    audit_dir = Path(args.audit_dir)
    manifest = json.loads(
        (audit_dir / 'balance_pilot_manifest.json').read_text(encoding='utf-8')
    )
    candidate_rows: list[dict] = []
    source_rows: list[dict] = []
    instance_rows: list[dict] = []
    failed_candidates: list[dict] = []
    formal_candidate_count = 0
    feasible_formal_count = 0

    for report_path in sorted((audit_dir / 'instances').glob('*.json')):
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
        original = next(
            (item for item in evaluations if 'original_mst' in item.get('sources', [])),
            None,
        )
        repair = next(
            (item for item in evaluations if 'mst_repair' in item.get('sources', [])),
            None,
        )
        if original is None or repair is None:
            continue

        # Original-MST 可违反新约束，因此不进入正式候选排序和可行率分母。
        formal = [
            item
            for item in evaluations
            if 'original_mst' not in item.get('sources', [])
            or 'mst_repair' in item.get('sources', [])
        ]
        feasible = [
            item
            for item in formal
            if item.get('candidate_metadata', {})
            .get('balance', {})
            .get('feasible', False)
        ]
        formal_candidate_count += len(formal)
        feasible_formal_count += len(feasible)
        if not feasible:
            continue

        proxy_order = sorted(feasible, key=lambda item: float(item['proxy_cost']))
        exact_order = sorted(feasible, key=lambda item: float(item['cost']))
        proxy_ranks = {
            item['candidate_id']: rank
            for rank, item in enumerate(proxy_order, start=1)
        }
        exact_ranks = {
            item['candidate_id']: rank
            for rank, item in enumerate(exact_order, start=1)
        }
        for evaluation in evaluations:
            candidate_rows.append(_candidate_row(
                report['instance_id'],
                evaluation,
                repair,
                proxy_ranks.get(evaluation['candidate_id'], 0),
                exact_ranks.get(evaluation['candidate_id'], 0),
            ))
        source_rows.extend(
            _source_rows(report['instance_id'], evaluations, repair)
        )

        proxy_best = proxy_order[0]
        exact_best = exact_order[0]
        order_metric = _pairwise_order_accuracy(feasible)
        repair_metadata = _source_metadata(repair, 'mst_repair')
        instance_rows.append({
            'instance_id': report['instance_id'],
            'complete_candidate_count': len(evaluations),
            'formal_candidate_count': len(formal),
            'feasible_formal_candidate_count': len(feasible),
            'original_mst_feasible': bool(
                original.get('candidate_metadata', {})
                .get('balance', {})
                .get('feasible', False)
            ),
            'original_mst_cost': float(original['cost']),
            'mst_repair_cost': float(repair['cost']),
            'mst_repair_changed_fraction': repair_metadata.get(
                'changed_fraction', 0.0
            ),
            'balance_price_vs_original_mst': (
                float(repair['cost']) - float(original['cost'])
            ) / float(original['cost']),
            'proxy_best_sources': '|'.join(proxy_best.get('sources', [])),
            'proxy_best_exact_improvement_vs_mst_repair': _relative_improvement(
                repair['cost'], proxy_best['cost']
            ),
            'exact_best_sources': '|'.join(exact_best.get('sources', [])),
            'exact_best_improvement_vs_mst_repair': _relative_improvement(
                repair['cost'], exact_best['cost']
            ),
            'proxy_selection_regret': (
                float(proxy_best['cost']) - float(exact_best['cost'])
            ) / float(exact_best['cost']),
            'pairwise_order_accuracy': order_metric['accuracy'],
            'comparable_pair_count': order_metric['comparable_pair_count'],
            'all_candidates_optimal': all(
                bool(item['solver_quality']['all_groups_optimal'])
                for item in evaluations
            ),
            'max_solver_gap': max(
                float(item['solver_quality']['max_relative_gap'])
                for item in evaluations
            ),
        })

    expected_count = len(manifest.get('audit_instance_ids', []))
    summary_complete = (
        bool(instance_rows)
        and len(instance_rows) == expected_count
        and not failed_candidates
        and manifest.get('status') == 'complete'
    )
    feasible_rate = (
        feasible_formal_count / formal_candidate_count
        if formal_candidate_count else None
    )
    mean_order = _mean(instance_rows, 'pairwise_order_accuracy')
    mean_regret = _mean(instance_rows, 'proxy_selection_regret')
    mean_balance_price = _mean(instance_rows, 'balance_price_vs_original_mst')
    payload = {
        'schema_version': 1,
        'stage': 'E2c-balance-pilot-summary',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'complete' if summary_complete else 'partial',
        'audit_manifest_status': manifest.get('status'),
        'balance_protocol': manifest.get('balance_protocol', {}),
        'instance_count': len(instance_rows),
        'complete_candidate_count': len(candidate_rows),
        'failed_candidate_count': len(failed_candidates),
        'formal_candidate_count': formal_candidate_count,
        'feasible_formal_candidate_count': feasible_formal_count,
        'feasible_candidate_rate': feasible_rate,
        'mean_mst_repair_changed_fraction': _mean(
            instance_rows, 'mst_repair_changed_fraction'
        ),
        'mean_balance_price_vs_original_mst': mean_balance_price,
        'mean_pairwise_order_accuracy': mean_order,
        'mean_proxy_selection_regret': mean_regret,
        'mean_proxy_selected_exact_improvement_vs_mst_repair': _mean(
            instance_rows,
            'proxy_best_exact_improvement_vs_mst_repair',
        ),
        'mean_exact_best_improvement_vs_mst_repair': _mean(
            instance_rows,
            'exact_best_improvement_vs_mst_repair',
        ),
        'original_mst_feasible_instance_count': sum(
            bool(row['original_mst_feasible']) for row in instance_rows
        ),
        'all_candidate_optimal_instance_count': sum(
            bool(row['all_candidates_optimal']) for row in instance_rows
        ),
        'success_criteria': {
            'all_formal_candidates_feasible': feasible_rate == 1.0,
            'pairwise_accuracy_at_least_80_percent': (
                mean_order is not None and mean_order >= 0.8
            ),
            'selection_regret_at_most_2_percent': (
                mean_regret is not None and mean_regret <= 0.02
            ),
            'balance_price_at_most_10_percent': (
                mean_balance_price is not None and mean_balance_price <= 0.10
            ),
        },
        'audit_instance_ids': manifest.get('audit_instance_ids', []),
        'instance_rows': instance_rows,
        'failed_candidates': failed_candidates,
        'interpretation_scope': (
            '本轮比较共同平衡投影后的受控结构，不代表十篇原论文已完成约束感知重训练。'
        ),
    }

    output_dir = Path(args.output_dir)
    _write_json(output_dir / 'balance_pilot_summary.json', payload)
    _write_csv(output_dir / 'balance_pilot_candidates.csv', candidate_rows)
    _write_csv(output_dir / 'balance_pilot_sources.csv', source_rows)
    _write_csv(output_dir / 'balance_pilot_instances.csv', instance_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'README.md').write_text(
        _render_readme(payload), encoding='utf-8'
    )
    return payload


def main() -> None:
    """解析参数、生成 E2c 汇总并打印关键指标。"""

    args = build_parser().parse_args()
    payload = summarize_balance_pilot(args)
    print(
        f'E2c 汇总完成：状态={payload["status"]}，'
        f'实例={payload["instance_count"]}，'
        f'可行率={payload["feasible_candidate_rate"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
