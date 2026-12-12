"""配对汇总 E2d 的 5--15 与 3--17 客户数量边界。"""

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


# 只比较能帮助确定约束强度的代表候选，避免再次把明显坍缩模型纳入排序分母。
REPRESENTATIVE_SOURCES = (
    'mst_repair',
    'balanced_nearest',
    'ncc',
    'glop',
    'constrained_teacher',
)


def build_parser() -> argparse.ArgumentParser:
    """构造严格协议、放宽协议和汇总目录参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-audit-dir', type=Path, required=True)
    parser.add_argument('--relaxed-audit-dir', type=Path, required=True)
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


def _load_manifest(audit_dir: Path) -> dict:
    """读取平衡试验清单；输入审计目录，输出清单字典。"""

    return json.loads(
        (Path(audit_dir) / 'balance_pilot_manifest.json').read_text(
            encoding='utf-8'
        )
    )


def _load_reports(audit_dir: Path) -> dict[str, dict]:
    """读取全部实例报告；输入审计目录，输出按实例编号索引的字典。"""

    reports = {}
    for path in sorted((Path(audit_dir) / 'instances').glob('*.json')):
        report = json.loads(path.read_text(encoding='utf-8'))
        reports[report['instance_id']] = report
    return reports


def _completed_evaluations(report: dict) -> list[dict]:
    """提取状态完整的候选评价；输入实例报告，输出候选列表。"""

    return [
        item
        for item in report.get('evaluations', {}).values()
        if item.get('status') == 'complete'
    ]


def _has_source(evaluation: dict, source: str) -> bool:
    """判断候选是否包含指定来源。"""

    return source in evaluation.get('sources', [])


def _find_source(evaluations: list[dict], source: str) -> dict | None:
    """按来源查找候选；未找到时返回空。"""

    return next(
        (item for item in evaluations if _has_source(item, source)), None
    )


def _source_metadata(evaluation: dict, source: str) -> dict:
    """读取一个来源的投影或修复诊断。"""

    return dict(
        evaluation.get('candidate_metadata', {})
        .get('source_metadata', {})
        .get(source, {})
    )


def _is_feasible(evaluation: dict) -> bool:
    """读取候选生成阶段记录的平衡可行性。"""

    return bool(
        evaluation.get('candidate_metadata', {})
        .get('balance', {})
        .get('feasible', False)
    )


def _relative_change(reference: float, value: float) -> float:
    """计算 value 相对 reference 的有符号变化；正值表示成本增加。"""

    return (float(value) - float(reference)) / float(reference)


def _pairwise_order_accuracy(evaluations: list[dict]) -> dict:
    """
    计算代表候选中代理与真实成本的成对顺序一致率。

    输入：同一实例的可行候选。
    输出：可比较对数、同序对数和准确率。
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


def _mean(rows: list[dict], key: str) -> float | None:
    """计算字典行中指定非空数值列的均值。"""

    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _protocol_instance_row(
    protocol_name: str,
    report: dict,
    original: dict,
) -> tuple[dict, list[dict]]:
    """
    汇总一个协议在一个实例上的代表候选。

    输入：协议名、协议报告和严格协议中的 Original-MST。
    输出：实例级指标及逐来源行。
    逻辑：Original-MST 只提供共同参照，不参与可行候选排序。
    """

    evaluations = _completed_evaluations(report)
    repair = _find_source(evaluations, 'mst_repair')
    if repair is None:
        raise ValueError(f'{report["instance_id"]} 缺少 MST-Repair。')
    candidates = [
        item
        for item in evaluations
        if _is_feasible(item)
        and any(_has_source(item, source) for source in REPRESENTATIVE_SOURCES)
    ]
    proxy_order = sorted(candidates, key=lambda item: float(item['proxy_cost']))
    exact_order = sorted(candidates, key=lambda item: float(item['cost']))
    proxy_rank = {
        item['candidate_id']: rank
        for rank, item in enumerate(proxy_order, start=1)
    }
    exact_rank = {
        item['candidate_id']: rank
        for rank, item in enumerate(exact_order, start=1)
    }
    proxy_best = proxy_order[0]
    exact_best = exact_order[0]
    order = _pairwise_order_accuracy(candidates)
    repair_metadata = _source_metadata(repair, 'mst_repair')
    original_cost = float(original['cost'])
    repair_cost = float(repair['cost'])
    best_cost = float(exact_best['cost'])

    source_rows = []
    for evaluation in candidates:
        for source in REPRESENTATIVE_SOURCES:
            if not _has_source(evaluation, source):
                continue
            metadata = _source_metadata(evaluation, source)
            source_rows.append({
                'protocol': protocol_name,
                'instance_id': report['instance_id'],
                'source': source,
                'candidate_id': evaluation['candidate_id'],
                'group_sizes': '-'.join(
                    str(value) for value in evaluation.get('group_sizes', [])
                ),
                'projection_changed_fraction': metadata.get(
                    'projection_changed_fraction',
                    metadata.get('changed_fraction'),
                ),
                'proxy_rank': proxy_rank[evaluation['candidate_id']],
                'exact_rank': exact_rank[evaluation['candidate_id']],
                'proxy_cost': float(evaluation['proxy_cost']),
                'exact_cost': float(evaluation['cost']),
                'exact_improvement_vs_repair': (
                    repair_cost - float(evaluation['cost'])
                ) / repair_cost,
                'exact_price_vs_original_mst': _relative_change(
                    original_cost, evaluation['cost']
                ),
            })

    row = {
        'protocol': protocol_name,
        'instance_id': report['instance_id'],
        'candidate_count': len(candidates),
        'all_candidates_feasible': all(_is_feasible(item) for item in candidates),
        'original_mst_cost': original_cost,
        'mst_repair_cost': repair_cost,
        'mst_repair_changed_fraction': repair_metadata.get('changed_fraction'),
        'mst_repair_price_vs_original_mst': _relative_change(
            original_cost, repair_cost
        ),
        'observed_best_cost': best_cost,
        'observed_best_sources': '|'.join(exact_best.get('sources', [])),
        'observed_best_price_vs_original_mst': _relative_change(
            original_cost, best_cost
        ),
        'proxy_best_sources': '|'.join(proxy_best.get('sources', [])),
        'proxy_selection_regret': (
            float(proxy_best['cost']) - best_cost
        ) / best_cost,
        'pairwise_order_accuracy': order['accuracy'],
        'comparable_pair_count': order['comparable_pair_count'],
        'all_candidates_optimal': all(
            bool(item['solver_quality']['all_groups_optimal'])
            for item in candidates
        ),
        'max_solver_gap': max(
            float(item['solver_quality']['max_relative_gap'])
            for item in candidates
        ),
    }
    return row, source_rows


def _aggregate_protocol(
    name: str,
    manifest: dict,
    instance_rows: list[dict],
) -> dict:
    """聚合一个边界协议的五实例均值与预设判据。"""

    feasible = bool(instance_rows) and all(
        bool(row['all_candidates_feasible']) for row in instance_rows
    )
    repair_price = _mean(instance_rows, 'mst_repair_price_vs_original_mst')
    observed_price = _mean(
        instance_rows, 'observed_best_price_vs_original_mst'
    )
    regret = _mean(instance_rows, 'proxy_selection_regret')
    pairwise = _mean(instance_rows, 'pairwise_order_accuracy')
    return {
        'protocol': name,
        'bounds': manifest.get('balance_protocol', {}),
        'instance_count': len(instance_rows),
        'all_candidates_feasible': feasible,
        'mean_mst_repair_changed_fraction': _mean(
            instance_rows, 'mst_repair_changed_fraction'
        ),
        'mean_mst_repair_price_vs_original_mst': repair_price,
        'mean_observed_best_price_vs_original_mst': observed_price,
        'mean_proxy_selection_regret': regret,
        'mean_pairwise_order_accuracy': pairwise,
        'all_candidate_optimal_instance_count': sum(
            bool(row['all_candidates_optimal']) for row in instance_rows
        ),
        'criteria': {
            'all_representative_candidates_feasible': feasible,
            'repair_price_at_most_10_percent': (
                repair_price is not None and repair_price <= 0.10
            ),
            'observed_best_price_at_most_10_percent': (
                observed_price is not None and observed_price <= 0.10
            ),
            'proxy_selection_regret_at_most_2_percent': (
                regret is not None and regret <= 0.02
            ),
            'pairwise_accuracy_at_least_80_percent': (
                pairwise is not None and pairwise >= 0.80
            ),
        },
    }


def _aggregate_sources(source_rows: list[dict]) -> list[dict]:
    """按协议和候选来源汇总投影改动、成本和名次。"""

    output = []
    keys = sorted({(row['protocol'], row['source']) for row in source_rows})
    for protocol, source in keys:
        rows = [
            row
            for row in source_rows
            if row['protocol'] == protocol and row['source'] == source
        ]
        output.append({
            'protocol': protocol,
            'source': source,
            'instance_count': len(rows),
            'mean_projection_changed_fraction': _mean(
                rows, 'projection_changed_fraction'
            ),
            'mean_exact_rank': _mean(rows, 'exact_rank'),
            'mean_exact_improvement_vs_repair': _mean(
                rows, 'exact_improvement_vs_repair'
            ),
            'mean_exact_price_vs_original_mst': _mean(
                rows, 'exact_price_vs_original_mst'
            ),
            'win_count_vs_repair': sum(
                float(row['exact_improvement_vs_repair']) > 1e-9
                for row in rows
            ),
        })
    return output


def _render_readme(payload: dict) -> str:
    """生成下载后可直接阅读的中文敏感性试验摘要。"""

    def percent(value: float | None) -> str:
        return 'NA' if value is None else f'{100.0 * float(value):.2f}%'

    lines = [
        '# E2d 平衡边界敏感性试验',
        '',
        f'- 状态：{payload["status"]}',
        f'- 配对实例数：{payload["paired_instance_count"]}',
        '',
        '| 协议 | MST修复客户比例 | MST修复成本变化 | 候选池最佳可行成本变化 | 头部排序准确率 | 选择后悔 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for protocol in payload['protocol_summaries']:
        lines.append(
            f'| {protocol["protocol"]} '
            f'| {percent(protocol["mean_mst_repair_changed_fraction"])} '
            f'| {percent(protocol["mean_mst_repair_price_vs_original_mst"])} '
            f'| {percent(protocol["mean_observed_best_price_vs_original_mst"])} '
            f'| {percent(protocol["mean_pairwise_order_accuracy"])} '
            f'| {percent(protocol["mean_proxy_selection_regret"])} |'
        )
    lines.extend([
        '',
        f'- 3--17 是否可冻结：{payload["decision"]["freeze_relaxed_protocol"]}',
        f'- 判断：{payload["decision"]["reason"]}',
        '',
        '“候选池最佳可行成本变化”只是本候选池内观察值，不是约束问题全局最优代价。',
        '本试验只选择问题协议，不形成十种论文方法的正式排名。',
        '',
    ])
    return '\n'.join(lines)


def summarize_balance_sensitivity(args: argparse.Namespace) -> dict:
    """
    对齐两个协议的同五实例，生成边界敏感性结论。

    输入：5--15、3--17 审计目录和输出目录。
    输出：总体 JSON 字典。
    逻辑：共同 Original-MST 来自严格协议，避免重复昂贵真实求解。
    """

    strict_manifest = _load_manifest(args.strict_audit_dir)
    relaxed_manifest = _load_manifest(args.relaxed_audit_dir)
    strict_reports = _load_reports(args.strict_audit_dir)
    relaxed_reports = _load_reports(args.relaxed_audit_dir)
    paired_ids = sorted(set(strict_reports) & set(relaxed_reports))
    protocol_rows: list[dict] = []
    source_rows: list[dict] = []
    failed_instances: list[dict] = []

    for instance_id in paired_ids:
        strict_report = strict_reports[instance_id]
        relaxed_report = relaxed_reports[instance_id]
        original = _find_source(
            _completed_evaluations(strict_report), 'original_mst'
        )
        if original is None:
            failed_instances.append({
                'instance_id': instance_id,
                'reason': '严格协议缺少 Original-MST。',
            })
            continue
        try:
            strict_row, strict_sources = _protocol_instance_row(
                'strict_5_15', strict_report, original
            )
            relaxed_row, relaxed_sources = _protocol_instance_row(
                'relaxed_3_17', relaxed_report, original
            )
        except (ValueError, IndexError) as error:
            failed_instances.append({
                'instance_id': instance_id,
                'reason': str(error),
            })
            continue
        protocol_rows.extend([strict_row, relaxed_row])
        source_rows.extend(strict_sources + relaxed_sources)

    strict_rows = [
        row for row in protocol_rows if row['protocol'] == 'strict_5_15'
    ]
    relaxed_rows = [
        row for row in protocol_rows if row['protocol'] == 'relaxed_3_17'
    ]
    strict_summary = _aggregate_protocol(
        'strict_5_15', strict_manifest, strict_rows
    )
    relaxed_summary = _aggregate_protocol(
        'relaxed_3_17', relaxed_manifest, relaxed_rows
    )
    relaxed_criteria = relaxed_summary['criteria']
    can_freeze = bool(
        relaxed_criteria['all_representative_candidates_feasible']
        and relaxed_criteria['observed_best_price_at_most_10_percent']
    )
    reason = (
        '3--17 在保持全部候选可行的同时，将候选池最佳可行成本变化控制在10%以内。'
        if can_freeze
        else '3--17 的观察成本代价仍高于10%，暂不应进入十种模型正式重训。'
    )
    expected_ids = set(strict_manifest.get('audit_instance_ids', []))
    relaxed_expected_ids = set(relaxed_manifest.get('audit_instance_ids', []))
    reports_complete = all(
        strict_reports[instance_id].get('status') == 'complete'
        and relaxed_reports[instance_id].get('status') == 'complete'
        for instance_id in paired_ids
    )
    complete = bool(
        paired_ids
        and set(paired_ids) == expected_ids == relaxed_expected_ids
        and strict_manifest.get('status') == 'complete'
        and relaxed_manifest.get('status') == 'complete'
        and reports_complete
        and not failed_instances
    )
    payload = {
        'schema_version': 1,
        'stage': 'E2d-balance-sensitivity-summary',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'complete' if complete else 'partial',
        'paired_instance_count': len(strict_rows),
        'paired_instance_ids': paired_ids,
        'representative_sources': list(REPRESENTATIVE_SOURCES),
        'protocol_summaries': [strict_summary, relaxed_summary],
        'paired_mean_changes_relaxed_minus_strict': {
            'mst_repair_changed_fraction': (
                relaxed_summary['mean_mst_repair_changed_fraction']
                - strict_summary['mean_mst_repair_changed_fraction']
            ),
            'mst_repair_price_vs_original_mst': (
                relaxed_summary['mean_mst_repair_price_vs_original_mst']
                - strict_summary['mean_mst_repair_price_vs_original_mst']
            ),
            'observed_best_price_vs_original_mst': (
                relaxed_summary['mean_observed_best_price_vs_original_mst']
                - strict_summary['mean_observed_best_price_vs_original_mst']
            ),
        },
        'decision': {
            'freeze_relaxed_protocol': can_freeze,
            'reason': reason,
            'price_threshold': 0.10,
            'decision_uses_observed_candidate_pool_not_global_optimum': True,
        },
        'failed_instances': failed_instances,
        'instance_rows': protocol_rows,
    }

    output_dir = Path(args.output_dir)
    _write_json(output_dir / 'balance_sensitivity_summary.json', payload)
    _write_csv(output_dir / 'balance_sensitivity_instances.csv', protocol_rows)
    _write_csv(output_dir / 'balance_sensitivity_sources.csv', source_rows)
    _write_csv(
        output_dir / 'balance_sensitivity_source_summary.csv',
        _aggregate_sources(source_rows),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'README.md').write_text(
        _render_readme(payload), encoding='utf-8'
    )
    return payload


def main() -> None:
    """解析参数并执行 E2d 配对汇总。"""

    args = build_parser().parse_args()
    payload = summarize_balance_sensitivity(args)
    print(
        f'E2d 汇总完成：状态={payload["status"]}，'
        f'配对实例={payload["paired_instance_count"]}，'
        f'冻结3--17={payload["decision"]["freeze_relaxed_protocol"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
