"""汇总十种论文结构在 E2 目标场景训练中的代理验证结果。"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_e2_target import E2_METHOD_SPECS


def build_parser() -> argparse.ArgumentParser:
    """构造E2汇总参数；输入为空，输出命令行解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods-dir', type=Path, required=True)
    parser.add_argument('--teacher-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser


def _write_json(path: Path, payload: dict) -> None:
    """写出格式化 UTF-8 JSON 汇总。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def _summarize_teacher_labels(teacher_dir: Path | None) -> dict:
    """
    汇总代理教师相对 MST 的改进和分组形态。

    输入：可选教师标签根目录。
    输出：按训练/验证切分组织的诊断字典。
    逻辑：只做异常与奖励利用诊断，不把代理教师指标当作真实算法性能。
    """

    if teacher_dir is None:
        return {}
    summary = {}
    for split in ('train', 'validation'):
        rows = []
        for path in sorted((Path(teacher_dir) / split).glob('*.json')):
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload.get('status') == 'complete':
                rows.append(payload)
        if not rows:
            continue
        improvements = [float(row['relative_improvement_vs_mst']) for row in rows]
        diagnostics = [row['diagnostics'] for row in rows]
        sources = Counter(str(row['teacher_source']) for row in rows)
        summary[split] = {
            'instance_count': len(rows),
            'mean_relative_improvement_vs_mst': sum(improvements) / len(improvements),
            'win_rate_vs_mst': sum(value > 0 for value in improvements) / len(improvements),
            'mean_active_depots': sum(row['active_depots'] for row in diagnostics) / len(rows),
            'mean_empty_depots': sum(row['empty_depots'] for row in diagnostics) / len(rows),
            'mean_max_group_share': sum(row['max_group_share'] for row in diagnostics) / len(rows),
            'mean_group_size_cv': sum(row['group_size_cv'] for row in diagnostics) / len(rows),
            'teacher_source_counts': dict(sorted(sources.items())),
        }
    return summary


def summarize(args: argparse.Namespace) -> dict:
    """
    收集十种方法报告并生成 JSON、CSV 和 Markdown。

    输入：逐方法结果目录和汇总目录。
    输出：总体报告字典。
    逻辑：代理结果只用于E2模型选择，报告显式禁止据此形成最终方法排名。
    """

    rows = []
    missing = []
    for spec in E2_METHOD_SPECS:
        report_path = Path(args.methods_dir) / spec.key / 'report.json'
        if not report_path.exists():
            missing.append(spec.key)
            continue
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if report.get('status') != 'complete':
            missing.append(spec.key)
            continue
        validation = report['final_validation']
        rows.append({
            'method': spec.key,
            'structure': spec.structure,
            'training_mode': spec.training_mode,
            'adaptation_level': spec.adaptation_level,
            'parameter_count': report['parameter_count'],
            'epochs_completed': report['epochs_completed'],
            'validation_predicted_cost': validation['mean_predicted_cost'],
            'relative_improvement_vs_mst': validation['mean_relative_improvement_vs_mst'],
            'win_rate_vs_mst': validation['win_rate_vs_mst'],
            'teacher_customer_agreement': validation['mean_teacher_customer_agreement'],
            'active_depots': validation['mean_active_depots'],
            'empty_depots': validation['mean_empty_depots'],
            'max_group_share': validation['mean_max_group_share'],
            'group_size_cv': validation['mean_group_size_cv'],
            'elapsed_seconds': report['elapsed_seconds'],
        })
    rows.sort(key=lambda row: row['validation_predicted_cost'])
    payload = {
        'schema_version': 1,
        'stage': 'E2-target-training-summary',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'status': 'complete' if not missing else 'partial',
        'completed_method_count': len(rows),
        'missing_methods': missing,
        'teacher_diagnostics': _summarize_teacher_labels(args.teacher_dir),
        'interpretation_limits': [
            '当前数值来自冻结成本代理，只用于训练和模型选择。',
            '十种实现是参数预算受控的论文核心结构适配，不冒充作者官方目标场景微调。',
            '任何方法优劣结论必须等待相同真实 Phase 2+3 协议的配对测试。',
        ],
        'rows': rows,
    }
    output_dir = Path(args.output_dir)
    _write_json(output_dir / 'experiment_report.json', payload)

    if rows:
        with (output_dir / 'method_summary.csv').open(
            'w', encoding='utf-8-sig', newline=''
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        '# E2 50客户单种子目标场景训练',
        '',
        '> 本表只报告冻结成本代理验证结果，不是最终真实成本排名。',
        '',
        '| 方法 | 核心结构 | 训练 | 代理成本 | 相对MST | 胜率 | 活跃仓库 | 最大组占比 |',
        '|---|---|---|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['structure']} | {row['training_mode']} | "
            f"{row['validation_predicted_cost']:.4f} | "
            f"{row['relative_improvement_vs_mst']:.2%} | "
            f"{row['win_rate_vs_mst']:.2%} | {row['active_depots']:.2f} | "
            f"{row['max_group_share']:.2%} |"
        )
    if missing:
        lines.extend(['', f'未完成方法：{", ".join(missing)}'])
    if payload['teacher_diagnostics']:
        lines.extend(['', '## 代理教师诊断', ''])
        for split, diagnostics in payload['teacher_diagnostics'].items():
            lines.append(
                f'- {split}：相对 MST 平均代理改进 '
                f'{diagnostics["mean_relative_improvement_vs_mst"]:.2%}，'
                f'胜率 {diagnostics["win_rate_vs_mst"]:.2%}，'
                f'平均空仓库 {diagnostics["mean_empty_depots"]:.2f}，'
                f'最大组占比 {diagnostics["mean_max_group_share"]:.2%}。'
            )
        lines.extend([
            '',
            '> 若代理改进异常大且空仓库或最大组占比同时异常，应优先检查代理奖励利用。',
        ])
    (output_dir / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return payload


def main() -> None:
    """解析参数并汇总E2单种子训练结果。"""

    args = build_parser().parse_args()
    report = summarize(args)
    print(
        f'E2 汇总完成：{report["completed_method_count"]}/10，状态={report["status"]}',
        flush=True,
    )


if __name__ == '__main__':
    main()
