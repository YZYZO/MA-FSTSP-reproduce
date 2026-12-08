"""汇总 E2 真实奖励校准结果和划分负载诊断。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_e2_protocol import (
    E2_OBJECTIVE_PROTOCOL,
    mst_relative_improvement,
    partition_diagnostics,
)


def build_parser() -> argparse.ArgumentParser:
    """
    构造 E2 校准汇总参数。

    输入：无。
    输出：真实评价目录与汇总输出路径解析器。
    逻辑：JSON 保存完整协议，CSV 便于后续直接制表检查。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-csv', type=Path, required=True)
    return parser


def collect_rows(evaluation_dir: Path) -> list[dict]:
    """
    从逐实例报告收集真实成本和负载诊断。

    输入：evaluate_phase1_partition_predictions.py 的结果目录。
    输出：每个“实例—方法”一行的扁平记录。
    逻辑：只汇总状态完整的方法；空仓库和不均衡只记录，不改变成本或奖励。
    """

    rows = []
    report_paths = sorted((Path(evaluation_dir) / 'instances').glob('*.json'))
    for report_path in report_paths:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        mst_record = report.get('evaluations', {}).get('mst', {})
        mst_cost = mst_record.get('cost')
        if mst_cost is None:
            continue
        for method, evaluation in report['evaluations'].items():
            if evaluation.get('status') != 'complete':
                continue
            diagnostics = partition_diagnostics(
                evaluation['assignment'],
                report['depot_count'],
            )
            rows.append({
                'instance_id': report['instance_id'],
                'method': method,
                'cost': float(evaluation['cost']),
                'mst_cost': float(mst_cost),
                'reward_vs_mst': mst_relative_improvement(evaluation['cost'], mst_cost),
                'elapsed_seconds': float(evaluation.get('elapsed_seconds') or 0.0),
                'phase2_seconds': float(evaluation.get('phase2_seconds') or 0.0),
                'phase3_seconds': float(evaluation.get('phase3_seconds') or 0.0),
                **diagnostics,
            })
    return rows


def write_summary(rows: list[dict], output_json: Path, output_csv: Path) -> None:
    """
    写出 E2 校准汇总 JSON 和 CSV。

    输入：扁平记录及两个输出路径。
    输出：带目标协议的 JSON 和便于阅读的 CSV。
    逻辑：按实例和真实成本排序，组规模在 CSV 中编码为连字符分隔文本。
    """

    sorted_rows = sorted(rows, key=lambda row: (row['instance_id'], row['cost']))
    payload = {
        'schema_version': 1,
        'stage': 'E2-exact-reward-calibration',
        'objective_protocol': E2_OBJECTIVE_PROTOCOL.to_dict(),
        'row_count': len(sorted_rows),
        'rows': sorted_rows,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    fieldnames = [
        'instance_id',
        'method',
        'cost',
        'mst_cost',
        'reward_vs_mst',
        'elapsed_seconds',
        'phase2_seconds',
        'phase3_seconds',
        'group_sizes',
        'active_depots',
        'empty_depots',
        'max_group_share',
        'group_size_cv',
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open('w', encoding='utf-8-sig', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted_rows:
            csv_row = dict(row)
            csv_row['group_sizes'] = '-'.join(str(value) for value in row['group_sizes'])
            writer.writerow(csv_row)


def main() -> None:
    """解析参数、收集真实评价并生成 E2 校准汇总。"""

    args = build_parser().parse_args()
    rows = collect_rows(args.evaluation_dir)
    write_summary(rows, args.output_json, args.output_csv)
    print(f'E2 校准记录数：{len(rows)}', flush=True)
    print(f'汇总 JSON：{args.output_json}', flush=True)


if __name__ == '__main__':
    main()
