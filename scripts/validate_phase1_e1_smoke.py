"""验证 E1 两次推理的划分合法性、完整性与固定种子可复现性。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


def build_parser() -> argparse.ArgumentParser:
    """构造 E1 两次运行结果的验证参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--first-run', type=Path, required=True)
    parser.add_argument('--second-run', type=Path, required=True)
    parser.add_argument('--methods-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    return parser


def validate_smoke(args: argparse.Namespace) -> dict:
    """
    验证每篇可运行论文在全部 E1 实例上均产生相同的合法划分。

    输入：数据集、两次推理目录和可运行方法文件。
    输出：逐方法逐实例诊断报告；存在失败时 overall_pass 为 false。
    逻辑：统一类负责范围与长度校验，本函数额外比较两次 assignment 并记录簇大小。
    """

    methods = args.methods_file.read_text(encoding='utf-8').split()
    instance_paths = sorted((args.dataset_dir / 'instances').glob('*.npz'))
    rows = []
    for method in methods:
        for instance_path in instance_paths:
            instance = PartitionInstance.load(instance_path)
            first_path = args.first_run / method / instance.instance_id / 'prediction.json'
            second_path = args.second_run / method / instance.instance_id / 'prediction.json'
            row = {
                'method': method,
                'instance_id': instance.instance_id,
                'first_prediction': str(first_path),
                'second_prediction': str(second_path),
                'pass': False,
            }
            try:
                first = PartitionPrediction.load(first_path)
                second = PartitionPrediction.load(second_path)
                first.validate(instance)
                second.validate(instance)
                reproducible = first.assignment == second.assignment
                group_sizes = [
                    first.assignment.count(depot)
                    for depot in range(instance.depot_count)
                ]
                row.update(
                    {
                        'legal': True,
                        'reproducible': reproducible,
                        'group_sizes': group_sizes,
                        'active_depots': sum(size > 0 for size in group_sizes),
                        'pass': reproducible,
                    }
                )
            except Exception as exc:
                row.update({'legal': False, 'error': str(exc)})
            rows.append(row)

    method_summary = {}
    for method in methods:
        method_rows = [row for row in rows if row['method'] == method]
        method_summary[method] = {
            'instance_count': len(method_rows),
            'passed_instances': sum(row['pass'] for row in method_rows),
            'pass': bool(method_rows) and all(row['pass'] for row in method_rows),
        }
    report = {
        'schema_version': 1,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'stage': 'E1',
        'methods': methods,
        'instance_count': len(instance_paths),
        'method_summary': method_summary,
        'rows': rows,
        'overall_pass': bool(methods) and all(
            summary['pass'] for summary in method_summary.values()
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    return report


def main() -> None:
    """运行 E1 验证；任何可运行方法失败时返回非零退出码。"""

    report = validate_smoke(build_parser().parse_args())
    print(f"E1 总体验证：{'通过' if report['overall_pass'] else '失败'}")
    if not report['overall_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
