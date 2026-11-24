"""用单实例校正报告替换批量报告中的对应实例，并重新生成全部汇总。"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_seven_method_scale_pilot import write_analysis_outputs
from scripts.run_gancp_cost_surrogate_pilot import _write_json


def merge_scale_reports(base_report: dict, override_reports: list[tuple[str, dict]]) -> dict:
    """以实例为单位合并报告并记录校正来源。

    输入：原始九实例报告，以及“来源路径—校正报告”列表。
    输出：保留原始配置和模型、替换同身份实例后的独立完整报告。
    逻辑：校正报告只覆盖它实际包含的实例，不修改输入对象，也不删除其他规模结果。
    """

    merged = copy.deepcopy(base_report)
    corrections = []
    for source_path, override in override_reports:
        replaced_ids = []
        for instance_id, instance_record in override.get('instances', {}).items():
            if instance_id not in merged.get('instances', {}):
                raise ValueError(f'校正实例不在基础报告中：{instance_id}')
            merged['instances'][instance_id] = copy.deepcopy(instance_record)
            replaced_ids.append(instance_id)
        corrections.append({
            'source_report': source_path,
            'replaced_instance_ids': replaced_ids,
        })
    merged['corrections'] = corrections
    merged['status'] = 'complete'
    return merged


def main(argv=None) -> dict:
    """读取基础与校正报告，写出不覆盖原始证据的修正版报告和分析。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base_report', type=Path)
    parser.add_argument('override_reports', type=Path, nargs='+')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)

    with args.base_report.open('r', encoding='utf-8') as handle:
        base_report = json.load(handle)
    overrides = []
    for path in args.override_reports:
        with path.open('r', encoding='utf-8') as handle:
            overrides.append((str(path), json.load(handle)))

    merged = merge_scale_reports(base_report, overrides)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / 'experiment_report.json', merged)
    write_analysis_outputs(merged, args.output_dir)
    return merged


if __name__ == '__main__':
    main()
