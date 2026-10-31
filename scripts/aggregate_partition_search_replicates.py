"""汇总多个随机种子的公平搜索真实复核结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partition_learning.rl_true_comparison import (  # noqa: E402
    aggregate_true_search_replicates,
)


def parse_arguments() -> argparse.Namespace:
    """解析重复实验标签、真实比较JSON和输出目录。"""
    parser = argparse.ArgumentParser(description="汇总公平搜索多随机种子真值")
    parser.add_argument(
        "--comparison",
        action="append",
        nargs=2,
        metavar=("LABEL", "REPORT_JSON"),
        required=True,
        help="可重复传入随机种子标签及true_search_comparison.json。",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _percent(value: float | None) -> str:
    """输入可空比例，输出两位小数百分比。"""
    return "—" if value is None else f"{value:.2%}"


def _markdown(report: dict) -> str:
    """输入跨重复汇总结果，输出论文实验核对用Markdown表格。"""
    lines = [
        "# 公平搜索多随机种子真实复核", "",
        f"重复：{', '.join(report['replicate_labels'])}", "",
        f"真实成本硬约束：相对MST不超过 {report['cost_limit']:.0%}。", "",
        "|方法|真实成本可行率|真实可行改进率|假可行率|可行时平均时间节省|节省标准差|平均后悔值|平均查询|平均生成秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in report["aggregate"].items():
        lines.append(
            f"|{method}|{_percent(metrics['true_cost_feasible_fraction'])}|"
            f"{_percent(metrics['true_feasible_improvement_fraction'])}|"
            f"{_percent(metrics['proxy_false_feasible_fraction'])}|"
            f"{_percent(metrics['mean_time_saving_given_feasible'])}|"
            f"{_percent(metrics['std_time_saving_given_feasible'])}|"
            f"{_percent(metrics['mean_true_feasible_regret_ratio'])}|"
            f"{metrics['mean_surrogate_query_count']:.1f}|"
            f"{metrics['mean_generation_seconds']:.2f}|"
        )
    decision = report["decision"]
    lines.extend([
        "", "## 方法门槛结论", "",
        f"判定规则：{decision['rule']}。", "",
        f"PPO通过主方法门槛：**{'是' if decision['ppo_passes_primary_method_gate'] else '否'}**。",
        f"当前建议主方法：**{decision['recommended_primary_method']}**。",
        "",
        "该结论仍是单个已知实例上的随机重复，不代表跨实例泛化性能。",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    """读取单次比较JSON，写出跨随机种子的JSON和Markdown汇总。"""
    arguments = parse_arguments()
    comparisons = [
        {
            "label": label,
            "report": json.loads(Path(path).read_text(encoding="utf-8")),
        }
        for label, path in arguments.comparison
    ]
    report = aggregate_true_search_replicates(comparisons)
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "true_search_replicate_aggregate.json"
    markdown_path = output_dir / "true_search_replicate_aggregate.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    print(f"公平搜索重复汇总：{markdown_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
