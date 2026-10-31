"""汇总PPO成本可行概率阈值消融的真实复核结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partition_learning.rl_true_comparison import (  # noqa: E402
    build_probability_threshold_comparison,
)


def parse_arguments() -> argparse.Namespace:
    """解析实例、成本上限、各阈值训练目录与真实复核目录。"""
    parser = argparse.ArgumentParser(description="分析PPO成本概率阈值真实消融")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--cost-limit", type=float, default=0.10)
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("THRESHOLD", "TRAIN_DIR", "TRUE_DIR"),
        required=True,
        help="可重复传入阈值、训练输出目录和真实复核输出目录。",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    """输入UTF-8 JSON路径，输出解析后的字典。"""
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict]:
    """输入候选真实记录JSONL路径，输出非空行组成的记录列表。"""
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _percent(value: float | None) -> str:
    """输入可空比例，输出两位小数的百分数字符串。"""
    return "—" if value is None else f"{value:.2%}"


def _markdown(report: dict) -> str:
    """输入阈值消融字典，输出包含决策指标和适用边界的Markdown报告。"""
    lines = [
        "# PPO成本可行概率阈值消融", "",
        f"实例：`{report['instance_id']}`", "",
        f"真实成本硬约束：相对MST不超过 {report['cost_limit']:.0%}。", "",
        "|最低可行概率|代理查询|独立划分|真实成本可行率|假可行率|平均违反|可行时平均节省|最佳可行节省|PPO选择节省|PPO选择成本变化|候选池后悔值|返回MST|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["thresholds"]:
        lines.append(
            f"|{row['threshold']:.0%}|{row['surrogate_query_count']}|"
            f"{row['exported_partition_count']}|"
            f"{_percent(row['true_cost_feasible_fraction'])}|"
            f"{_percent(row['proxy_false_feasible_fraction'])}|"
            f"{_percent(row['mean_constraint_violation_ratio'])}|"
            f"{_percent(row['mean_time_saving_given_feasible'])}|"
            f"{_percent(row['best_feasible_time_saving'])}|"
            f"{_percent(row['selected_true_time_saving_ratio'])}|"
            f"{_percent(row['selected_true_cost_change_ratio'])}|"
            f"{_percent(row['selected_true_feasible_regret_ratio'])}|"
            f"{'是' if row['selected_returned_mst'] else '否'}|"
        )
    recommendation = report["recommended_threshold"]
    lines.extend(["", "## 结论", ""])
    if recommendation is None:
        lines.append("当前没有阈值同时通过全部真实成本约束与正时间收益门槛。")
    else:
        lines.append(
            f"按“{report['recommendation_rule']}”选择，当前推荐阈值为 "
            f"**{recommendation:.0%}**。"
        )
    lines.extend([
        "",
        "该结论只针对一个参与过监督风险模型训练的已知实例，不能作为跨实例泛化证据。",
        "候选池后悔值只相对于同一阈值实际真实复核的候选，不代表全局最优后悔值。",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    """加载每档实验并写出可复现的JSON与Markdown阈值比较报告。"""
    arguments = parse_arguments()
    runs = []
    for threshold_text, train_text, true_text in arguments.run:
        train_dir = Path(train_text).resolve()
        true_dir = Path(true_text).resolve()
        runs.append({
            "threshold": float(threshold_text),
            "training_report": _load_json(train_dir / "evaluation_report.json"),
            "candidate_records": _load_jsonl(true_dir / "candidate_records.jsonl"),
        })
    report = build_probability_threshold_comparison(
        runs,
        instance_id=arguments.instance_id,
        cost_limit=arguments.cost_limit,
    )
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "probability_threshold_ablation.json"
    markdown_path = output_dir / "probability_threshold_ablation.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    print(f"概率阈值消融报告：{markdown_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
