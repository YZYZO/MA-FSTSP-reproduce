"""生成直接构造划分的监督代理阶段门槛报告。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partition_learning.constructive_supervised_evaluation import (  # noqa: E402
    evaluate_pool_ood_uncertainty,
    evaluate_scratch_oof,
    load_oof_ensemble,
    supervised_gate,
)


def parse_arguments() -> argparse.Namespace:
    """解析历史交叉验证、阶段2候选池和输出目录。"""
    parser = argparse.ArgumentParser(description="评价从零划分监督代理门槛")
    parser.add_argument("--cross-validation-root", type=Path, required=True)
    parser.add_argument("--candidate-pool", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--numeric-model", default="balanced")
    parser.add_argument("--ranking-model", default="two_stage")
    parser.add_argument("--risk-model", default="selection")
    parser.add_argument("--probability-threshold", type=float, default=0.70)
    parser.add_argument("--cost-limit", type=float, default=0.10)
    parser.add_argument(
        "--customer-counts",
        type=int,
        nargs="+",
        choices=(50, 100, 150),
        help="仅评价指定客户规模；构造式PPO首轮应使用50。",
    )
    return parser.parse_args()


def _write_markdown(path: Path, report: dict) -> None:
    """把折外指标、分布外不确定性和阶段门槛写为Markdown。"""
    gate = report["gate"]
    ood = report["ood_uncertainty"]
    lines = [
        "# 从零构造划分监督代理门槛",
        "",
        "历史直接构造候选使用实例级折外预测；本轮新候选只用于不确定性分布检查。",
        "",
        "|指标|结果|门槛|通过|",
        "|---|---:|---:|---|",
        f"|成本假可行率|{report['false_feasible_rate']:.2%}|≤10%|{'是' if gate['checks']['false_feasible_rate_le_10pct'] else '否'}|",
        f"|实例内时间Spearman|{report['ranking_time_spearman']:.3f}|≥0.70|{'是' if gate['checks']['ranking_spearman_ge_070'] else '否'}|",
        f"|平均选择后悔值|{report['mean_selection_regret']:.2%}|≤5%|{'是' if gate['checks']['mean_regret_le_5pct'] else '否'}|",
        f"|远/近训练集不确定性比|{ood['far_to_near_ratio']:.3f}|>1.0|{'是' if gate['checks']['ood_uncertainty_ratio_gt_1'] else '否'}|",
        "",
        f"阶段3总门槛：**{'通过' if gate['passed'] else '未通过'}**。",
        "",
        f"折外直接构造候选：{report['candidate_count']}条，{report['instance_count']}个实例。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """加载三角色折外集成，计算门槛并保存JSON与Markdown。"""
    arguments = parse_arguments()
    numeric = load_oof_ensemble(
        arguments.cross_validation_root.resolve(), arguments.numeric_model
    )
    ranking = load_oof_ensemble(
        arguments.cross_validation_root.resolve(), arguments.ranking_model
    )
    risk = load_oof_ensemble(
        arguments.cross_validation_root.resolve(), arguments.risk_model
    )
    report = evaluate_scratch_oof(
        numeric,
        ranking,
        risk,
        probability_threshold=arguments.probability_threshold,
        cost_limit=arguments.cost_limit,
        customer_counts=(
            tuple(arguments.customer_counts)
            if arguments.customer_counts
            else None
        ),
    )
    pool_payload = json.loads(
        arguments.candidate_pool.read_text(encoding="utf-8")
    )
    report["ood_uncertainty"] = evaluate_pool_ood_uncertainty(pool_payload)
    report["models"] = {
        "numeric": arguments.numeric_model,
        "ranking": arguments.ranking_model,
        "risk": arguments.risk_model,
    }
    report["gate"] = supervised_gate(report)
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "constructive_supervised_gate.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "constructive_supervised_gate.md", report)
    print(
        f"[constructive supervised] gate={'PASS' if report['gate']['passed'] else 'FAIL'} "
        f"output={output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
