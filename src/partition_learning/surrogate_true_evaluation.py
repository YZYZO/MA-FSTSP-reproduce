"""在主动学习真实候选上评价统一监督代理的约束选择质量。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import spearmanr

from .surrogate_bundle import PartitionSurrogateBundle


def load_exact_true_records(
    paths: Iterable[str | Path],
    instance_id: str,
) -> list[dict[str, Any]]:
    """
    输入一个或多个候选JSONL和实例编号，输出按完整划分去重的精确真实记录。

    后出现的重复划分覆盖先前记录，便于在追加真实复核后使用最新标签。
    """
    unique: dict[str, dict[str, Any]] = {}
    for value in paths:
        path = Path(value)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record["instance_id"] != instance_id:
                continue
            labels = record["labels"]
            if not bool(labels.get("candidate_exact", False)):
                continue
            key = json.dumps(record["partition"], sort_keys=True)
            unique[key] = record
    return list(unique.values())


def _finite_spearman(actual: list[float], predicted: list[float]) -> float:
    """输入两个等长数值序列，输出处理常量序列后的Spearman相关系数。"""
    if len(actual) < 2:
        return 0.0
    value = float(spearmanr(actual, predicted).statistic)
    return value if np.isfinite(value) else 0.0


def _policy_selection(
    rows: list[dict[str, Any]],
    *,
    proxy_limit: float,
    true_limit: float,
) -> dict[str, Any]:
    """输入候选评价行和代理阈值，输出最快代理可行候选的真实表现。"""
    eligible = [
        row for row in rows
        if row["is_baseline"] or row["cost_bound_change_ratio"] <= proxy_limit
    ]
    selected = min(eligible, key=lambda row: row["predicted_time"])
    truly_feasible = selected["true_cost_change_ratio"] <= true_limit
    baseline = next(row for row in rows if row["is_baseline"])
    true_time_saving = (
        baseline["true_time"] - selected["true_time"]
    ) / max(baseline["true_time"], 1e-9)
    predicted_feasible = [
        row for row in rows
        if not row["is_baseline"]
        and row["cost_bound_change_ratio"] <= proxy_limit
    ]
    false_feasible = [
        row for row in predicted_feasible
        if row["true_cost_change_ratio"] > true_limit
    ]
    return {
        "proxy_limit": proxy_limit,
        "selected_candidate": selected["candidate_name"],
        "selected_is_baseline": selected["is_baseline"],
        "selected_true_cost_feasible": truly_feasible,
        "selected_true_cost_change_ratio": selected["true_cost_change_ratio"],
        "selected_true_time_saving_ratio": true_time_saving,
        "predicted_feasible_count": len(predicted_feasible),
        "false_feasible_count": len(false_feasible),
        "false_feasible_fraction": (
            len(false_feasible) / len(predicted_feasible)
            if predicted_feasible else 0.0
        ),
    }


def _probability_policy_selection(
    rows: list[dict[str, Any]],
    *,
    probability_threshold: float,
    true_limit: float,
) -> dict[str, Any]:
    """按10%成本可行概率筛选候选，并返回最快候选的真实表现。"""
    eligible = [
        row for row in rows
        if row["is_baseline"]
        or row["cost_feasible_probability_10pct"] >= probability_threshold
    ]
    selected = min(eligible, key=lambda row: row["predicted_time"])
    baseline = next(row for row in rows if row["is_baseline"])
    predicted_feasible = [
        row for row in rows
        if not row["is_baseline"]
        and row["cost_feasible_probability_10pct"] >= probability_threshold
    ]
    false_feasible = [
        row for row in predicted_feasible
        if row["true_cost_change_ratio"] > true_limit
    ]
    return {
        "probability_threshold": probability_threshold,
        "selected_candidate": selected["candidate_name"],
        "selected_is_baseline": selected["is_baseline"],
        "selected_true_cost_feasible": (
            selected["true_cost_change_ratio"] <= true_limit
        ),
        "selected_true_cost_change_ratio": selected["true_cost_change_ratio"],
        "selected_true_time_saving_ratio": (
            baseline["true_time"] - selected["true_time"]
        ) / max(baseline["true_time"], 1e-9),
        "predicted_feasible_count": len(predicted_feasible),
        "false_feasible_count": len(false_feasible),
        "false_feasible_fraction": (
            len(false_feasible) / len(predicted_feasible)
            if predicted_feasible else 0.0
        ),
    }


def evaluate_surrogate_on_true_records(
    bundle: PartitionSurrogateBundle,
    records: list[dict[str, Any]],
    *,
    kappa: float = 1.0,
    true_cost_limit: float = 0.10,
    proxy_limits: tuple[float, ...] = (0.05, 0.07, 0.10),
    probability_thresholds: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90),
) -> dict[str, Any]:
    """
    输入统一代理和精确真实记录，输出回归、风险覆盖及约束选择指标。

    成本保守边界取最终成本集成UCB与风险头成本变化P90的较大值；旧风险头没有
    成本P90时仅使用UCB。
    """
    partitions = [
        {int(depot): tuple(customers) for depot, customers in row["partition"].items()}
        for row in records
    ]
    outputs = bundle.predict_many(
        partitions,
        kinds=[str(row.get("candidate_kind", "active")) for row in records],
        strengths=[float(row.get("candidate_strength", 0.0)) for row in records],
    )
    baseline_index = next(
        index for index, row in enumerate(records)
        if str(row.get("candidate_name", "")).lower() == "mst"
        or int(row.get("moved_customers", 1)) == 0
    )
    baseline_predicted_cost = float(
        outputs[baseline_index]["prediction"]["final_cost"]
    )
    rows: list[dict[str, Any]] = []
    for index, (record, output) in enumerate(zip(records, outputs)):
        prediction = output["prediction"]
        uncertainty = output["uncertainty"]["numeric"]
        ensemble_ucb_change = (
            float(prediction["final_cost"])
            + kappa * float(uncertainty.get("final_cost", 0.0))
            - baseline_predicted_cost
        ) / max(abs(baseline_predicted_cost), 1e-9)
        risk_p90 = float(prediction.get("cost_change_p90", float("nan")))
        cost_bound = (
            max(ensemble_ucb_change, risk_p90)
            if np.isfinite(risk_p90) else ensemble_ucb_change
        )
        labels = record["labels"]
        rows.append({
            "candidate_name": str(record.get("candidate_name", f"row_{index}")),
            "is_baseline": index == baseline_index,
            "true_time": float(labels["downstream_total_seconds"]),
            "predicted_time": float(prediction["downstream_total_seconds"]),
            "true_cost_change_ratio": float(labels["cost_change_ratio"]),
            "predicted_cost_change_ratio": (
                float(prediction["final_cost"]) - baseline_predicted_cost
            ) / max(abs(baseline_predicted_cost), 1e-9),
            "ensemble_ucb_change_ratio": ensemble_ucb_change,
            "risk_cost_p50_change_ratio": float(
                prediction.get("cost_change_p50", float("nan"))
            ),
            "risk_cost_p90_change_ratio": risk_p90,
            "cost_bound_change_ratio": cost_bound,
            "cost_feasible_probability_10pct": float(
                prediction.get(
                    "cost_feasible_probability_10pct",
                    prediction.get("cost_feasible_probability", 0.0),
                )
            ),
        })

    true_times = [row["true_time"] for row in rows]
    predicted_times = [row["predicted_time"] for row in rows]
    true_costs = [row["true_cost_change_ratio"] for row in rows]
    predicted_costs = [row["predicted_cost_change_ratio"] for row in rows]
    p90_rows = [
        row for row in rows if np.isfinite(row["risk_cost_p90_change_ratio"])
    ]
    p50_rows = [
        row for row in rows if np.isfinite(row["risk_cost_p50_change_ratio"])
    ]
    feasible_probabilities = np.asarray([
        row["cost_feasible_probability_10pct"] for row in rows
    ], dtype=np.float64)
    feasible_actual = np.asarray([
        row["true_cost_change_ratio"] <= true_cost_limit for row in rows
    ], dtype=np.float64)
    return {
        "record_count": len(rows),
        "kappa": kappa,
        "true_cost_limit": true_cost_limit,
        "time_mae_seconds": float(np.mean(np.abs(
            np.asarray(true_times) - np.asarray(predicted_times)
        ))),
        "time_spearman": _finite_spearman(true_times, predicted_times),
        "cost_change_mae": float(np.mean(np.abs(
            np.asarray(true_costs) - np.asarray(predicted_costs)
        ))),
        "cost_change_spearman": _finite_spearman(true_costs, predicted_costs),
        "risk_cost_p50_mae": (
            float(np.mean([
                abs(
                    row["true_cost_change_ratio"]
                    - row["risk_cost_p50_change_ratio"]
                )
                for row in p50_rows
            ]))
            if p50_rows else None
        ),
        "risk_cost_p50_spearman": (
            _finite_spearman(
                [row["true_cost_change_ratio"] for row in p50_rows],
                [row["risk_cost_p50_change_ratio"] for row in p50_rows],
            )
            if p50_rows else None
        ),
        "cost_feasible_10pct_brier": float(np.mean(
            (feasible_probabilities - feasible_actual) ** 2
        )),
        "cost_p90_coverage": (
            float(np.mean([
                row["true_cost_change_ratio"]
                <= row["risk_cost_p90_change_ratio"]
                for row in p90_rows
            ]))
            if p90_rows else None
        ),
        "policies": {
            f"{int(round(limit * 100))}pct": _policy_selection(
                rows,
                proxy_limit=limit,
                true_limit=true_cost_limit,
            )
            for limit in proxy_limits
        },
        "probability_policies": {
            f"{threshold:.2f}": _probability_policy_selection(
                rows,
                probability_threshold=threshold,
                true_limit=true_cost_limit,
            )
            for threshold in probability_thresholds
        },
        "candidates": rows,
    }


def render_true_evaluation_markdown(report: dict[str, Any]) -> str:
    """输入真实候选评价报告，输出便于研究复核的Markdown摘要。"""
    lines = [
        "# 监督代理主动学习真值评价",
        "",
        f"- 精确候选：{report['record_count']}",
        f"- 时间MAE：{report['time_mae_seconds']:.3f}秒",
        f"- 时间Spearman：{report['time_spearman']:.3f}",
        f"- 成本变化MAE：{report['cost_change_mae']:.3f}",
        f"- 成本变化Spearman：{report['cost_change_spearman']:.3f}",
        f"- 风险头成本P50 MAE：{report['risk_cost_p50_mae']}",
        f"- 风险头成本P50 Spearman：{report['risk_cost_p50_spearman']}",
        f"- 10%成本可行概率Brier：{report['cost_feasible_10pct_brier']:.3f}",
        f"- 成本P90覆盖率：{report['cost_p90_coverage']}",
        "",
        "|代理安全线|选择候选|真实成本可行|真实时间节省|假可行率|",
        "|---:|---|---:|---:|---:|",
    ]
    for policy in report["policies"].values():
        lines.append(
            f"|{policy['proxy_limit']:.0%}|{policy['selected_candidate']}|"
            f"{policy['selected_true_cost_feasible']}|"
            f"{policy['selected_true_time_saving_ratio']:.2%}|"
            f"{policy['false_feasible_fraction']:.2%}|"
        )
    lines.extend([
        "",
        "|10%可行概率阈值|选择候选|真实成本可行|真实时间节省|假可行率|",
        "|---:|---|---:|---:|---:|",
    ])
    for policy in report["probability_policies"].values():
        lines.append(
            f"|{policy['probability_threshold']:.0%}|"
            f"{policy['selected_candidate']}|"
            f"{policy['selected_true_cost_feasible']}|"
            f"{policy['selected_true_time_saving_ratio']:.2%}|"
            f"{policy['false_feasible_fraction']:.2%}|"
        )
    return "\n".join(lines) + "\n"
