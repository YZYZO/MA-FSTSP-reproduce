"""评价监督代理在直接构造划分上的折外排序、安全性和选择质量。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr

from .models import TARGET_INDEX


SCRATCH_NAME_PREFIXES = (
    "forest_",
    "gap_",
    "graph_",
    "road_kmedoids_",
    "road_voronoi",
)


def is_historical_scratch_candidate(name: str) -> bool:
    """判断历史候选是否由不依赖MST客户归属的直接构造算法产生。"""
    return str(name).startswith(SCRATCH_NAME_PREFIXES)


def load_oof_ensemble(
    cross_validation_root: str | Path,
    model_name: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    """
    加载指定模型的全部折外预测并按实例、候选聚合随机种子。

    输出每个候选的真实标签、预测均值、预测标准差和分类概率均值。
    """
    root = Path(cross_validation_root)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    paths = sorted(root.glob(f"fold_*/seed_*/{model_name}/test_predictions.npz"))
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            for index, (instance_id, candidate_name) in enumerate(zip(
                data["instance_ids"], data["candidate_names"]
            )):
                grouped[(str(instance_id), str(candidate_name))].append({
                    "predicted": np.asarray(data["predicted"][index], dtype=np.float64),
                    "actual": np.asarray(data["actual"][index], dtype=np.float64),
                    "target_mask": np.asarray(data["target_mask"][index], dtype=bool),
                    "ranking": np.asarray(data["ranking_scores"][index], dtype=np.float64),
                    "cost_probability": float(data["cost_feasible_probability"][index]),
                    "censored_probability": float(data["right_censored_probability"][index]),
                })
    result = {}
    for key, members in grouped.items():
        predicted = np.stack([member["predicted"] for member in members])
        ranking = np.stack([member["ranking"] for member in members])
        result[key] = {
            "actual": members[0]["actual"],
            "target_mask": members[0]["target_mask"],
            "predicted_mean": np.mean(predicted, axis=0),
            "predicted_std": np.std(predicted, axis=0),
            "ranking_mean": np.mean(ranking, axis=0),
            "ranking_std": np.std(ranking, axis=0),
            "cost_probability": float(np.mean([
                member["cost_probability"] for member in members
            ])),
            "censored_probability": float(np.mean([
                member["censored_probability"] for member in members
            ])),
            "member_count": len(members),
        }
    return result


def _mean_instance_spearman(
    rows: Sequence[dict[str, Any]],
    predicted_key: str,
    actual_key: str,
) -> tuple[float, dict[str, float]]:
    """按实例计算候选预测与真实值Spearman，返回均值和逐实例结果。"""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["instance_id"]].append(row)
    correlations = {}
    for instance_id, values in grouped.items():
        if len(values) < 3:
            continue
        actual = np.asarray([row[actual_key] for row in values])
        predicted = np.asarray([row[predicted_key] for row in values])
        correlation = spearmanr(actual, predicted).statistic
        if np.isfinite(correlation):
            correlations[instance_id] = float(correlation)
    mean_value = float(np.mean(list(correlations.values()))) if correlations else float("nan")
    return mean_value, correlations


def evaluate_scratch_oof(
    numeric_records: dict[tuple[str, str], dict[str, Any]],
    ranking_records: dict[tuple[str, str], dict[str, Any]],
    risk_records: dict[tuple[str, str], dict[str, Any]],
    *,
    probability_threshold: float = 0.70,
    cost_limit: float = 0.10,
    customer_counts: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """
    仅在历史直接构造候选上计算时间排序、假可行率和实例内选择后悔值。

    三个输入分别提供数值、排序和风险角色的实例级折外集成预测。
    """
    time_index = TARGET_INDEX["downstream_total_seconds"]
    cost_index = TARGET_INDEX["cost_change_ratio"]
    rows = []
    common = sorted(set(numeric_records) & set(ranking_records) & set(risk_records))
    for instance_id, candidate_name in common:
        if customer_counts is not None and not any(
            f"-{customer_count}__" in instance_id
            for customer_count in customer_counts
        ):
            continue
        if not is_historical_scratch_candidate(candidate_name):
            continue
        numeric = numeric_records[(instance_id, candidate_name)]
        ranking = ranking_records[(instance_id, candidate_name)]
        risk = risk_records[(instance_id, candidate_name)]
        mask = numeric["target_mask"]
        if not bool(mask[time_index]) or not bool(mask[cost_index]):
            continue
        rows.append({
            "instance_id": instance_id,
            "candidate_name": candidate_name,
            "actual_time": float(numeric["actual"][time_index]),
            "actual_cost_change": float(numeric["actual"][cost_index]),
            "predicted_time": float(numeric["predicted_mean"][time_index]),
            "time_rank_score": float(ranking["ranking_mean"][0]),
            "cost_probability": float(risk["cost_probability"]),
            "time_uncertainty": float(numeric["predicted_std"][time_index]),
            "cost_uncertainty": float(numeric["predicted_std"][cost_index]),
        })
    numeric_spearman, numeric_by_instance = _mean_instance_spearman(
        rows,
        "predicted_time",
        "actual_time",
    )
    ranking_spearman, ranking_by_instance = _mean_instance_spearman(
        rows,
        "time_rank_score",
        "actual_time",
    )
    # 若排序头方向与真实时间负相关，统一翻转后再执行最小化选择。
    ranking_direction = 1.0 if ranking_spearman >= 0.0 else -1.0
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["instance_id"]].append(row)
    regrets, selected_rows = [], []
    for instance_id, values in grouped.items():
        actual_feasible = [
            row for row in values if row["actual_cost_change"] <= cost_limit
        ]
        predicted_feasible = [
            row for row in values
            if row["cost_probability"] >= probability_threshold
        ]
        if not actual_feasible or not predicted_feasible:
            continue
        selected = min(
            predicted_feasible,
            key=lambda row: ranking_direction * row["time_rank_score"],
        )
        best_time = min(row["actual_time"] for row in actual_feasible)
        regret = (selected["actual_time"] - best_time) / max(best_time, 1e-9)
        regrets.append(float(regret))
        selected_rows.append({
            "instance_id": instance_id,
            "candidate_name": selected["candidate_name"],
            "actual_time": selected["actual_time"],
            "actual_cost_change": selected["actual_cost_change"],
            "cost_probability": selected["cost_probability"],
            "regret": float(regret),
        })
    predicted_feasible_rows = [
        row for row in rows if row["cost_probability"] >= probability_threshold
    ]
    false_feasible = [
        row for row in predicted_feasible_rows
        if row["actual_cost_change"] > cost_limit
    ]
    return {
        "candidate_count": len(rows),
        "instance_count": len(grouped),
        "probability_threshold": probability_threshold,
        "cost_limit": cost_limit,
        "customer_counts": list(customer_counts) if customer_counts else None,
        "numeric_time_spearman": numeric_spearman,
        "ranking_time_spearman": ranking_spearman,
        "numeric_time_spearman_by_instance": numeric_by_instance,
        "ranking_time_spearman_by_instance": ranking_by_instance,
        "predicted_feasible_count": len(predicted_feasible_rows),
        "false_feasible_count": len(false_feasible),
        "false_feasible_rate": (
            len(false_feasible) / len(predicted_feasible_rows)
            if predicted_feasible_rows else 1.0
        ),
        "selection_instance_count": len(regrets),
        "mean_selection_regret": float(np.mean(regrets)) if regrets else float("inf"),
        "median_selection_regret": float(np.median(regrets)) if regrets else float("inf"),
        "selected_rows": selected_rows,
        "mean_time_uncertainty": float(np.mean([
            row["time_uncertainty"] for row in rows
        ])),
        "mean_cost_uncertainty": float(np.mean([
            row["cost_uncertainty"] for row in rows
        ])),
    }


def evaluate_pool_ood_uncertainty(
    pool_payload: dict[str, list[dict[str, Any]]],
    *,
    near_threshold: float = 0.20,
    far_threshold: float = 0.50,
) -> dict[str, Any]:
    """比较接近与远离历史训练划分的候选代理不确定性。"""
    near, far = [], []
    for rows in pool_payload.values():
        for row in rows:
            uncertainty = row["uncertainty"]["numeric"]
            combined = float(
                uncertainty["downstream_total_seconds"]
                + uncertainty["final_cost"]
            )
            distance = float(row["existing_hamming_distance"])
            if distance <= near_threshold:
                near.append(combined)
            if distance >= far_threshold:
                far.append(combined)
    near_mean = float(np.mean(near)) if near else float("nan")
    far_mean = float(np.mean(far)) if far else float("nan")
    return {
        "near_threshold": near_threshold,
        "far_threshold": far_threshold,
        "near_count": len(near),
        "far_count": len(far),
        "near_mean_uncertainty": near_mean,
        "far_mean_uncertainty": far_mean,
        "far_to_near_ratio": far_mean / max(near_mean, 1e-9),
    }


def supervised_gate(report: dict[str, Any]) -> dict[str, Any]:
    """按阶段3预设门槛判断是否允许进入构造式PPO。"""
    checks = {
        "false_feasible_rate_le_10pct": report["false_feasible_rate"] <= 0.10,
        "ranking_spearman_ge_070": report["ranking_time_spearman"] >= 0.70,
        "mean_regret_le_5pct": report["mean_selection_regret"] <= 0.05,
        "ood_uncertainty_ratio_gt_1": (
            report["ood_uncertainty"]["far_to_near_ratio"] > 1.0
        ),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
    }
