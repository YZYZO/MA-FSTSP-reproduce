"""把公平代理搜索结果与真实Phase 2/3候选记录连接并计算最终指标。"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np


def _partition_signature(partition: dict[Any, Iterable[int]]) -> tuple:
    """输入JSON或整数键划分，输出仓库和客户均稳定排序的完整划分签名。"""
    return tuple(
        (int(depot), tuple(sorted(map(int, customers))))
        for depot, customers in sorted(
            partition.items(), key=lambda item: int(item[0])
        )
    )


def _exact_record(record: dict[str, Any]) -> bool:
    """判断真实候选是否精确完成且没有删失、超时或回退。"""
    labels = record["labels"]
    return bool(
        labels.get("candidate_exact", False)
        and not labels.get("candidate_right_censored", False)
        and int(labels.get("right_censored_groups", 0)) == 0
        and int(labels.get("timeout_groups", 0)) == 0
        and int(labels.get("fallback_groups", 0)) == 0
    )


def build_true_search_comparison(
    search_report: dict[str, Any],
    candidate_records: Iterable[dict[str, Any]],
    *,
    cost_limit: float = 0.10,
) -> dict[str, Any]:
    """
    连接代理搜索最佳划分和真实候选记录，计算逐实例及跨实例指标。

    真实后悔值以本次实际复核候选中的最快成本可行解为Oracle；它不是全划分空间
    的全局最优值。代理判断可行但真实成本越界时保留为假可行，不事后改成MST。
    """
    by_instance: dict[str, dict[tuple, dict[str, Any]]] = defaultdict(dict)
    baseline_by_instance: dict[str, dict[str, Any]] = {}
    for record in candidate_records:
        instance_id = str(record["instance_id"])
        signature = _partition_signature(record["partition"])
        by_instance[instance_id][signature] = record
        if str(record.get("candidate_name")) == "mst":
            baseline_by_instance[instance_id] = record

    instance_results: dict[str, dict[str, Any]] = {}
    method_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for instance_id, methods in search_report["instances"].items():
        true_lookup = by_instance.get(instance_id, {})
        baseline = baseline_by_instance.get(instance_id)
        if baseline is None:
            raise ValueError(f"实例 {instance_id} 的真实记录缺少MST。")
        exact_feasible = [
            record for record in true_lookup.values()
            if _exact_record(record)
            and float(record["labels"]["cost_change_ratio"]) <= cost_limit
        ]
        oracle = min(
            exact_feasible,
            key=lambda record: float(record["labels"]["downstream_total_seconds"]),
        ) if exact_feasible else None
        oracle_time = (
            float(oracle["labels"]["downstream_total_seconds"])
            if oracle is not None else float("nan")
        )

        method_results: dict[str, Any] = {}
        for method, search in methods.items():
            signature = _partition_signature(search["best"]["partition"])
            record = true_lookup.get(signature)
            if record is None:
                row = {
                    "method": method,
                    "true_record_found": False,
                    "true_exact": False,
                    "true_cost_feasible": False,
                    "true_feasible_improvement": False,
                    "true_cost_change_ratio": None,
                    "constraint_violation_ratio": None,
                    "true_time_saving_ratio": None,
                    "true_feasible_regret_ratio": None,
                    "proxy_false_feasible": None,
                }
            else:
                labels = record["labels"]
                exact = _exact_record(record)
                cost_change = float(labels["cost_change_ratio"])
                feasible = exact and cost_change <= cost_limit
                time_value = float(labels["downstream_total_seconds"])
                time_saving = float(labels["downstream_time_saving_ratio"])
                proxy_claimed_feasible = bool(search["best"]["feasible"])
                row = {
                    "method": method,
                    "true_record_found": True,
                    "true_candidate_name": str(record["candidate_name"]),
                    "true_exact": exact,
                    "true_cost_feasible": feasible,
                    "true_feasible_improvement": feasible and time_saving > 0.0,
                    "true_cost_change_ratio": cost_change,
                    "constraint_violation_ratio": (
                        max(0.0, cost_change - cost_limit) if exact else None
                    ),
                    "true_time_saving_ratio": time_saving if feasible else None,
                    "true_feasible_regret_ratio": (
                        (time_value - oracle_time) / max(oracle_time, 1e-9)
                        if feasible and oracle is not None else None
                    ),
                    "proxy_false_feasible": (
                        proxy_claimed_feasible and not feasible
                    ),
                }
            row.update({
                "surrogate_query_count": int(search["surrogate_query_count"]),
                "generation_seconds": float(search.get("generation_seconds", 0.0)),
                "proxy_returned_mst": bool(search["returned_mst"]),
                "predicted_time_saving_ratio": float(
                    search["predicted_time_saving_ratio"]
                ),
                "predicted_cost_ucb_change": float(
                    search["best"]["cost_ucb_change"]
                ),
            })
            method_results[method] = row
            method_rows[method].append(row)
        instance_results[instance_id] = {
            "true_evaluated_partition_count": len(true_lookup),
            "true_exact_feasible_partition_count": len(exact_feasible),
            "oracle_candidate_name": (
                str(oracle["candidate_name"]) if oracle is not None else None
            ),
            "oracle_downstream_total_seconds": (
                oracle_time if oracle is not None else None
            ),
            "methods": method_results,
        }

    aggregate: dict[str, Any] = {}
    for method, rows in sorted(method_rows.items()):
        found = [row for row in rows if row["true_record_found"]]
        feasible = [row for row in found if row["true_cost_feasible"]]
        improvements = [row for row in feasible if row["true_feasible_improvement"]]
        violations = [
            row["constraint_violation_ratio"] for row in found
            if row["constraint_violation_ratio"] is not None
        ]
        regrets = [
            row["true_feasible_regret_ratio"] for row in feasible
            if row["true_feasible_regret_ratio"] is not None
        ]
        savings = [
            row["true_time_saving_ratio"] for row in feasible
            if row["true_time_saving_ratio"] is not None
        ]
        aggregate[method] = {
            "instance_count": len(rows),
            "true_record_coverage": len(found) / max(len(rows), 1),
            "true_exact_fraction": float(np.mean([
                row["true_exact"] for row in found
            ])) if found else 0.0,
            "true_cost_feasible_fraction": len(feasible) / max(len(rows), 1),
            "true_feasible_improvement_fraction": len(improvements) / max(len(rows), 1),
            "proxy_false_feasible_fraction": float(np.mean([
                bool(row["proxy_false_feasible"]) for row in found
            ])) if found else 0.0,
            "mean_constraint_violation_ratio": (
                float(np.mean(violations)) if violations else None
            ),
            "mean_time_saving_given_feasible": (
                float(np.mean(savings)) if savings else None
            ),
            "best_feasible_time_saving": (
                float(np.max(savings)) if savings else None
            ),
            "mean_true_feasible_regret_ratio": (
                float(np.mean(regrets)) if regrets else None
            ),
            "returned_mst_fraction": float(np.mean([
                row["proxy_returned_mst"] for row in rows
            ])),
            "mean_surrogate_query_count": float(np.mean([
                row["surrogate_query_count"] for row in rows
            ])),
            "mean_generation_seconds": float(np.mean([
                row["generation_seconds"] for row in rows
            ])),
        }

    return {
        "kind": "partition_fair_search_true_comparison",
        "cost_limit": float(cost_limit),
        "oracle_scope": "server_validated_candidate_pool_only",
        "instances": instance_results,
        "aggregate": aggregate,
    }


def build_probability_threshold_comparison(
    runs: Iterable[dict[str, Any]],
    *,
    instance_id: str,
    cost_limit: float = 0.10,
) -> dict[str, Any]:
    """
    汇总同一实例不同成本可行概率阈值的训练与真实复核结果。

    输入每档阈值的训练报告和真实候选记录；输出真实可行率、约束违反、
    时间节省、PPO最终选择及候选池内后悔值。这里的Oracle只覆盖各阈值
    自己实际复核的候选，不能解释为全划分空间的全局最优。
    """
    threshold_rows: list[dict[str, Any]] = []
    for run in runs:
        threshold = float(run["threshold"])
        training_report = run["training_report"]
        training_instance = training_report["instances"].get(instance_id)
        if training_instance is None:
            raise ValueError(f"训练报告缺少实例：{instance_id}")

        # 真实记录按规范划分去重，使PPO best与deterministic重合时仍能正确连接。
        true_lookup = {
            _partition_signature(record["partition"]): record
            for record in run["candidate_records"]
            if str(record["instance_id"]) == instance_id
        }
        if not true_lookup:
            raise ValueError(f"阈值 {threshold:.2f} 缺少实例真实记录：{instance_id}")

        baseline = next(
            (
                record for record in true_lookup.values()
                if str(record.get("candidate_name")) == "mst"
            ),
            None,
        )
        if baseline is None:
            raise ValueError(f"阈值 {threshold:.2f} 的真实记录缺少MST。")

        exact_candidates = [
            record for record in true_lookup.values()
            if str(record.get("candidate_name")) != "mst" and _exact_record(record)
        ]
        feasible_candidates = [
            record for record in exact_candidates
            if float(record["labels"]["cost_change_ratio"]) <= cost_limit
        ]
        violations = [
            max(
                0.0,
                float(record["labels"]["cost_change_ratio"]) - cost_limit,
            )
            for record in exact_candidates
        ]
        positive_violations = [value for value in violations if value > 0.0]
        feasible_savings = [
            float(record["labels"]["downstream_time_saving_ratio"])
            for record in feasible_candidates
        ]

        oracle_candidates = [baseline, *feasible_candidates]
        oracle = min(
            oracle_candidates,
            key=lambda record: float(
                record["labels"]["downstream_total_seconds"]
            ),
        )
        oracle_time = float(oracle["labels"]["downstream_total_seconds"])

        selected_rollout = training_instance["ppo_best"]
        selected_signature = _partition_signature(
            selected_rollout["final_partition"]
        )
        selected_record = true_lookup.get(selected_signature)
        selected_exact = (
            selected_record is not None and _exact_record(selected_record)
        )
        selected_cost_change = (
            float(selected_record["labels"]["cost_change_ratio"])
            if selected_exact else None
        )
        selected_feasible = bool(
            selected_exact
            and selected_cost_change is not None
            and selected_cost_change <= cost_limit
        )
        selected_time = (
            float(selected_record["labels"]["downstream_total_seconds"])
            if selected_exact else None
        )
        selected_saving = (
            float(selected_record["labels"]["downstream_time_saving_ratio"])
            if selected_exact else None
        )
        selected_prediction = selected_rollout["final_prediction"]

        threshold_rows.append({
            "threshold": threshold,
            "training_episode_count": int(
                training_report.get("training_episode_count", 0)
            ),
            "surrogate_query_count": int(
                training_instance.get("prediction_cache_size", 0)
            ),
            "exported_partition_count": len(true_lookup),
            "non_mst_partition_count": len(exact_candidates),
            "true_exact_fraction": (
                len(exact_candidates)
                / max(len(true_lookup) - 1, 1)
            ),
            "true_cost_feasible_fraction": (
                len(feasible_candidates) / max(len(exact_candidates), 1)
            ),
            "proxy_false_feasible_fraction": (
                1.0 - len(feasible_candidates) / max(len(exact_candidates), 1)
            ),
            "mean_constraint_violation_ratio": (
                float(np.mean(violations)) if violations else 0.0
            ),
            "mean_positive_constraint_violation_ratio": (
                float(np.mean(positive_violations))
                if positive_violations else 0.0
            ),
            "mean_time_saving_given_feasible": (
                float(np.mean(feasible_savings)) if feasible_savings else None
            ),
            "best_feasible_time_saving": max([0.0, *feasible_savings]),
            "oracle_candidate_name": str(oracle["candidate_name"]),
            "selected_true_record_found": selected_record is not None,
            "selected_true_candidate_name": (
                str(selected_record["candidate_name"])
                if selected_record is not None else None
            ),
            "selected_true_exact": bool(selected_exact),
            "selected_true_cost_feasible": selected_feasible,
            "selected_true_cost_change_ratio": selected_cost_change,
            "selected_true_time_saving_ratio": selected_saving,
            "selected_true_feasible_regret_ratio": (
                (selected_time - oracle_time) / max(oracle_time, 1e-9)
                if selected_feasible and selected_time is not None else None
            ),
            "selected_predicted_cost_feasible_probability": float(
                selected_prediction.get(
                    "cost_feasible_probability_10pct",
                    selected_prediction.get("cost_feasible_probability", 0.0),
                )
            ),
            "selected_predicted_cost_p90_change_ratio": float(
                selected_prediction.get("cost_change_p90", float("nan"))
            ),
            "selected_returned_mst": bool(
                selected_rollout.get("fallback_to_mst", False)
            ),
        })

    # 推荐规则先要求本档所有复核候选均满足真实成本硬约束，再最大化PPO实际选择的收益。
    safe_rows = [
        row for row in threshold_rows
        if row["true_cost_feasible_fraction"] >= 1.0
        and row["selected_true_cost_feasible"]
        and row["selected_true_time_saving_ratio"] is not None
        and row["selected_true_time_saving_ratio"] > 0.0
    ]
    recommended = max(
        safe_rows,
        key=lambda row: float(row["selected_true_time_saving_ratio"]),
        default=None,
    )
    return {
        "kind": "partition_rl_probability_threshold_true_ablation",
        "scope": "single_known_instance_non_generalization",
        "instance_id": instance_id,
        "cost_limit": float(cost_limit),
        "oracle_scope": "each_threshold_validated_candidate_pool_only",
        "thresholds": sorted(
            threshold_rows,
            key=lambda row: float(row["threshold"]),
        ),
        "recommended_threshold": (
            float(recommended["threshold"])
            if recommended is not None else None
        ),
        "recommendation_rule": (
            "所有真实复核候选成本可行，PPO实际选择真实时间节省最大"
        ),
    }


def aggregate_true_search_replicates(
    comparisons: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """
    汇总多个随机种子的公平搜索真实比较报告。

    输入带标签的单次真实比较报告；输出逐方法跨重复的成本可行率、时间节省、
    后悔值和查询开销，并按预设门槛判断PPO是否值得继续作为主搜索方法。
    """
    rows_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cost_limits = set()
    replicate_labels: list[str] = []
    for comparison in comparisons:
        label = str(comparison["label"])
        report = comparison["report"]
        replicate_labels.append(label)
        cost_limits.add(float(report["cost_limit"]))
        for instance_id, instance in report["instances"].items():
            for method, source in instance["methods"].items():
                rows_by_method[method].append({
                    "replicate": label,
                    "instance_id": instance_id,
                    **source,
                })
    if len(cost_limits) != 1:
        raise ValueError("重复实验的真实成本硬约束不一致。")

    aggregate: dict[str, dict[str, Any]] = {}
    for method, rows in sorted(rows_by_method.items()):
        found = [row for row in rows if row["true_record_found"]]
        feasible = [row for row in found if row["true_cost_feasible"]]
        improved = [row for row in feasible if row["true_feasible_improvement"]]
        violations = [
            float(row["constraint_violation_ratio"])
            for row in found
            if row["constraint_violation_ratio"] is not None
        ]
        savings = [
            float(row["true_time_saving_ratio"])
            for row in feasible
            if row["true_time_saving_ratio"] is not None
        ]
        regrets = [
            float(row["true_feasible_regret_ratio"])
            for row in feasible
            if row["true_feasible_regret_ratio"] is not None
        ]
        aggregate[method] = {
            "replicate_count": len(rows),
            "true_record_coverage": len(found) / max(len(rows), 1),
            "true_cost_feasible_fraction": len(feasible) / max(len(rows), 1),
            "true_feasible_improvement_fraction": len(improved) / max(len(rows), 1),
            "proxy_false_feasible_fraction": float(np.mean([
                bool(row["proxy_false_feasible"]) for row in found
            ])) if found else 0.0,
            "mean_constraint_violation_ratio": (
                float(np.mean(violations)) if violations else None
            ),
            "mean_time_saving_given_feasible": (
                float(np.mean(savings)) if savings else None
            ),
            "std_time_saving_given_feasible": (
                float(np.std(savings)) if savings else None
            ),
            "best_feasible_time_saving": (
                float(np.max(savings)) if savings else None
            ),
            "mean_true_feasible_regret_ratio": (
                float(np.mean(regrets)) if regrets else None
            ),
            "returned_mst_fraction": float(np.mean([
                bool(row["proxy_returned_mst"]) for row in rows
            ])),
            "mean_surrogate_query_count": float(np.mean([
                row["surrogate_query_count"] for row in rows
            ])),
            "mean_generation_seconds": float(np.mean([
                row["generation_seconds"] for row in rows
            ])),
            "replicates": rows,
        }

    safe_non_rl = [
        (method, metrics)
        for method, metrics in aggregate.items()
        if method != "ppo"
        and metrics["true_cost_feasible_fraction"] >= 1.0
        and metrics["mean_time_saving_given_feasible"] is not None
    ]
    best_non_rl = max(
        safe_non_rl,
        key=lambda item: float(item[1]["mean_time_saving_given_feasible"]),
        default=None,
    )
    ppo = aggregate.get("ppo")
    ppo_passes_gate = bool(
        ppo is not None
        and ppo["true_cost_feasible_fraction"] >= 1.0
        and ppo["mean_time_saving_given_feasible"] is not None
        and (
            best_non_rl is None
            or float(ppo["mean_time_saving_given_feasible"])
            > float(best_non_rl[1]["mean_time_saving_given_feasible"])
        )
    )
    return {
        "kind": "partition_fair_search_true_replicate_aggregate",
        "cost_limit": cost_limits.pop(),
        "replicate_labels": replicate_labels,
        "aggregate": aggregate,
        "decision": {
            "ppo_passes_primary_method_gate": ppo_passes_gate,
            "best_safe_non_rl_method": (
                best_non_rl[0] if best_non_rl is not None else None
            ),
            "recommended_primary_method": (
                "ppo" if ppo_passes_gate
                else (best_non_rl[0] if best_non_rl is not None else None)
            ),
            "rule": (
                "PPO必须真实成本全可行，且可行时平均时间节省严格超过最佳非RL方法"
            ),
        },
    }
