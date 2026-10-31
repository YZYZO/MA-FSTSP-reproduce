"""生成从零客户划分候选，并筛选少量服务器真实复核输入。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partition_learning.constructive_candidates import (  # noqa: E402
    CONSTRUCTIVE_FAMILIES,
    generate_constructive_candidates,
    score_constructive_candidates,
    select_constructive_candidates,
)
from src.partition_learning.constructive_environment import (  # noqa: E402
    ConstructivePartitionEnvironment,
)
from src.partition_learning.surrogate_bundle import PartitionSurrogateBundle  # noqa: E402


def parse_arguments() -> argparse.Namespace:
    """解析代理部署包、实例列表、候选规模和输出目录。"""
    parser = argparse.ArgumentParser(description="准备从零构造划分监督候选")
    parser.add_argument("--bundle-manifest", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--instance-id", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidates-per-instance", type=int, default=140)
    parser.add_argument("--selected-per-instance", type=int, default=20)
    parser.add_argument("--seed", type=int, default=261007)
    parser.add_argument("--distance-batch-size", type=int, default=128)
    return parser.parse_args()


def _road_functions(bundle: PartitionSurrogateBundle):
    """从代理上下文返回仓库亲和距离和客户对称道路距离函数。"""
    query = bundle.predictors["numeric"].context["truck"].query

    def affinity(depot: int, customer: int) -> float:
        """返回仓库与客户的有向往返道路距离。"""
        return float(query(int(depot), int(customer)) + query(int(customer), int(depot)))

    def symmetric_road(first: int, second: int) -> float:
        """返回两个道路节点的双向平均距离。"""
        return float(
            0.5
            * (query(int(first), int(second)) + query(int(second), int(first)))
        )

    return affinity, symmetric_road


def _coordinates(bundle: PartitionSurrogateBundle) -> dict[int, tuple[float, float]]:
    """从GraphML节点属性提取当前实例仓库和客户坐标。"""
    graph = bundle.predictors["numeric"].graph
    nodes = [*bundle.instance.depots, *bundle.instance.cities]

    def coordinate(node: int) -> tuple[float, float]:
        """兼容x/y与pos两类GraphML节点坐标格式。"""
        attributes = graph.nodes[int(node)]
        if "x" in attributes and "y" in attributes:
            return float(attributes["x"]), float(attributes["y"])
        position = attributes["pos"]
        return float(position[0]), float(position[1])

    return {int(node): coordinate(int(node)) for node in nodes}


def _existing_assignments(bundle: PartitionSurrogateBundle) -> list[np.ndarray]:
    """从GNN缓存提取同实例已有候选归属，供训练分布距离计算。"""
    cache = bundle.predictors["numeric"].cache
    return [
        np.asarray(record["candidate_customer_group"], dtype=np.int64)
        for record in cache["records"]
        if record["instance_id"] == bundle.instance.instance_id
    ]


def _flatten_uncertainty(uncertainty: dict[str, Any]) -> dict[str, float]:
    """把三角色嵌套不确定性展平为服务器复核兼容的纯浮点字典。"""
    flattened: dict[str, float] = {}
    for role, values in uncertainty.items():
        for name, value in values.items():
            key = name if role == "numeric" else f"{role}_{name}"
            flattened[key] = float(value)
    return flattened


def _json_row(row: dict[str, Any], *, include_assignment: bool) -> dict[str, Any]:
    """把评分候选转换为可持久化JSON对象。"""
    result = {
        key: value
        for key, value in row.items()
        if key not in {"partition", "assignment", "uncertainty"}
    }
    result["partition"] = {
        str(depot): list(customers)
        for depot, customers in row["partition"].items()
    }
    result["uncertainty"] = {
        role: {name: float(value) for name, value in values.items()}
        for role, values in row["uncertainty"].items()
    }
    if include_assignment:
        result["assignment"] = np.asarray(row["assignment"]).tolist()
    return result


def _validation_row(row: dict[str, Any]) -> dict[str, Any]:
    """把已选候选转换为run_partition_rl_validation.py可直接读取的格式。"""
    return {
        "name": row["name"],
        "partition": {
            str(depot): list(customers)
            for depot, customers in row["partition"].items()
        },
        "surrogate_score": float(row["prediction"]["downstream_total_seconds"]),
        "surrogate_score_improvement": float(row["predicted_time_saving"]),
        "surrogate_prediction": {
            name: float(value) for name, value in row["prediction"].items()
        },
        "surrogate_uncertainty": _flatten_uncertainty(row["uncertainty"]),
        "subset_metadata": {
            "source": "scratch_constructive_stage2",
            "family": row["family"],
            "parameters": row["parameters"],
            "existing_hamming_distance": float(row["existing_hamming_distance"]),
            "size_std": float(row["size_std"]),
            "complexity_max": float(row["complexity_max"]),
            "complexity_imbalance": float(row["complexity_imbalance"]),
        },
    }


def _validate_environment(
    bundle: PartitionSurrogateBundle,
    affinity,
    symmetric_road,
) -> dict[str, Any]:
    """在真实实例上从空状态完成一次合法构造，返回覆盖与掩码审计。"""
    environment = ConstructivePartitionEnvironment(
        bundle.instance,
        affinity,
        symmetric_road,
    )
    initial = environment.reset()
    masked_action_counts = []
    while not environment.done:
        observation = environment.observation()
        valid = np.flatnonzero(observation.action_mask)
        masked_action_counts.append(environment.depot_count - len(valid))
        # 验证轨迹选择预计道路代价最低的合法仓库，不使用MST客户归属。
        customer_index = environment.customers.index(environment.current_customer)
        selected = min(
            valid,
            key=lambda index: environment.affinity_matrix[customer_index, index],
        )
        environment.step(environment.depots[int(selected)])
    partition = environment.final_partition()
    assigned = [customer for group in partition.values() for customer in group]
    return {
        "starts_empty": bool(np.all(initial.assignment == -1)),
        "customer_count": environment.customer_count,
        "assigned_count": len(assigned),
        "unique_assigned_count": len(set(assigned)),
        "complete": set(assigned) == set(environment.customers),
        "group_sizes": {str(depot): len(group) for depot, group in partition.items()},
        "group_size_cap": environment.group_size_cap,
        "complexity_cap": environment.complexity_cap,
        "steps_with_masked_actions": int(sum(value > 0 for value in masked_action_counts)),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    """把阶段1环境审计和阶段2候选覆盖写成人工可读报告。"""
    lines = [
        "# 从零构造划分阶段1–2报告",
        "",
        "候选生成与环境均不读取MST客户归属；MST仅由监督代理内部用于相对标签。",
        "",
        "|实例|规模|候选池|已选真值候选|算法族|最小/平均/最大训练集距离|环境完整|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for instance_id, summary in report["instances"].items():
        distance = summary["existing_hamming_distance"]
        lines.append(
            f"|{instance_id}|{summary['customer_count']}|"
            f"{summary['candidate_count']}|{summary['selected_count']}|"
            f"{summary['family_count']}|"
            f"{distance['min']:.1%}/{distance['mean']:.1%}/{distance['max']:.1%}|"
            f"{'是' if summary['environment_validation']['complete'] else '否'}|"
        )
    lines.extend([
        "",
        "真实Phase 2/3尚未在本地运行；已选候选文件用于后续服务器复核。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """逐实例生成、代理评分、分层筛选并导出服务器候选。"""
    arguments = parse_arguments()
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_payload: dict[str, list[dict[str, Any]]] = {}
    pool_payload: dict[str, list[dict[str, Any]]] = {}
    report: dict[str, Any] = {
        "kind": "scratch_constructive_candidate_preparation",
        "constructive_families": list(CONSTRUCTIVE_FAMILIES),
        "configuration": {
            "bundle_manifest": str(arguments.bundle_manifest.resolve()),
            "result_root": str(arguments.result_root.resolve()),
            "candidates_per_instance": arguments.candidates_per_instance,
            "selected_per_instance": arguments.selected_per_instance,
            "seed": arguments.seed,
            "excluded_customer_count": 150,
            "excluded_graph": "manhattan_55k",
        },
        "instances": {},
    }
    for instance_index, instance_id in enumerate(arguments.instance_id):
        print(f"[constructive] 加载 {instance_id}", flush=True)
        bundle = PartitionSurrogateBundle(
            arguments.bundle_manifest.resolve(),
            arguments.result_root.resolve(),
            instance_id,
            distance_batch_size=arguments.distance_batch_size,
        )
        if len(bundle.instance.cities) not in {50, 100}:
            raise ValueError(f"阶段2只允许50/100客户实例：{instance_id}")
        if bundle.instance.graph_name == "manhattan_55k":
            raise ValueError(f"阶段2禁止本地加载55K：{instance_id}")
        affinity, symmetric_road = _road_functions(bundle)
        environment_validation = _validate_environment(
            bundle,
            affinity,
            symmetric_road,
        )
        candidates = generate_constructive_candidates(
            bundle.instance,
            affinity,
            symmetric_road,
            _coordinates(bundle),
            candidate_count=arguments.candidates_per_instance,
            random_seed=arguments.seed + instance_index,
        )
        scored = score_constructive_candidates(
            candidates,
            bundle,
            _existing_assignments(bundle),
        )
        selected = select_constructive_candidates(
            scored,
            bundle.instance.cities,
            selection_count=arguments.selected_per_instance,
        )
        pool_payload[instance_id] = [
            _json_row(row, include_assignment=True) for row in scored
        ]
        validation_payload[instance_id] = [
            _validation_row(row) for row in selected
        ]
        distances = np.asarray([
            row["existing_hamming_distance"] for row in scored
        ])
        report["instances"][instance_id] = {
            "customer_count": len(bundle.instance.cities),
            "graph_name": bundle.instance.graph_name,
            "candidate_count": len(scored),
            "selected_count": len(selected),
            "family_count": len({row["family"] for row in scored}),
            "family_counts": dict(Counter(row["family"] for row in scored)),
            "selected_family_counts": dict(Counter(
                row["family"] for row in selected
            )),
            "existing_hamming_distance": {
                "min": float(np.min(distances)),
                "mean": float(np.mean(distances)),
                "max": float(np.max(distances)),
            },
            "environment_validation": environment_validation,
        }
        print(
            f"[constructive] {instance_id}: 候选={len(scored)}，已选={len(selected)}",
            flush=True,
        )
    (output_dir / "constructive_candidate_pool.json").write_text(
        json.dumps(pool_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "constructive_candidates_for_true_validation.json").write_text(
        json.dumps(validation_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage1_2_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "stage1_2_report.md", report)
    print(f"[constructive] 输出={output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
