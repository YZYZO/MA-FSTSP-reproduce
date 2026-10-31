"""构造直接划分专用的监督缓存与角色配置。"""

from __future__ import annotations

import copy
import random
from typing import Any

from .deep_sets_data import InstanceSplit


HISTORICAL_CONSTRUCTIVE_KINDS = (
    "stay",
    "road",
    "forest",
    "gap",
    "graph",
    "kmedoids",
)


def build_constructive_training_cache(cache: dict[str, Any]) -> dict[str, Any]:
    """
    从完整GNN缓存提取MST基准和历史直接构造候选。

    输入缓存的实例静态道路图保持不变；输出仅缩减records，不修改原对象。
    """
    selected = [
        record
        for record in cache["records"]
        if str(record["candidate_kind"]) in HISTORICAL_CONSTRUCTIVE_KINDS
    ]
    instance_ids = {str(record["instance_id"]) for record in selected}
    return {
        **cache,
        "instances": {
            instance_id: value
            for instance_id, value in cache["instances"].items()
            if instance_id in instance_ids
        },
        "records": selected,
        "cache_type": "constructive_partition_gnn",
        "source_cache_type": cache.get("cache_type"),
        "constructive_candidate_kinds": list(HISTORICAL_CONSTRUCTIVE_KINDS),
    }


def build_known_instance_candidate_holdout(
    cache: dict[str, Any],
    *,
    customer_count: int = 50,
    random_seed: int = 261007,
) -> tuple[dict[str, Any], InstanceSplit, dict[str, Any]]:
    """
    在同一批已知实例内按候选划分训练、验证和测试，返回伪实例缓存与切分。

    每个物理实例的直接构造候选互斥分配到三个集合；MST基准复制到三个集合，
    因为它只承担共同参照。该切分只能评价已知实例内插，不能作为实例泛化证据。
    """
    constructive = build_constructive_training_cache(cache)
    by_instance: dict[str, list[dict[str, Any]]] = {}
    baselines: dict[str, dict[str, Any]] = {}
    for record in constructive["records"]:
        instance_id = str(record["instance_id"])
        static = constructive["instances"][instance_id]
        if int(static["customer_count"]) != int(customer_count):
            continue
        if str(record["candidate_kind"]) == "stay":
            baselines[instance_id] = record
        else:
            by_instance.setdefault(instance_id, []).append(record)

    generator = random.Random(random_seed)
    new_instances: dict[str, Any] = {}
    new_records: list[dict[str, Any]] = []
    split_ids = {"train": [], "validation": [], "test": []}
    audit = {"instances": {}, "customer_count": customer_count}
    for instance_id in sorted(by_instance):
        values = sorted(
            by_instance[instance_id],
            key=lambda record: str(record["candidate_name"]),
        )
        generator.shuffle(values)
        if len(values) < 6 or instance_id not in baselines:
            continue
        test_count = max(2, int(round(len(values) * 0.30)))
        validation_count = max(1, int(round(len(values) * 0.20)))
        train_count = len(values) - validation_count - test_count
        if train_count < 2:
            train_count = 2
            test_count = len(values) - train_count - validation_count
        slices = {
            "train": values[:train_count],
            "validation": values[train_count:train_count + validation_count],
            "test": values[train_count + validation_count:],
        }
        audit["instances"][instance_id] = {}
        for split_name, records in slices.items():
            pseudo_id = f"{instance_id}::{split_name}"
            split_ids[split_name].append(pseudo_id)
            new_instances[pseudo_id] = copy.deepcopy(
                constructive["instances"][instance_id]
            )
            baseline = copy.deepcopy(baselines[instance_id])
            baseline["instance_id"] = pseudo_id
            new_records.append(baseline)
            for record in records:
                copied = copy.deepcopy(record)
                copied["instance_id"] = pseudo_id
                new_records.append(copied)
            audit["instances"][instance_id][split_name] = [
                str(record["candidate_name"]) for record in records
            ]

    holdout_cache = {
        **constructive,
        "instances": new_instances,
        "records": new_records,
        "cache_type": "constructive_known_instance_candidate_holdout",
        "evaluation_scope": "known_instance_candidate_holdout_only",
    }
    split = InstanceSplit(
        train_ids=tuple(split_ids["train"]),
        validation_ids=tuple(split_ids["validation"]),
        test_ids=tuple(split_ids["test"]),
    )
    audit["split"] = {
        "train_ids": list(split.train_ids),
        "validation_ids": list(split.validation_ids),
        "test_ids": list(split.test_ids),
    }
    return holdout_cache, split, audit
