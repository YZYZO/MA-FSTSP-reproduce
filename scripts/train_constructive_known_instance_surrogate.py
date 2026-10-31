"""训练已知50客户实例的候选级留出三角色监督代理。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partition_learning.constructive_surrogate import (  # noqa: E402
    build_known_instance_candidate_holdout,
)
from src.partition_learning.gnn_data import load_partition_gnn_cache  # noqa: E402
from src.partition_learning.gnn_training import (  # noqa: E402
    PartitionGNNTrainingConfig,
    partition_loss_profile,
    predict_partition_gnn,
    train_partition_gnn,
)


ROLE_CONFIGURATIONS = {
    "numeric": ("balanced", False, False, False),
    "ranking": ("target_weighted", True, False, False),
    "risk": ("robust_targets", True, True, True),
}


def parse_arguments() -> argparse.Namespace:
    """解析缓存、客户规模、随机种子、训练预算和输出目录。"""
    parser = argparse.ArgumentParser(description="训练已知实例构造划分监督代理")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--customer-count", type=int, default=50, choices=(50, 100))
    parser.add_argument("--split-seed", type=int, default=261007)
    parser.add_argument("--seeds", default="261007,261008,261009")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--instances-per-batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    """创建候选级互斥切分，训练三角色多种子模型并导出测试预测。"""
    arguments = parse_arguments()
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())
    full_cache = load_partition_gnn_cache(arguments.cache.resolve())
    cache, split, audit = build_known_instance_candidate_holdout(
        full_cache,
        customer_count=arguments.customer_count,
        random_seed=arguments.split_seed,
    )
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output_dir / "known_instance_holdout_cache.pt")
    (output_dir / "candidate_split_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "kind": "constructive_known_instance_candidate_holdout",
        "warning": "该结果只评价已知实例内候选泛化，不是新实例或跨路网泛化。",
        "customer_count": arguments.customer_count,
        "split_seed": arguments.split_seed,
        "seeds": list(seeds),
        "physical_instance_count": len(audit["instances"]),
        "record_count": len(cache["records"]),
        "models": [],
    }
    for seed in seeds:
        for role, values in ROLE_CONFIGURATIONS.items():
            loss_profile, separate, time_quantiles, cost_risk = values
            directory = output_dir / "fold_1" / f"seed_{seed}" / role
            checkpoint = directory / "partition_gnn_model.pt"
            report_path = directory / "training_report.json"
            prediction_path = directory / "test_predictions.npz"
            if not checkpoint.is_file() or not report_path.is_file():
                print(f"[known constructive] seed={seed} role={role}", flush=True)
                configuration = PartitionGNNTrainingConfig(
                    random_seed=seed,
                    hidden_dim=64,
                    message_layers=2,
                    message_operator="edge_mlp",
                    max_epochs=arguments.max_epochs,
                    patience=arguments.patience,
                    instances_per_batch=arguments.instances_per_batch,
                    model_variant="gnn_only",
                    separate_ranking_heads=separate,
                    time_quantile_heads=time_quantiles,
                    cost_risk_heads=cost_risk,
                    device=arguments.device,
                )
                _, report = train_partition_gnn(
                    cache,
                    directory,
                    training_config=configuration,
                    loss_config=partition_loss_profile(loss_profile),
                    instance_split=split,
                )
            else:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            if not prediction_path.is_file():
                predictions = predict_partition_gnn(
                    cache,
                    checkpoint,
                    split.test_ids,
                    instances_per_batch=arguments.instances_per_batch,
                )
                np.savez_compressed(prediction_path, **predictions)
            manifest["models"].append({
                "seed": seed,
                "role": role,
                "best_epoch": int(report["best_epoch"]),
                "checkpoint": str(checkpoint),
            })
    (output_dir / "known_instance_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[known constructive] 完成：{output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
