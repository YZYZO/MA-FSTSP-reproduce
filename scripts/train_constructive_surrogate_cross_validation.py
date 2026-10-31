"""在历史直接构造候选上训练三角色GNN并导出实例级折外预测。"""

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
    build_constructive_training_cache,
)
from src.partition_learning.gnn_data import load_partition_gnn_cache  # noqa: E402
from src.partition_learning.gnn_training import (  # noqa: E402
    PartitionGNNTrainingConfig,
    partition_loss_profile,
    predict_partition_gnn,
    stratified_instance_folds,
    train_partition_gnn,
)


ROLE_CONFIGURATIONS = {
    "numeric": {
        "loss_profile": "balanced",
        "separate_ranking_heads": False,
        "time_quantile_heads": False,
        "cost_risk_heads": False,
    },
    "ranking": {
        "loss_profile": "target_weighted",
        "separate_ranking_heads": True,
        "time_quantile_heads": False,
        "cost_risk_heads": False,
    },
    "risk": {
        "loss_profile": "robust_targets",
        "separate_ranking_heads": True,
        "time_quantile_heads": True,
        "cost_risk_heads": True,
    },
}


def parse_arguments() -> argparse.Namespace:
    """解析完整缓存、折数、训练预算和输出目录。"""
    parser = argparse.ArgumentParser(description="训练构造划分三角色折外GNN")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold-count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=261007)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--message-layers", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--instances-per-batch", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _save_predictions(path: Path, predictions: dict[str, np.ndarray]) -> None:
    """把折外推理数组保存为监督门槛读取的压缩NPZ。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **predictions)


def main() -> int:
    """构造专用缓存，对每折和三个角色训练并保存独立测试预测。"""
    arguments = parse_arguments()
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    full_cache = load_partition_gnn_cache(arguments.cache.resolve())
    cache = build_constructive_training_cache(full_cache)
    torch.save(cache, output_dir / "constructive_gnn_cache.pt")
    splits = stratified_instance_folds(
        cache,
        fold_count=arguments.fold_count,
        random_seed=arguments.seed,
    )
    summary = {
        "kind": "constructive_surrogate_cross_validation",
        "source_cache": str(arguments.cache.resolve()),
        "candidate_count": len(cache["records"]),
        "instance_count": len(cache["instances"]),
        "fold_count": len(splits),
        "seed": arguments.seed,
        "roles": ROLE_CONFIGURATIONS,
        "folds": [],
    }
    for fold_index, split in enumerate(splits, start=1):
        fold_report = {
            "fold": fold_index,
            "train_instance_count": len(split.train_ids),
            "validation_instance_count": len(split.validation_ids),
            "test_instance_count": len(split.test_ids),
            "roles": {},
        }
        for role, specification in ROLE_CONFIGURATIONS.items():
            directory = output_dir / f"fold_{fold_index}" / f"seed_{arguments.seed}" / role
            checkpoint_path = directory / "partition_gnn_model.pt"
            prediction_path = directory / "test_predictions.npz"
            report_path = directory / "training_report.json"
            if not checkpoint_path.is_file() or not report_path.is_file():
                print(f"[constructive GNN] fold={fold_index} role={role}", flush=True)
                configuration = PartitionGNNTrainingConfig(
                    random_seed=arguments.seed + fold_index,
                    hidden_dim=arguments.hidden_dim,
                    message_layers=arguments.message_layers,
                    message_operator="edge_mlp",
                    max_epochs=arguments.max_epochs,
                    patience=arguments.patience,
                    instances_per_batch=arguments.instances_per_batch,
                    model_variant="gnn_only",
                    separate_ranking_heads=specification["separate_ranking_heads"],
                    time_quantile_heads=specification["time_quantile_heads"],
                    cost_risk_heads=specification["cost_risk_heads"],
                    device=arguments.device,
                )
                _, training_report = train_partition_gnn(
                    cache,
                    directory,
                    training_config=configuration,
                    loss_config=partition_loss_profile(specification["loss_profile"]),
                    instance_split=split,
                )
            else:
                training_report = json.loads(report_path.read_text(encoding="utf-8"))
            if not prediction_path.is_file():
                predictions = predict_partition_gnn(
                    cache,
                    checkpoint_path,
                    split.test_ids,
                    instances_per_batch=arguments.instances_per_batch,
                )
                _save_predictions(prediction_path, predictions)
            fold_report["roles"][role] = {
                "best_epoch": int(training_report["best_epoch"]),
                "checkpoint": str(checkpoint_path),
                "test_predictions": str(prediction_path),
            }
        summary["folds"].append(fold_report)
    (output_dir / "cross_validation_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[constructive GNN] 完成：{output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
