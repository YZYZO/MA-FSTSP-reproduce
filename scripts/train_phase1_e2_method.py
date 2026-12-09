"""在冻结成本代理下训练一种 E2 目标场景客户划分策略。"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_phase1_e2_teacher_labels import load_e2_inputs
from src.phase1_e2_protocol import partition_diagnostics
from src.phase1_e2_target import (
    E2_METHOD_BY_KEY,
    E2PartitionPolicy,
    FrozenPartitionCostEvaluator,
    collate_policy_features,
    repeat_policy_batch,
)
from src.phase1_partition_benchmark import PartitionPrediction


def build_parser() -> argparse.ArgumentParser:
    """构造单方法训练参数；输入为空，输出命令行解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=list(E2_METHOD_BY_KEY), required=True)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--feature-cache-dir', type=Path, required=True)
    parser.add_argument('--teacher-dir', type=Path, required=True)
    parser.add_argument('--surrogate-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=261209)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--samples-per-instance', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--entropy-weight', type=float, default=0.01)
    parser.add_argument('--gradient-clip', type=float, default=2.0)
    parser.add_argument('--prediction-batch-size', type=int, default=128)
    parser.add_argument('--torch-threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    return parser


def _write_json(path: Path, payload: dict) -> None:
    """原子化写入训练报告。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def _seed_everything(seed: int) -> None:
    """固定 Python、NumPy、PyTorch 与可用 CUDA 随机状态。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_assignments(directory: Path, identifiers: list[str], field: str) -> dict[str, np.ndarray]:
    """读取 MST 或代理教师分配；输入目录、身份和字段，输出按身份索引的数组。"""

    assignments = {}
    for instance_id in identifiers:
        payload = json.loads((directory / f'{instance_id}.json').read_text(encoding='utf-8'))
        assignments[instance_id] = np.asarray(payload[field], dtype=np.int64)
    return assignments


def _batches(records: list, batch_size: int, rng: random.Random | None = None):
    """按可选随机顺序产生小批次；输入记录、批量和随机数，逐批输出列表。"""

    order = list(range(len(records)))
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        yield [records[index] for index in order[start:start + batch_size]]


def evaluate_policy(
    model: E2PartitionPolicy,
    records: list,
    evaluator: FrozenPartitionCostEvaluator,
    mst_costs: dict[str, float],
    teacher_assignments: dict[str, np.ndarray],
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[dict, dict[str, np.ndarray]]:
    """
    用贪心解码评价策略的验证集代理成本。

    输入：策略、验证记录、冻结评价器、MST成本和教师标签。
    输出：聚合指标以及每实例分配。
    逻辑：模型选择只看验证代理成本；教师一致率和负载形态仅作诊断。
    """

    model.eval()
    assignments: dict[str, np.ndarray] = {}
    costs = []
    baselines = []
    agreements = []
    diagnostics = []
    with torch.no_grad():
        for record_batch in _batches(records, batch_size):
            batch = collate_policy_features(record_batch, device)
            selected, _, _ = model.sample(batch, greedy=True)
            selected_np = selected.cpu().numpy()
            batch_costs = evaluator.score(batch['instance_ids'], selected_np)
            for instance_id, assignment, cost in zip(
                batch['instance_ids'], selected_np, batch_costs
            ):
                assignments[instance_id] = assignment.copy()
                costs.append(float(cost))
                baselines.append(float(mst_costs[instance_id]))
                agreements.append(float(np.mean(assignment == teacher_assignments[instance_id])))
                diagnostics.append(
                    partition_diagnostics(
                        assignment, evaluator.instances[instance_id].depot_count
                    )
                )
    cost_array = np.asarray(costs)
    baseline_array = np.asarray(baselines)
    relative = (baseline_array - cost_array) / baseline_array
    metrics = {
        'instance_count': len(costs),
        'mean_predicted_cost': float(cost_array.mean()),
        'mean_mst_predicted_cost': float(baseline_array.mean()),
        'mean_relative_improvement_vs_mst': float(relative.mean()),
        'median_relative_improvement_vs_mst': float(np.median(relative)),
        'win_rate_vs_mst': float(np.mean(relative > 0)),
        'mean_teacher_customer_agreement': float(np.mean(agreements)),
        'mean_active_depots': float(np.mean([value['active_depots'] for value in diagnostics])),
        'mean_empty_depots': float(np.mean([value['empty_depots'] for value in diagnostics])),
        'mean_max_group_share': float(np.mean([value['max_group_share'] for value in diagnostics])),
        'mean_group_size_cv': float(np.mean([value['group_size_cv'] for value in diagnostics])),
    }
    return metrics, assignments


def train_method(args: argparse.Namespace) -> dict:
    """
    训练并保存一个论文结构适配策略。

    输入：统一数据、冻结代理、方法标识和训练预算。
    输出：完整训练报告及最佳检查点、验证预测。
    逻辑：监督方法拟合共同代理教师；强化学习方法用同实例多轨迹均值作基线。
    """

    report_path = Path(args.output_dir) / 'report.json'
    if args.resume and report_path.exists():
        previous = json.loads(report_path.read_text(encoding='utf-8'))
        if previous.get('status') == 'complete':
            print(f'[E2 训练跳过] {args.method} 已完成', flush=True)
            return previous

    _seed_everything(args.seed)
    torch.set_num_threads(max(1, int(args.torch_threads)))
    device = torch.device(args.device)
    instances, records_by_id, boundary_sizes, split_ids = load_e2_inputs(
        args.dataset_dir,
        args.feature_cache_dir,
        ['train', 'validation'],
    )
    train_records = [records_by_id[value] for value in split_ids['train']]
    validation_records = [records_by_id[value] for value in split_ids['validation']]
    evaluator = FrozenPartitionCostEvaluator(
        args.surrogate_checkpoint,
        instances,
        boundary_sizes,
        device=args.device,
        prediction_batch_size=args.prediction_batch_size,
    )
    teacher_assignments = {}
    for split in ('train', 'validation'):
        teacher_assignments.update(
            _load_assignments(
                Path(args.teacher_dir) / split,
                split_ids[split],
                'teacher_assignment',
            )
        )
    mst_assignments = {}
    for split in ('train', 'validation'):
        for instance_id in split_ids[split]:
            prediction = PartitionPrediction.load(
                Path(args.dataset_dir) / split / 'mst_baseline' / f'{instance_id}.json'
            )
            mst_assignments[instance_id] = np.asarray(prediction.assignment, dtype=np.int64)
    all_ids = split_ids['train'] + split_ids['validation']
    mst_cost_values = evaluator.score(
        all_ids, np.stack([mst_assignments[value] for value in all_ids])
    )
    mst_costs = {key: float(value) for key, value in zip(all_ids, mst_cost_values)}

    spec = E2_METHOD_BY_KEY[args.method]
    model = E2PartitionPolicy(args.method, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    # training_config 固化全部影响训练轨迹的预算，便于服务器结果脱离终端命令独立复现。
    training_config = {
        'hidden_dim': int(args.hidden_dim),
        'epochs': int(args.epochs),
        'patience': int(args.patience),
        'batch_size': int(args.batch_size),
        'samples_per_instance': int(args.samples_per_instance),
        'learning_rate': float(args.learning_rate),
        'entropy_weight': float(args.entropy_weight),
        'gradient_clip': float(args.gradient_clip),
        'prediction_batch_size': int(args.prediction_batch_size),
        'torch_threads': int(args.torch_threads),
        'device': str(args.device),
    }
    rng = random.Random(args.seed)
    best_state = copy.deepcopy(model.state_dict())
    best_validation = float('inf')
    stale_epochs = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        losses = []
        rewards = []
        entropies = []
        for record_batch in _batches(train_records, args.batch_size, rng):
            batch = collate_policy_features(record_batch, device)
            optimizer.zero_grad(set_to_none=True)
            if spec.training_mode == 'supervised':
                logits = model.logits(batch)
                targets = torch.as_tensor(
                    np.stack([teacher_assignments[value] for value in batch['instance_ids']]),
                    device=device,
                )
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
                )
                mean_reward = 0.0
                mean_entropy = float(
                    torch.distributions.Categorical(logits=logits).entropy().mean().detach().cpu()
                )
            else:
                sampled_batch = repeat_policy_batch(batch, args.samples_per_instance)
                selected, log_probability, entropy = model.sample(sampled_batch, greedy=False)
                selected_np = selected.detach().cpu().numpy()
                predicted_cost = evaluator.score(
                    sampled_batch['instance_ids'], selected_np
                )
                baseline_cost = np.asarray(
                    [mst_costs[value] for value in sampled_batch['instance_ids']]
                )
                reward = np.clip(
                    (baseline_cost - predicted_cost) / baseline_cost,
                    -2.0,
                    1.0,
                )
                reward_tensor = torch.as_tensor(reward, device=device, dtype=log_probability.dtype)
                reward_matrix = reward_tensor.reshape(len(record_batch), args.samples_per_instance)
                advantage = reward_matrix - reward_matrix.mean(dim=1, keepdim=True)
                advantage = advantage.reshape(-1)
                loss = -(advantage.detach() * log_probability).mean()
                loss = loss - float(args.entropy_weight) * entropy.mean()
                mean_reward = float(reward.mean())
                mean_entropy = float(entropy.mean().detach().cpu())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            rewards.append(mean_reward)
            entropies.append(mean_entropy)

        validation, _ = evaluate_policy(
            model,
            validation_records,
            evaluator,
            mst_costs,
            teacher_assignments,
            batch_size=args.batch_size,
            device=device,
        )
        epoch_record = {
            'epoch': epoch,
            'train_loss': float(np.mean(losses)),
            'train_mean_reward': float(np.mean(rewards)),
            'train_mean_entropy': float(np.mean(entropies)),
            'validation': validation,
        }
        history.append(epoch_record)
        validation_cost = validation['mean_predicted_cost']
        print(
            f'[E2 训练] {args.method} epoch={epoch}/{args.epochs} '
            f'loss={epoch_record["train_loss"]:.6f} '
            f'val_cost={validation_cost:.6f} '
            f'val_improvement={validation["mean_relative_improvement_vs_mst"]:.3%}',
            flush=True,
        )
        if validation_cost < best_validation - 1e-7:
            best_validation = validation_cost
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= int(args.patience):
                break

    model.load_state_dict(best_state)
    final_validation, validation_assignments = evaluate_policy(
        model,
        validation_records,
        evaluator,
        mst_costs,
        teacher_assignments,
        batch_size=args.batch_size,
        device=device,
    )
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.output_dir) / 'policy.pt'
    torch.save(
        {
            'method': args.method,
            'method_spec': spec.to_dict(),
            'model_config': {'hidden_dim': int(args.hidden_dim)},
            'training_config': training_config,
            'state_dict': {key: value.cpu() for key, value in best_state.items()},
            'seed': int(args.seed),
        },
        checkpoint_path,
    )
    prediction_root = Path(args.output_dir) / 'validation_predictions'
    for instance_id, assignment in validation_assignments.items():
        prediction = PartitionPrediction(
            method=args.method,
            instance_id=instance_id,
            assignment=[int(value) for value in assignment],
            seed=args.seed,
            metadata={
                'stage': 'E2-target-training',
                'adaptation_level': spec.adaptation_level,
                'training_mode': spec.training_mode,
                'objective': 'frozen_structured_residual_surrogate',
            },
        )
        prediction.validate(instances[instance_id])
        prediction.save(prediction_root / instance_id / 'prediction.json')

    report = {
        'schema_version': 1,
        'status': 'complete',
        'stage': 'E2-target-training',
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'method': args.method,
        'method_spec': spec.to_dict(),
        'seed': int(args.seed),
        'training_config': training_config,
        'dataset_dir': str(Path(args.dataset_dir)),
        'feature_cache_dir': str(Path(args.feature_cache_dir)),
        'teacher_dir': str(Path(args.teacher_dir)),
        'parameter_count': int(sum(parameter.numel() for parameter in model.parameters())),
        'train_instance_count': len(train_records),
        'validation_instance_count': len(validation_records),
        'epochs_completed': len(history),
        'best_validation_predicted_cost': float(best_validation),
        'final_validation': final_validation,
        'surrogate_metadata': evaluator.checkpoint_metadata,
        'surrogate_group_cache_size': len(evaluator.group_cost_cache),
        'elapsed_seconds': time.perf_counter() - started,
        'checkpoint': str(checkpoint_path),
        'history': history,
    }
    _write_json(report_path, report)
    return report


def main() -> None:
    """解析参数并完成一个 E2 方法的目标场景训练。"""

    args = build_parser().parse_args()
    report = train_method(args)
    print(
        f'E2 方法完成：{report["method"]}，'
        f'验证代理改进={report["final_validation"]["mean_relative_improvement_vs_mst"]:.3%}',
        flush=True,
    )


if __name__ == '__main__':
    main()
