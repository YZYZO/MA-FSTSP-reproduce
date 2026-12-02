"""道路感知、解析锚定和分区一致的残差成本代理。"""

from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.aligned_cost_surrogate import (
    DirectedRelationBlock,
    build_instance_batches,
    parameter_count,
)
from src.phase23_cost_surrogate import GroupGraph, collate_group_graphs


class ResidualAlignedCostRegressor(nn.Module):
    """预测解析成本锚点的对数修正量。

    输入：仓库组节点、边、掩码以及三个正解析锚点。
    输出：实际成本尺度上的正预测值。
    逻辑：有向关系传播保留道路和无人机结构，仓库条件聚合得到图表示，
    最后用有符号残差修正固定或可学习的解析锚点。
    """

    ANCHOR_MODES = ('cost_scale', 'nn_tour', 'mst', 'hybrid', 'learned')

    def __init__(
        self,
        *,
        node_dim: int = 8,
        edge_dim: int = 4,
        hidden_dim: int = 64,
        relation_layers: int = 2,
        anchor_mode: str = 'learned',
        customer_messages: bool = True,
    ):
        super().__init__()
        if anchor_mode not in self.ANCHOR_MODES:
            raise ValueError(f'未知解析锚点模式：{anchor_mode}')
        self.hidden_dim = int(hidden_dim)
        self.anchor_mode = anchor_mode
        self.customer_messages = bool(customer_messages)
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            DirectedRelationBlock(hidden_dim, edge_dim)
            for _ in range(relation_layers)
        )
        self.depot_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.customer_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.customer_value = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # 五种池化结果、组规模和三个锚点比值共同决定有符号对数残差。
        readout_dim = hidden_dim * 5 + 4
        self.residual_head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # learned 模式在对数空间做凸组合，避免锚点权重产生负成本。
        # 旧 cost_scale 往往明显大于真实路线成本，初值优先使用两种道路锚点。
        self.anchor_logits = nn.Parameter(torch.tensor([-6.0, 0.0, 0.0]))

    def _select_anchor(self, anchors: torch.Tensor) -> torch.Tensor:
        """选择正成本锚点；输入 `[B,3]` 锚点，输出 `[B]` 实际尺度成本。"""

        positive = anchors.clamp(min=1e-6)
        if self.anchor_mode == 'cost_scale':
            return positive[:, 0]
        if self.anchor_mode == 'nn_tour':
            return positive[:, 1]
        if self.anchor_mode == 'mst':
            return positive[:, 2]
        if self.anchor_mode == 'hybrid':
            return torch.sqrt(positive[:, 1] * positive[:, 2])
        weights = torch.softmax(self.anchor_logits, dim=0)
        return torch.exp(torch.sum(weights * torch.log(positive), dim=1))

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        node_mask: torch.Tensor,
        anchor_features: torch.Tensor,
    ) -> torch.Tensor:
        """预测实际仓库组成本；输入补齐图和锚点，输出每组一个正成本。"""

        hidden = self.node_encoder(node_features) * node_mask.unsqueeze(-1)
        for block in self.blocks:
            hidden = block(
                hidden,
                edge_features,
                node_mask,
                customer_messages=self.customer_messages,
            )

        counts = node_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        customer_counts = (counts - 1.0).clamp(min=1.0)
        depot_hidden = hidden[:, 0, :]
        mean_pool = hidden.sum(dim=1) / counts
        max_pool = hidden.masked_fill(~node_mask.unsqueeze(-1), -1e9).max(dim=1).values
        customer_mask = node_mask.clone()
        customer_mask[:, 0] = False

        attention_scores = torch.sum(
            self.depot_query(depot_hidden).unsqueeze(1) * self.customer_key(hidden),
            dim=-1,
        ) / math.sqrt(self.hidden_dim)
        attention_scores = attention_scores.masked_fill(~customer_mask, -1e9)
        attention = torch.softmax(attention_scores, dim=-1)
        attention_pool = torch.sum(
            attention.unsqueeze(-1) * self.customer_value(hidden), dim=1
        )
        scaled_sum_pool = (
            (hidden * customer_mask.unsqueeze(-1)).sum(dim=1)
            / torch.sqrt(customer_counts)
        )
        size_feature = torch.log1p(customer_counts) / math.log(151.0)

        # 锚点比值只提供尺度关系，绝对尺度由被选择的解析锚点承担。
        safe_anchors = anchor_features.clamp(min=1e-6)
        anchor_ratios = torch.log(safe_anchors / safe_anchors[:, :1])
        representation = torch.cat(
            [
                depot_hidden,
                mean_pool,
                max_pool,
                attention_pool,
                scaled_sum_pool,
                size_feature,
                anchor_ratios,
            ],
            dim=-1,
        )
        log_residual = self.residual_head(representation).squeeze(-1).clamp(-4.0, 4.0)
        return self._select_anchor(safe_anchors) * torch.exp(log_residual)


def compute_residual_loss(
    predicted_cost: torch.Tensor,
    batch: Mapping,
    *,
    sum_loss_weight: float = 0.5,
    ranking_loss_weight: float = 0.001,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算相对组误差、分区和误差与弱排序损失。

    输入：实际尺度预测、完整分区批次和辅助项权重。
    输出：总损失与各分项。
    逻辑：组级使用对数 Smooth-L1，分区级直接约束相对求和误差，
    排序只作为低权重辅助项，不替代绝对成本学习。
    """

    actual_cost = (batch['targets'] * batch['scales']).clamp(min=1e-6)
    predicted_cost = predicted_cost.clamp(min=1e-6)
    group_loss = torch.nn.functional.smooth_l1_loss(
        torch.log(predicted_cost),
        torch.log(actual_cost),
    )

    by_partition: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(batch['samples']):
        by_partition[sample.instance_id].append(index)

    sum_terms = []
    ranking_terms = []
    for indices in by_partition.values():
        index_tensor = torch.as_tensor(indices, device=predicted_cost.device)
        predicted = predicted_cost[index_tensor]
        actual = actual_cost[index_tensor]
        relative_sum_error = (predicted.sum() - actual.sum()) / actual.sum().clamp(min=1e-6)
        sum_terms.append(torch.nn.functional.smooth_l1_loss(
            relative_sum_error,
            torch.zeros_like(relative_sum_error),
        ))
        if len(indices) > 1:
            predicted_difference = predicted[:, None] - predicted[None, :]
            actual_difference = actual[:, None] - actual[None, :]
            pair_mask = torch.triu(
                torch.ones_like(actual_difference, dtype=torch.bool), diagonal=1
            )
            pair_mask &= actual_difference.abs() > 1e-7
            if pair_mask.any():
                direction = torch.sign(actual_difference[pair_mask])
                scale = actual.std().clamp(min=1e-3).detach()
                ranking_terms.append(torch.nn.functional.softplus(
                    -direction * predicted_difference[pair_mask] / scale
                ).mean())

    sum_loss = torch.stack(sum_terms).mean()
    ranking_loss = (
        torch.stack(ranking_terms).mean()
        if ranking_terms else predicted_cost.sum() * 0.0
    )
    total = (
        group_loss
        + float(sum_loss_weight) * sum_loss
        + float(ranking_loss_weight) * ranking_loss
    )
    return total, {
        'group_log_loss': group_loss,
        'partition_sum_loss': sum_loss,
        'ranking_loss': ranking_loss,
    }


def _move_batch(batch: Mapping, device: torch.device) -> dict:
    """移动批次到目标设备；输入批次和设备，输出保留元数据的新字典。"""

    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def train_residual_cost_model(
    model: ResidualAlignedCostRegressor,
    train_samples: Sequence[GroupGraph],
    validation_samples: Sequence[GroupGraph],
    *,
    sum_loss_weight: float = 0.5,
    ranking_loss_weight: float = 0.001,
    instances_per_batch: int = 8,
    learning_rate: float = 1e-3,
    max_epochs: int = 180,
    patience: int = 25,
    seed: int = 261202,
    device: str = 'cpu',
) -> tuple[ResidualAlignedCostRegressor, dict]:
    """按完整分区训练残差模型；输入数据和训练配置，输出最佳模型与历史。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_device = torch.device(device)
    model = model.to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = random.Random(seed)
    validation_batches = build_instance_batches(
        validation_samples,
        instances_per_batch=instances_per_batch,
    )

    best_state = copy.deepcopy(model.state_dict())
    best_validation = float('inf')
    stale_epochs = 0
    history = []
    for epoch in range(max_epochs):
        model.train()
        train_totals = defaultdict(float)
        train_count = 0
        for samples in build_instance_batches(
            train_samples,
            instances_per_batch=instances_per_batch,
            rng=rng,
        ):
            batch = _move_batch(collate_group_graphs(samples), torch_device)
            optimizer.zero_grad()
            prediction = model(
                batch['node_features'],
                batch['edge_features'],
                batch['node_mask'],
                batch['anchor_features'],
            )
            loss, parts = compute_residual_loss(
                prediction,
                batch,
                sum_loss_weight=sum_loss_weight,
                ranking_loss_weight=ranking_loss_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            batch_size = len(samples)
            train_totals['total_loss'] += float(loss.item()) * batch_size
            for name, value in parts.items():
                train_totals[name] += float(value.item()) * batch_size
            train_count += batch_size

        model.eval()
        validation_totals = defaultdict(float)
        validation_count = 0
        with torch.no_grad():
            for samples in validation_batches:
                batch = _move_batch(collate_group_graphs(samples), torch_device)
                prediction = model(
                    batch['node_features'],
                    batch['edge_features'],
                    batch['node_mask'],
                    batch['anchor_features'],
                )
                loss, parts = compute_residual_loss(
                    prediction,
                    batch,
                    sum_loss_weight=sum_loss_weight,
                    ranking_loss_weight=ranking_loss_weight,
                )
                batch_size = len(samples)
                validation_totals['total_loss'] += float(loss.item()) * batch_size
                for name, value in parts.items():
                    validation_totals[name] += float(value.item()) * batch_size
                validation_count += batch_size

        train_summary = {
            name: value / max(train_count, 1) for name, value in train_totals.items()
        }
        validation_summary = {
            name: value / max(validation_count, 1)
            for name, value in validation_totals.items()
        }
        history.append({
            'epoch': epoch + 1,
            'train': train_summary,
            'validation': validation_summary,
        })
        validation_loss = validation_summary['total_loss']
        if validation_loss < best_validation - 1e-7:
            best_validation = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.cpu().eval()
    return model, {
        'seed': int(seed),
        'epochs_completed': len(history),
        'best_validation_loss': float(best_validation),
        'parameter_count': parameter_count(model),
        'anchor_mode': model.anchor_mode,
        'sum_loss_weight': float(sum_loss_weight),
        'ranking_loss_weight': float(ranking_loss_weight),
        'train_sample_count': len(train_samples),
        'validation_sample_count': len(validation_samples),
        'history': history,
    }


def predict_residual_costs(
    model: ResidualAlignedCostRegressor,
    samples: Sequence[GroupGraph],
    *,
    batch_size: int = 16,
    device: str = 'cpu',
) -> np.ndarray:
    """批量预测实际成本；输入模型和样本，输出与样本顺序一致的 NumPy 数组。"""

    if not samples:
        return np.empty(0, dtype=float)
    torch_device = torch.device(device)
    model = model.to(torch_device).eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = _move_batch(
                collate_group_graphs(samples[start:start + batch_size]),
                torch_device,
            )
            output = model(
                batch['node_features'],
                batch['edge_features'],
                batch['node_mask'],
                batch['anchor_features'],
            )
            predictions.append(output.cpu().numpy())
    model.cpu()
    return np.concatenate(predictions).astype(float)
