"""结构—尺度—分解对齐成本代理及其实例级训练协议。"""

from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.phase23_cost_surrogate import GroupGraph, collate_group_graphs


class DirectedRelationBlock(nn.Module):
    """执行一次轻量有向边注意力传播。

    输入：节点隐向量、卡车/无人机边特征、节点掩码。
    输出：保持节点形状不变的更新隐向量。
    逻辑：有向边同时修正注意力分数和消息内容；可限制为只经过仓库的消息，
    供“去掉客户间传播”的结构消融使用。
    """

    def __init__(self, hidden_dim: int, edge_dim: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_score = nn.Linear(edge_dim, 1, bias=False)
        self.edge_value = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        hidden: torch.Tensor,
        edge_features: torch.Tensor,
        node_mask: torch.Tensor,
        *,
        customer_messages: bool = True,
    ) -> torch.Tensor:
        """根据有向关系聚合消息；输入批量图张量，输出更新后的有效节点表示。"""

        query = self.query(hidden).unsqueeze(2)
        key = self.key(hidden).unsqueeze(1)
        scores = torch.sum(query * key, dim=-1) / math.sqrt(self.hidden_dim)
        scores = scores + self.edge_score(edge_features).squeeze(-1)

        valid_pairs = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
        if not customer_messages:
            node_count = hidden.shape[1]
            depot = torch.zeros(node_count, dtype=torch.bool, device=hidden.device)
            depot[0] = True
            depot_pairs = depot.unsqueeze(1) | depot.unsqueeze(0)
            identity = torch.eye(node_count, dtype=torch.bool, device=hidden.device)
            valid_pairs = valid_pairs & (depot_pairs | identity)
        scores = scores.masked_fill(~valid_pairs, -1e9)
        attention = torch.softmax(scores, dim=-1)

        node_values = self.value(hidden).unsqueeze(1)
        messages = node_values + self.edge_value(edge_features)
        aggregated = torch.sum(attention.unsqueeze(-1) * messages, dim=2)
        updated = self.norm(hidden + self.update(torch.cat([hidden, aggregated], dim=-1)))
        return updated * node_mask.unsqueeze(-1)


class AlignedCostRegressor(nn.Module):
    """结构—尺度对齐的仓库组成本回归器。

    输入：节点特征、有向边特征和有效节点掩码。
    输出：按 `cost_scale` 归一化的非负仓库组成本。
    逻辑：先进行可消融的关系传播，再以仓库为查询聚合客户；广延模式显式加入
    客户贡献和与隐向量和，使输出能够学习随客户规模变化的成本形成机制。
    """

    def __init__(
        self,
        *,
        node_dim: int = 8,
        edge_dim: int = 4,
        hidden_dim: int = 64,
        relation_layers: int = 2,
        relation_mode: str = 'directed',
        customer_messages: bool = True,
        extensive_pooling: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.relation_mode = relation_mode
        self.customer_messages = customer_messages
        self.extensive_pooling = extensive_pooling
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

        if extensive_pooling:
            # 单客户贡献门用于形成可随客户数累积的广延统计量。
            self.contribution_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2 + 1, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
                nn.Softplus(),
            )
            readout_dim = hidden_dim * 5 + 2
        else:
            self.contribution_gate = None
            readout_dim = hidden_dim * 4 + 1
        self.readout = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

    def _relation_features(self, edge_features: torch.Tensor) -> torch.Tensor:
        """应用关系消融；输入原边特征，输出保持四通道形状的关系张量。"""

        if self.relation_mode == 'directed':
            return edge_features
        if self.relation_mode == 'symmetric':
            symmetric = 0.5 * (edge_features[..., 0] + edge_features[..., 1])
            return torch.stack(
                [symmetric, symmetric, edge_features[..., 2], torch.zeros_like(symmetric)],
                dim=-1,
            )
        if self.relation_mode == 'no_drone':
            output = edge_features.clone()
            output[..., 2] = 0.0
            return output
        raise ValueError(f'未知关系模式：{self.relation_mode}')

    def forward(self, node_features, edge_features, node_mask):
        """预测归一化成本；输入补齐图批次，输出每个仓库组一个非负标量。"""

        relations = self._relation_features(edge_features)
        hidden = self.node_encoder(node_features) * node_mask.unsqueeze(-1)
        for block in self.blocks:
            hidden = block(
                hidden,
                relations,
                node_mask,
                customer_messages=self.customer_messages,
            )

        counts = node_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        customer_counts = (counts - 1.0).clamp(min=1.0)
        depot_hidden = hidden[:, 0, :]
        mean_pool = hidden.sum(dim=1) / counts
        max_pool = hidden.masked_fill(~node_mask.unsqueeze(-1), -1e9).max(dim=1).values
        size_feature = torch.log1p(counts) / math.log(151.0)

        attention_scores = torch.sum(
            self.depot_query(depot_hidden).unsqueeze(1) * self.customer_key(hidden),
            dim=-1,
        ) / math.sqrt(self.hidden_dim)
        customer_mask = node_mask.clone()
        customer_mask[:, 0] = False
        # 单客户组至少有一个客户；仓库位不参与客户条件池化。
        attention_scores = attention_scores.masked_fill(~customer_mask, -1e9)
        attention = torch.softmax(attention_scores, dim=-1)
        attention_pool = torch.sum(
            attention.unsqueeze(-1) * self.customer_value(hidden), dim=1
        )

        if not self.extensive_pooling:
            representation = torch.cat(
                [depot_hidden, mean_pool, max_pool, attention_pool, size_feature],
                dim=-1,
            )
            return self.readout(representation).squeeze(-1)

        depot_context = depot_hidden.unsqueeze(1).expand_as(hidden)
        node_size = size_feature.unsqueeze(1).expand(-1, hidden.shape[1], -1)
        contributions = self.contribution_gate(
            torch.cat([hidden, depot_context, node_size], dim=-1)
        ).squeeze(-1)
        contributions = contributions * customer_mask
        contribution_sum = contributions.sum(dim=1, keepdim=True) / torch.sqrt(customer_counts)
        scaled_sum_pool = (
            (hidden * customer_mask.unsqueeze(-1)).sum(dim=1)
            / torch.sqrt(customer_counts)
        )
        representation = torch.cat(
            [
                depot_hidden,
                mean_pool,
                max_pool,
                attention_pool,
                scaled_sum_pool,
                size_feature,
                contribution_sum,
            ],
            dim=-1,
        )
        return self.readout(representation).squeeze(-1)


def parameter_count(model: nn.Module) -> int:
    """统计可训练参数；输入模型，输出参数总数。"""

    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def build_instance_batches(
    samples: Sequence[GroupGraph],
    *,
    instances_per_batch: int,
    rng: random.Random | None = None,
) -> list[list[GroupGraph]]:
    """按完整实例构造批次；输入组样本，输出不拆分实例的批次列表。"""

    by_instance: dict[str, list[GroupGraph]] = defaultdict(list)
    for sample in samples:
        by_instance[sample.instance_id].append(sample)
    instance_ids = sorted(by_instance)
    if rng is not None:
        rng.shuffle(instance_ids)
    batches = []
    for start in range(0, len(instance_ids), instances_per_batch):
        selected = instance_ids[start:start + instances_per_batch]
        batches.append([
            sample
            for instance_id in selected
            for sample in by_instance[instance_id]
        ])
    return batches


def _move_batch(batch: Mapping, device: torch.device) -> dict:
    """移动批次张量；输入 collate 结果和设备，输出保留样本元数据的新字典。"""

    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def compute_aligned_loss(
    normalized_prediction: torch.Tensor,
    batch: Mapping,
    *,
    reliability_weights: Mapping[tuple[str, int], float] | None = None,
    sum_loss_weight: float = 0.0,
    ranking_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算组级、分区和与弱排序联合损失。

    输入：归一化预测、完整实例批次、可选标签权重和两项辅助损失系数。
    输出：总损失及分项张量。
    逻辑：组损失使用归一化 Smooth-L1；分区项在真实成本尺度求和后计算相对误差；
    排序项只比较同一实例内真实成本不同的仓库组。
    """

    group_errors = torch.nn.functional.smooth_l1_loss(
        normalized_prediction,
        batch['targets'],
        reduction='none',
    )
    samples = batch['samples']
    if reliability_weights:
        weights = torch.as_tensor(
            [
                reliability_weights.get((sample.instance_id, sample.depot_index), 1.0)
                for sample in samples
            ],
            dtype=group_errors.dtype,
            device=group_errors.device,
        )
        group_loss = torch.sum(group_errors * weights) / weights.sum().clamp(min=1e-9)
    else:
        group_loss = group_errors.mean()

    predicted_cost = normalized_prediction * batch['scales']
    actual_cost = batch['targets'] * batch['scales']
    by_instance: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        by_instance[sample.instance_id].append(index)

    sum_terms = []
    ranking_terms = []
    for indices in by_instance.values():
        index_tensor = torch.as_tensor(indices, device=predicted_cost.device)
        predicted = predicted_cost[index_tensor]
        actual = actual_cost[index_tensor]
        relative_sum_error = (predicted.sum() - actual.sum()) / actual.sum().clamp(min=1e-9)
        sum_terms.append(
            torch.nn.functional.smooth_l1_loss(
                relative_sum_error,
                torch.zeros_like(relative_sum_error),
            )
        )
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
        if ranking_terms
        else normalized_prediction.sum() * 0.0
    )
    total = (
        group_loss
        + float(sum_loss_weight) * sum_loss
        + float(ranking_loss_weight) * ranking_loss
    )
    return total, {
        'group_loss': group_loss,
        'sum_loss': sum_loss,
        'ranking_loss': ranking_loss,
    }


def train_aligned_cost_model(
    model: nn.Module,
    train_samples: Sequence[GroupGraph],
    validation_samples: Sequence[GroupGraph],
    *,
    reliability_weights: Mapping[tuple[str, int], float] | None = None,
    sum_loss_weight: float = 0.0,
    ranking_loss_weight: float = 0.0,
    instances_per_batch: int = 8,
    learning_rate: float = 1e-3,
    max_epochs: int = 120,
    patience: int = 18,
    seed: int = 261128,
    device: str = 'cpu',
) -> tuple[nn.Module, dict]:
    """按完整实例训练对齐模型；输入模型、数据与损失配置，输出最佳模型和训练摘要。"""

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
        train_parts = defaultdict(float)
        train_count = 0
        train_batches = build_instance_batches(
            train_samples,
            instances_per_batch=instances_per_batch,
            rng=rng,
        )
        for samples in train_batches:
            batch = _move_batch(collate_group_graphs(samples), torch_device)
            optimizer.zero_grad()
            prediction = model(
                batch['node_features'], batch['edge_features'], batch['node_mask']
            )
            loss, parts = compute_aligned_loss(
                prediction,
                batch,
                reliability_weights=reliability_weights,
                sum_loss_weight=sum_loss_weight,
                ranking_loss_weight=ranking_loss_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            batch_size = len(samples)
            train_parts['total_loss'] += float(loss.item()) * batch_size
            for name, value in parts.items():
                train_parts[name] += float(value.item()) * batch_size
            train_count += batch_size

        model.eval()
        validation_parts = defaultdict(float)
        validation_count = 0
        with torch.no_grad():
            for samples in validation_batches:
                batch = _move_batch(collate_group_graphs(samples), torch_device)
                prediction = model(
                    batch['node_features'], batch['edge_features'], batch['node_mask']
                )
                loss, parts = compute_aligned_loss(
                    prediction,
                    batch,
                    sum_loss_weight=sum_loss_weight,
                    ranking_loss_weight=ranking_loss_weight,
                )
                batch_size = len(samples)
                validation_parts['total_loss'] += float(loss.item()) * batch_size
                for name, value in parts.items():
                    validation_parts[name] += float(value.item()) * batch_size
                validation_count += batch_size

        train_summary = {
            name: value / max(train_count, 1) for name, value in train_parts.items()
        }
        validation_summary = {
            name: value / max(validation_count, 1)
            for name, value in validation_parts.items()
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
        'seed': seed,
        'epochs_completed': len(history),
        'best_validation_loss': best_validation,
        'parameter_count': parameter_count(model),
        'sum_loss_weight': float(sum_loss_weight),
        'ranking_loss_weight': float(ranking_loss_weight),
        'reliability_weighting': reliability_weights is not None,
        'train_sample_count': len(train_samples),
        'validation_sample_count': len(validation_samples),
        'history': history,
    }


def paired_cluster_bootstrap(
    first_rows: Sequence[Mapping],
    second_rows: Sequence[Mapping],
    *,
    repetitions: int = 2000,
    seed: int = 261128,
) -> dict:
    """按实例进行配对 bootstrap；输入两模型同一批预测，输出 MAE 差置信区间。

    逻辑：先在每个实例内计算平均绝对误差，再对实例身份有放回抽样；负差表示
    第一个模型优于第二个模型，同一实例的多个仓库组不会被拆开抽样。
    """

    def instance_errors(rows: Sequence[Mapping]) -> dict[str, float]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            cluster_id = str(row.get('source_instance_id', row['instance_id']))
            grouped[cluster_id].append(
                abs(float(row['predicted_cost']) - float(row['actual_cost']))
            )
        return {
            instance_id: float(np.mean(values))
            for instance_id, values in grouped.items()
        }

    first = instance_errors(first_rows)
    second = instance_errors(second_rows)
    instance_ids = sorted(set(first) & set(second))
    differences = np.asarray(
        [first[instance_id] - second[instance_id] for instance_id in instance_ids],
        dtype=float,
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(differences),
        size=(int(repetitions), len(differences)),
    )
    bootstrap_means = differences[indices].mean(axis=1)
    return {
        'cluster_count': len(instance_ids),
        'repetitions': int(repetitions),
        'mean_mae_difference': float(np.mean(differences)),
        'ci95_lower': float(np.quantile(bootstrap_means, 0.025)),
        'ci95_upper': float(np.quantile(bootstrap_means, 0.975)),
        'probability_first_better': float(np.mean(bootstrap_means < 0.0)),
    }


def paired_multiseed_cluster_bootstrap(
    first_seed_rows: Sequence[Sequence[Mapping]],
    second_seed_rows: Sequence[Sequence[Mapping]],
    *,
    repetitions: int = 2000,
    seed: int = 261128,
) -> dict:
    """对多种子平均指标进行实例级配对 bootstrap。

    输入：两个模型按相同种子排列的逐样本预测、重复次数和随机种子。
    输出：与“先计算每种子 MAE、再对种子取均值”一致的差值置信区间。
    逻辑：每个实例内先计算每个种子的平均绝对误差差，再在种子维度平均；
    最后只对实例身份重采样，避免把模型集成误当成多种子均值。
    """

    def instance_errors(rows: Sequence[Mapping]) -> dict[str, float]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            cluster_id = str(row.get('source_instance_id', row['instance_id']))
            grouped[cluster_id].append(
                abs(float(row['predicted_cost']) - float(row['actual_cost']))
            )
        return {
            instance_id: float(np.mean(values))
            for instance_id, values in grouped.items()
        }

    first_by_seed = [instance_errors(rows) for rows in first_seed_rows]
    second_by_seed = [instance_errors(rows) for rows in second_seed_rows]
    common_ids = set(first_by_seed[0]) & set(second_by_seed[0])
    for errors in [*first_by_seed[1:], *second_by_seed[1:]]:
        common_ids &= set(errors)
    instance_ids = sorted(common_ids)
    differences = np.asarray([
        np.mean([
            first[instance_id] - second[instance_id]
            for first, second in zip(first_by_seed, second_by_seed)
        ])
        for instance_id in instance_ids
    ], dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(differences),
        size=(int(repetitions), len(differences)),
    )
    bootstrap_means = differences[indices].mean(axis=1)
    return {
        'cluster_count': len(instance_ids),
        'seed_count': len(first_seed_rows),
        'repetitions': int(repetitions),
        'mean_mae_difference': float(np.mean(differences)),
        'ci95_lower': float(np.quantile(bootstrap_means, 0.025)),
        'ci95_upper': float(np.quantile(bootstrap_means, 0.975)),
        'probability_first_better': float(np.mean(bootstrap_means < 0.0)),
    }
