"""七篇论文方法在 MA-FSTSP 场景中的成本代理适配器。

本模块只负责共享数据上的成本学习，不负责最终方案判定。所有方法输出的候选
仍需交给原始 Phase 2+3 求解器复核，以最终配送成本作为唯一评价目标。
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import torch
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from src.phase23_cost_surrogate import (
    GraphAttentionBlock,
    GraphCostRegressor,
    GroupGraph,
    GroupGraphDataset,
    collate_group_graphs,
    predict_group_costs,
)


class GroupCostPredictor(Protocol):
    """统一不同论文代理模型的组成本预测接口。"""

    def predict(self, samples: Sequence[GroupGraph]) -> np.ndarray:
        """输入仓库客户组图，输出与输入顺序一致的真实尺度成本。"""


def group_summary_features(sample: GroupGraph) -> np.ndarray:
    """把变长客户组图转换为固定长度统计特征。

    输入：一个包含仓库、客户、节点特征和有向边特征的组图。
    输出：可供 Lasso 与 Kriging 使用的一维浮点特征。
    逻辑：分别汇总客户节点特征和非对角边特征，同时保留组规模与成本尺度；
    不使用真实标签，因而同一函数可以安全用于搜索阶段的新分区。
    """

    node = np.asarray(sample.node_features, dtype=np.float64)
    edge = np.asarray(sample.edge_features, dtype=np.float64)
    customers = node[1:] if len(node) > 1 else node[:1]

    node_stats = []
    for reducer in (np.mean, np.std, np.min, np.max, np.sum):
        node_stats.extend(np.asarray(reducer(customers, axis=0), dtype=float).tolist())

    edge_mask = ~np.eye(len(edge), dtype=bool)
    edge_values = edge[edge_mask]
    if len(edge_values) == 0:
        edge_values = np.zeros((1, edge.shape[-1]), dtype=float)
    edge_stats = []
    for reducer in (np.mean, np.std, np.min, np.max):
        edge_stats.extend(np.asarray(reducer(edge_values, axis=0), dtype=float).tolist())

    return np.asarray([
        math.log1p(max(len(node) - 1, 0)),
        math.log1p(float(sample.cost_scale)),
        *node_stats,
        *edge_stats,
    ], dtype=np.float64)


class SparseLinearCostPredictor:
    """“Learn to formulate”风格的稀疏线性成本代理。

    输入：历史仓库客户组图及其 Phase 2+3 标签。
    输出：经 Lasso 选择后的非负组成本预测。
    逻辑：固定维统计特征先标准化，再用交叉验证选择稀疏正则强度；这种形式
    便于嵌入优化，但会丢失细粒度客户交互和道路方向组合信息。
    """

    def __init__(self, seed: int = 261124):
        self.seed = seed
        self.model = make_pipeline(
            StandardScaler(),
            LassoCV(
                alphas=np.logspace(-3, 0, 24),
                cv=5,
                max_iter=50000,
                tol=1e-3,
                random_state=seed,
            ),
        )

    def fit(self, samples: Sequence[GroupGraph]) -> "SparseLinearCostPredictor":
        """使用真实组成本拟合稀疏线性模型，并返回自身。"""

        features = np.stack([group_summary_features(sample) for sample in samples])
        targets = np.asarray([sample.target_cost for sample in samples], dtype=float)
        self.model.fit(features, targets)
        return self

    def predict(self, samples: Sequence[GroupGraph]) -> np.ndarray:
        """预测真实尺度组成本；空输入返回空数组，负预测截断为零。"""

        if not samples:
            return np.empty(0, dtype=float)
        features = np.stack([group_summary_features(sample) for sample in samples])
        return np.maximum(np.asarray(self.model.predict(features), dtype=float), 0.0)

    def diagnostics(self) -> dict:
        """返回 Lasso 非零系数数量和正则强度，辅助解释欠拟合缺陷。"""

        lasso = self.model[-1]
        return {
            'selected_alpha': float(lasso.alpha_),
            'nonzero_coefficients': int(np.count_nonzero(np.abs(lasso.coef_) > 1e-10)),
            'total_coefficients': int(len(lasso.coef_)),
        }


class KrigingCostPredictor:
    """SABLEA 风格的 Kriging 成本代理及预测不确定性接口。"""

    def __init__(self, seed: int = 261124):
        self.seed = seed
        self.feature_scaler = StandardScaler()
        # Matern 核比严格高斯核更能容忍离散分区造成的不光滑成本变化。
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=1.5)
            + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e0))
        )
        self.model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=0,
            random_state=seed,
        )
        self.samples: list[GroupGraph] = []

    def fit(self, samples: Sequence[GroupGraph]) -> "KrigingCostPredictor":
        """拟合 Kriging 模型并保存训练档案，供主动回灌时重新建模。"""

        self.samples = list(samples)
        features = np.stack([group_summary_features(sample) for sample in self.samples])
        targets = np.asarray([sample.target_cost for sample in self.samples], dtype=float)
        scaled = self.feature_scaler.fit_transform(features)
        self.model.fit(scaled, targets)
        return self

    def update(self, new_samples: Sequence[GroupGraph]) -> "KrigingCostPredictor":
        """把真实复核产生的新组标签加入档案后重新拟合模型。"""

        return self.fit([*self.samples, *new_samples])

    def predict_with_std(self, samples: Sequence[GroupGraph]) -> tuple[np.ndarray, np.ndarray]:
        """输出组成本预测均值与标准差，用于成本—不确定性联合选择。"""

        if not samples:
            empty = np.empty(0, dtype=float)
            return empty, empty
        features = np.stack([group_summary_features(sample) for sample in samples])
        scaled = self.feature_scaler.transform(features)
        mean, std = self.model.predict(scaled, return_std=True)
        return np.maximum(np.asarray(mean, dtype=float), 0.0), np.maximum(std, 0.0)

    def predict(self, samples: Sequence[GroupGraph]) -> np.ndarray:
        """只返回 Kriging 成本均值，供普通回归评价使用。"""

        return self.predict_with_std(samples)[0]

    def diagnostics(self) -> dict:
        """返回训练档案规模和拟合后的核表达式。"""

        return {
            'archive_size': len(self.samples),
            'kernel': str(self.model.kernel_),
        }


class DeepSetsCostRegressor(nn.Module):
    """NEO-LRP 风格的 DeepSets 仓库组成本模型。"""

    def __init__(self, node_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.phi = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

    def forward(self, node_features, edge_features, node_mask):
        """对客户节点做置换不变汇总并预测归一化组成本。"""

        del edge_features
        hidden = self.phi(node_features) * node_mask.unsqueeze(-1)
        counts = node_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        mean_pool = hidden.sum(dim=1) / counts
        max_pool = hidden.masked_fill(~node_mask.unsqueeze(-1), -1e9).max(dim=1).values
        size_feature = torch.log1p(counts) / math.log(151.0)
        return self.rho(torch.cat([mean_pool, max_pool, size_feature], dim=-1)).squeeze(-1)


class DistrictingGCNCostRegressor(nn.Module):
    """Districting-Routing 风格的无向空间 GCN 成本模型。

    该适配器故意使用对称空间邻接来保持地区划分方法的核心归纳偏置。它能够
    表达紧凑区域，却可能忽略 Manhattan 单行道方向和无人机协同造成的非局部效应。
    """

    def __init__(self, node_dim: int = 8, hidden_dim: int = 64, layers: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layers = layers
        self.encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU())
        self.updates = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(layers))
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )

    def forward(self, node_features, edge_features, node_mask):
        """以对称卡车距离构造空间权重，执行多层邻域聚合。"""

        hidden = self.encoder(node_features) * node_mask.unsqueeze(-1)
        symmetric_distance = 0.5 * (edge_features[:, :, :, 0] + edge_features[:, :, :, 1])
        valid_edges = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
        weights = torch.exp(-4.0 * symmetric_distance) * valid_edges
        identity = torch.eye(weights.shape[1], device=weights.device).unsqueeze(0)
        weights = weights + identity * node_mask.unsqueeze(1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        for update, norm in zip(self.updates, self.norms):
            neighbors = torch.bmm(weights, hidden)
            hidden = norm(hidden + update(torch.cat([hidden, neighbors], dim=-1)))
            hidden = hidden * node_mask.unsqueeze(-1)

        counts = node_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        mean_pool = hidden.sum(dim=1) / counts
        depot_hidden = hidden[:, 0, :]
        size_feature = torch.log1p(counts) / math.log(151.0)
        return self.readout(torch.cat([depot_hidden, mean_pool, size_feature], dim=-1)).squeeze(-1)


class DelegationCostRegressor(nn.Module):
    """Learning to Delegate 风格的绝对仓库组成本预测器。

    输入：仓库组节点特征、有向边特征和有效节点掩码。
    输出：每个仓库组一个非负归一化成本。
    逻辑：以仓库表示作为委派查询，结合仓库到客户及客户返回仓库的有向边特征，
    对客户贡献执行注意力汇总，再通过绝对成本回归头完成用户确认的成本预测适配。
    """

    def __init__(
        self,
        node_dim: int = 8,
        edge_dim: int = 4,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.depot_edge_encoder = nn.Sequential(
            nn.Linear(edge_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

    def forward(self, node_features, edge_features, node_mask):
        """按仓库条件注意力汇总客户，并输出归一化绝对成本。"""

        hidden = self.node_encoder(node_features)
        depot_edges = torch.cat(
            [edge_features[:, 0, :, :], edge_features[:, :, 0, :]],
            dim=-1,
        )
        hidden = (hidden + self.depot_edge_encoder(depot_edges)) * node_mask.unsqueeze(-1)
        depot_hidden = hidden[:, 0, :]
        scores = torch.sum(
            self.query(depot_hidden).unsqueeze(1) * self.key(hidden),
            dim=-1,
        ) / math.sqrt(self.hidden_dim)
        scores = scores.masked_fill(~node_mask, -1e9)
        attention = torch.softmax(scores, dim=-1)
        delegated_pool = torch.sum(attention.unsqueeze(-1) * self.value(hidden), dim=1)
        masked_hidden = hidden.masked_fill(~node_mask.unsqueeze(-1), -1e9)
        max_pool = masked_hidden.max(dim=1).values
        counts = node_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        size_feature = torch.log1p(counts) / math.log(151.0)
        representation = torch.cat(
            [depot_hidden, delegated_pool, max_pool, size_feature],
            dim=-1,
        )
        return self.readout(representation).squeeze(-1)


class TorchCostPredictor:
    """把统一前向签名的 PyTorch 模型包装为组成本预测器。"""

    def __init__(self, model: nn.Module, batch_size: int = 64, device: str = 'cpu'):
        self.model = model
        self.batch_size = batch_size
        self.device = device

    def predict(self, samples: Sequence[GroupGraph]) -> np.ndarray:
        """批量推理并把归一化输出还原成真实成本。"""

        return predict_group_costs(
            self.model,
            samples,
            batch_size=self.batch_size,
            device=self.device,
        )


def _move_batch(batch: dict, device: torch.device) -> dict:
    """把批次张量移动到训练设备，同时保留样本元数据。"""

    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def train_torch_cost_model(
    model: nn.Module,
    train_samples: Sequence[GroupGraph],
    validation_samples: Sequence[GroupGraph],
    *,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    max_epochs: int = 120,
    patience: int = 20,
    seed: int = 261124,
    device: str = 'cpu',
) -> tuple[nn.Module, dict]:
    """用相同点预测协议训练 NEO-LRP 与 Districting-Routing 模型。

    输入：待训练模型、实例隔离的训练/验证组图以及优化参数。
    输出：恢复到最佳验证轮次的模型和训练摘要。
    逻辑：所有模型都优化归一化成本 Smooth-L1，避免因组规模差异让大组支配训练。
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_device = torch.device(device)
    model = model.to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.SmoothL1Loss()
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        GroupGraphDataset(train_samples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_group_graphs,
        generator=generator,
    )
    validation_loader = DataLoader(
        GroupGraphDataset(validation_samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_group_graphs,
    )

    best_state = copy.deepcopy(model.state_dict())
    best_validation = float('inf')
    stale_epochs = 0
    history = []
    for epoch in range(max_epochs):
        model.train()
        train_total = 0.0
        train_count = 0
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, torch_device)
            optimizer.zero_grad()
            prediction = model(batch['node_features'], batch['edge_features'], batch['node_mask'])
            loss = loss_function(prediction, batch['targets'])
            loss.backward()
            optimizer.step()
            train_total += float(loss.item()) * len(prediction)
            train_count += len(prediction)

        model.eval()
        validation_total = 0.0
        validation_count = 0
        with torch.no_grad():
            for raw_batch in validation_loader:
                batch = _move_batch(raw_batch, torch_device)
                prediction = model(batch['node_features'], batch['edge_features'], batch['node_mask'])
                loss = loss_function(prediction, batch['targets'])
                validation_total += float(loss.item()) * len(prediction)
                validation_count += len(prediction)
        train_loss = train_total / max(train_count, 1)
        validation_loss = validation_total / max(validation_count, 1)
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'validation_loss': validation_loss,
        })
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
        'epochs_completed': len(history),
        'best_validation_loss': best_validation,
        'history': history,
        'train_sample_count': len(train_samples),
        'validation_sample_count': len(validation_samples),
        'seed': seed,
    }


def train_pairwise_ranking_model(
    train_samples: Sequence[GroupGraph],
    validation_samples: Sequence[GroupGraph],
    *,
    hidden_dim: int = 64,
    message_layers: int = 2,
    learning_rate: float = 5e-4,
    max_epochs: int = 100,
    patience: int = 18,
    regression_weight: float = 0.15,
    seed: int = 261124,
    device: str = 'cpu',
) -> tuple[GraphCostRegressor, dict]:
    """训练 Decision-Focused LTR 风格的实例内成对排序模型。

    输入：按完整实例隔离的仓库组样本。
    输出：兼具排序和弱成本校准的图模型及训练摘要。
    逻辑：同一实例内所有成本不同的仓库组形成成对偏序；主损失要求低真实成本
    组获得更低预测，少量 Smooth-L1 用于保持不同分区间求和所需的数值尺度。
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_device = torch.device(device)
    model = GraphCostRegressor(hidden_dim=hidden_dim, message_layers=message_layers).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    point_loss = nn.SmoothL1Loss()

    def by_instance(samples: Sequence[GroupGraph]) -> list[list[GroupGraph]]:
        grouped: dict[str, list[GroupGraph]] = {}
        for sample in samples:
            grouped.setdefault(sample.instance_id, []).append(sample)
        return list(grouped.values())

    train_groups = by_instance(train_samples)
    validation_groups = by_instance(validation_samples)
    best_state = copy.deepcopy(model.state_dict())
    best_validation = float('inf')
    stale_epochs = 0
    history = []

    def instance_loss(samples: Sequence[GroupGraph]) -> torch.Tensor:
        batch = _move_batch(collate_group_graphs(samples), torch_device)
        normalized = model(batch['node_features'], batch['edge_features'], batch['node_mask'])
        predicted = normalized * batch['scales']
        actual = batch['targets'] * batch['scales']
        difference = predicted[:, None] - predicted[None, :]
        actual_difference = actual[:, None] - actual[None, :]
        pair_mask = torch.triu(torch.ones_like(difference, dtype=torch.bool), diagonal=1)
        pair_mask &= actual_difference.abs() > 1e-7
        if pair_mask.any():
            # 实际差为正时要求预测差也为正；Softplus 是平滑成对排序损失。
            direction = torch.sign(actual_difference[pair_mask])
            scale = actual.std().clamp(min=1e-3).detach()
            ranking = torch.nn.functional.softplus(
                -direction * difference[pair_mask] / scale
            ).mean()
        else:
            ranking = predicted.sum() * 0.0
        calibration = point_loss(normalized, batch['targets'])
        return ranking + regression_weight * calibration

    rng = random.Random(seed)
    for epoch in range(max_epochs):
        model.train()
        order = list(range(len(train_groups)))
        rng.shuffle(order)
        train_losses = []
        for index in order:
            optimizer.zero_grad()
            loss = instance_loss(train_groups[index])
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            validation_losses = [float(instance_loss(group).item()) for group in validation_groups]
        train_loss = float(np.mean(train_losses))
        validation_loss = float(np.mean(validation_losses))
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'validation_loss': validation_loss,
        })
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
        'epochs_completed': len(history),
        'best_validation_loss': best_validation,
        'history': history,
        'train_instance_count': len(train_groups),
        'validation_instance_count': len(validation_groups),
        'regression_weight': regression_weight,
        'seed': seed,
    }


def predictor_regression_metrics(
    predictor: GroupCostPredictor,
    samples: Sequence[GroupGraph],
) -> dict:
    """用统一口径计算任意代理的测试回归与实例内排序指标。"""

    from scipy.stats import spearmanr

    predicted = np.asarray(predictor.predict(samples), dtype=float)
    actual = np.asarray([sample.target_cost for sample in samples], dtype=float)
    errors = predicted - actual
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    by_instance: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        by_instance.setdefault(sample.instance_id, []).append(index)
    within = []
    for indices in by_instance.values():
        if len(indices) < 2:
            continue
        truth = actual[indices]
        estimate = predicted[indices]
        if np.ptp(truth) <= 0.0 or np.ptp(estimate) <= 0.0:
            continue
        value = float(spearmanr(truth, estimate).statistic)
        if np.isfinite(value):
            within.append(value)
    global_spearman = 0.0
    if len(actual) > 1 and np.ptp(actual) > 0.0 and np.ptp(predicted) > 0.0:
        global_spearman = float(spearmanr(actual, predicted).statistic)
    return {
        'sample_count': len(samples),
        'mae': float(np.mean(np.abs(errors))),
        'mape_percent': float(np.mean(np.abs(errors) / np.maximum(np.abs(actual), 1e-9)) * 100.0),
        'r2': 1.0 - float(np.sum(errors ** 2)) / denominator if denominator > 0 else 0.0,
        'spearman': global_spearman,
        'within_instance_spearman': float(np.mean(within)) if within else 0.0,
    }


@dataclass
class TrainedSurrogate:
    """保存方法名、统一预测器、训练摘要和方法特有诊断。"""

    method: str
    predictor: GroupCostPredictor
    training: dict
    diagnostics: dict

