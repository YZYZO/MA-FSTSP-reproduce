"""E2 目标场景训练共用的策略、特征与冻结成本代理接口。"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.phase1_partition_benchmark import PartitionInstance
from src.phase23_cost_surrogate import GroupGraph, collate_group_graphs
from src.residual_cost_surrogate import ResidualAlignedCostRegressor


@dataclass(frozen=True)
class E2MethodSpec:
    """
    描述一种论文方法在受控 E2 中保留的核心结构和训练范式。

    输入：方法标识、结构名称、训练方式和简短机制说明。
    输出：训练器和实验清单共享的不可变方法配置。
    逻辑：明确标记为受控结构适配，不把本实现冒充论文作者的官方微调代码。
    """

    key: str
    structure: str
    training_mode: str
    mechanism: str
    adaptation_level: str = 'controlled_structural_reimplementation'

    def to_dict(self) -> dict:
        """将方法配置转换为可直接写入 JSON 的字典。"""

        return asdict(self)


# 十种方法只在此处定义一次；模型、训练器和汇总报告共用同一语义。
E2_METHOD_SPECS: tuple[E2MethodSpec, ...] = (
    E2MethodSpec('deepmdv', 'autoregressive_assignment', 'reinforce', '序贯客户分配与动态仓库负载上下文'),
    E2MethodSpec('filmmed', 'film_conditioning', 'reinforce', '仓库条件生成 FiLM 缩放与平移参数'),
    E2MethodSpec('glop', 'global_heatmap', 'supervised', '非自回归全局客户—仓库热图'),
    E2MethodSpec('hlgp', 'hierarchical_refinement', 'reinforce', '粗分区后利用软簇上下文再次细化'),
    E2MethodSpec('md_mta', 'multi_task_attention', 'reinforce', '分配注意力与导航兼容性双任务融合'),
    E2MethodSpec('ncc', 'iterative_clustering', 'supervised', '仓库原型引导的迭代软聚类'),
    E2MethodSpec('dpn', 'decoupled_partition_navigation', 'reinforce', '分区头与导航代价头解耦后门控融合'),
    E2MethodSpec('udc', 'divide_conquer_reunion', 'reinforce', '客户局部邻域聚合后进行全局重组'),
    E2MethodSpec('parco', 'parallel_agent_competition', 'reinforce', '五个仓库智能体并行竞争客户'),
    E2MethodSpec('rrnco', 'directed_road_relation', 'reinforce', '显式编码道路正反向距离与非对称性'),
)
E2_METHOD_BY_KEY = {spec.key: spec for spec in E2_METHOD_SPECS}


@dataclass(frozen=True)
class E2FeatureRecord:
    """保存一个固定50客户实例的策略输入和代理辅助信息。"""

    instance_id: str
    pair_features: np.ndarray
    customer_features: np.ndarray
    depot_features: np.ndarray
    customer_relations: np.ndarray
    boundary_sizes: np.ndarray


def normalize_coordinates(coordinates: np.ndarray) -> np.ndarray:
    """
    按实例把坐标缩放到零至一。

    输入：形状为 `[仓库+客户,2]` 的坐标。
    输出：保持节点顺序的 float32 归一化坐标。
    逻辑：仅消除坐标尺度，不改变有向道路距离信息。
    """

    coordinates = np.asarray(coordinates, dtype=np.float32)
    lower = coordinates.min(axis=0, keepdims=True)
    span = coordinates.max(axis=0, keepdims=True) - lower
    span[span == 0] = 1.0
    return (coordinates - lower) / span


def build_policy_features(
    instance: PartitionInstance,
    boundary_sizes: Sequence[int] | None = None,
) -> E2FeatureRecord:
    """
    从统一实例构造十种受控策略共享的道路感知输入。

    输入：仓库在前、客户在后的 PartitionInstance 和可选边界规模。
    输出：客户—仓库对特征、节点特征、客户关系以及边界规模。
    逻辑：卡车正反向距离始终分开保存，无人机距离作为独立模态。
    """

    depot_count = int(instance.depot_count)
    customer_count = int(instance.customer_count)
    coordinates = normalize_coordinates(instance.coordinates)
    depot_xy = coordinates[:depot_count]
    customer_xy = coordinates[depot_count:]
    truck = np.asarray(instance.truck_distance, dtype=np.float32)
    drone = np.asarray(instance.drone_distance, dtype=np.float32)
    distance_scale = max(float(truck.max()), float(drone.max()), 1e-6)

    # pair_features[n,k] 描述客户 n 与仓库 k 的相对位置和双模态通行关系。
    pair_features = np.zeros((customer_count, depot_count, 8), dtype=np.float32)
    round_trip = np.zeros((customer_count, depot_count), dtype=np.float32)
    for customer_index in range(customer_count):
        customer_node = depot_count + customer_index
        for depot_index in range(depot_count):
            outgoing = truck[depot_index, customer_node] / distance_scale
            incoming = truck[customer_node, depot_index] / distance_scale
            drone_distance = drone[depot_index, customer_node] / distance_scale
            pair_features[customer_index, depot_index] = (
                customer_xy[customer_index, 0] - depot_xy[depot_index, 0],
                customer_xy[customer_index, 1] - depot_xy[depot_index, 1],
                outgoing,
                incoming,
                drone_distance,
                outgoing - incoming,
                0.5 * (outgoing + incoming),
                0.0,
            )
            round_trip[customer_index, depot_index] = outgoing + incoming
    nearest = np.argmin(round_trip, axis=1)
    pair_features[np.arange(customer_count), nearest, 7] = 1.0

    customer_features = np.zeros((customer_count, 4), dtype=np.float32)
    customer_features[:, :2] = customer_xy
    customer_features[:, 2] = round_trip.mean(axis=1)
    customer_features[:, 3] = pair_features[:, :, 4].mean(axis=1)
    depot_features = np.zeros((depot_count, 4), dtype=np.float32)
    depot_features[:, :2] = depot_xy
    depot_features[:, 2] = round_trip.mean(axis=0)
    depot_features[:, 3] = pair_features[:, :, 4].mean(axis=0)

    customer_nodes = np.arange(depot_count, depot_count + customer_count)
    customer_truck = truck[np.ix_(customer_nodes, customer_nodes)] / distance_scale
    customer_drone = drone[np.ix_(customer_nodes, customer_nodes)] / distance_scale
    customer_relations = np.stack(
        [customer_truck, customer_truck.T, customer_drone], axis=-1
    ).astype(np.float32)
    boundary_array = np.asarray(
        boundary_sizes if boundary_sizes is not None else np.ones(customer_count),
        dtype=np.float32,
    )
    return E2FeatureRecord(
        instance_id=instance.instance_id,
        pair_features=pair_features,
        customer_features=customer_features,
        depot_features=depot_features,
        customer_relations=customer_relations,
        boundary_sizes=boundary_array,
    )


def save_feature_record(path: Path, record: E2FeatureRecord) -> None:
    """把策略特征保存成不依赖 pickle 的压缩 NPZ。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        pair_features=record.pair_features,
        customer_features=record.customer_features,
        depot_features=record.depot_features,
        customer_relations=record.customer_relations,
        boundary_sizes=record.boundary_sizes,
        metadata_json=np.asarray(json.dumps({'instance_id': record.instance_id})),
    )


def load_feature_record(path: Path) -> E2FeatureRecord:
    """从压缩 NPZ 恢复一个 E2 策略特征记录。"""

    with np.load(Path(path), allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata_json'].item()))
        return E2FeatureRecord(
            instance_id=str(metadata['instance_id']),
            pair_features=archive['pair_features'].astype(np.float32),
            customer_features=archive['customer_features'].astype(np.float32),
            depot_features=archive['depot_features'].astype(np.float32),
            customer_relations=archive['customer_relations'].astype(np.float32),
            boundary_sizes=archive['boundary_sizes'].astype(np.float32),
        )


def collate_policy_features(records: Sequence[E2FeatureRecord], device: torch.device) -> dict:
    """
    把同规模实例堆叠为策略批次。

    输入：E2FeatureRecord 列表和目标设备。
    输出：含四类张量及实例标识的批次字典。
    逻辑：E2 首轮固定50客户，因此无需对客户维补齐。
    """

    return {
        'instance_ids': [record.instance_id for record in records],
        'pair_features': torch.as_tensor(
            np.stack([record.pair_features for record in records]), device=device
        ),
        'customer_features': torch.as_tensor(
            np.stack([record.customer_features for record in records]), device=device
        ),
        'depot_features': torch.as_tensor(
            np.stack([record.depot_features for record in records]), device=device
        ),
        'customer_relations': torch.as_tensor(
            np.stack([record.customer_relations for record in records]), device=device
        ),
    }


def repeat_policy_batch(batch: Mapping, repeats: int) -> dict:
    """为每个实例复制多个随机轨迹；输入批次和次数，输出交错复制后的批次。"""

    return {
        key: (
            value.repeat_interleave(repeats, dim=0)
            if torch.is_tensor(value)
            else [item for item in value for _ in range(repeats)]
        )
        for key, value in batch.items()
    }


class E2PartitionPolicy(nn.Module):
    """
    在统一输入输出下实现十种论文核心结构的受控划分策略。

    输入：客户—仓库对特征、客户/仓库特征及客户间有向关系。
    输出：每个客户分配到五个仓库的策略分布。
    逻辑：共享基础编码尺度，只改变论文关注的结构组件，减少参数量差异干扰。
    """

    def __init__(self, method: str, hidden_dim: int = 64, heads: int = 4):
        super().__init__()
        if method not in E2_METHOD_BY_KEY:
            raise ValueError(f'未知 E2 方法：{method}')
        self.method = method
        self.hidden_dim = int(hidden_dim)
        self.pair_encoder = nn.Sequential(
            nn.Linear(8, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.customer_encoder = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.depot_encoder = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.pair_score = nn.Linear(hidden_dim, 1)

        # 各结构模块仅在对应方法分支使用，保持输出协议完全一致。
        self.film = nn.Linear(hidden_dim, hidden_dim * 2)
        self.global_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.refine_customer = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.refine_cluster = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.multi_task_attention = nn.MultiheadAttention(
            hidden_dim, heads, batch_first=True
        )
        self.navigation_head = nn.Sequential(
            nn.Linear(8, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.partition_navigation_gate = nn.Parameter(torch.tensor(0.0))
        self.local_relation = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.agent_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.agent_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.direction_head = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.sequential_load_head = nn.Sequential(
            nn.Linear(2, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1)
        )

    def _base_embeddings(self, batch: Mapping) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码共享的客户、仓库及客户—仓库对表示。"""

        pair_hidden = self.pair_encoder(batch['pair_features'])
        customer_hidden = self.customer_encoder(batch['customer_features'])
        customer_hidden = customer_hidden + pair_hidden.mean(dim=2)
        depot_hidden = self.depot_encoder(batch['depot_features'])
        depot_hidden = depot_hidden + pair_hidden.mean(dim=1)
        return customer_hidden, depot_hidden, pair_hidden

    @staticmethod
    def _compatibility(customer_hidden: torch.Tensor, depot_hidden: torch.Tensor) -> torch.Tensor:
        """计算缩放点积兼容性；输出形状为 `[B,N,K]`。"""

        return torch.einsum('bnh,bkh->bnk', customer_hidden, depot_hidden) / math.sqrt(
            customer_hidden.size(-1)
        )

    def logits(self, batch: Mapping) -> torch.Tensor:
        """根据方法结构生成全部客户—仓库分配 logits。"""

        customer_hidden, depot_hidden, pair_hidden = self._base_embeddings(batch)
        base = self._compatibility(customer_hidden, depot_hidden)
        pair_score = self.pair_score(pair_hidden).squeeze(-1)

        if self.method == 'filmmed':
            gamma, beta = self.film(depot_hidden).chunk(2, dim=-1)
            conditioned = customer_hidden[:, :, None, :] * (1.0 + torch.tanh(gamma[:, None]))
            conditioned = conditioned + beta[:, None]
            return (
                (conditioned * depot_hidden[:, None]).sum(dim=-1) / math.sqrt(self.hidden_dim)
                + pair_score
            )

        if self.method == 'glop':
            global_customer = customer_hidden.mean(dim=1)[:, None, None, :]
            global_depot = depot_hidden.mean(dim=1)[:, None, None, :]
            expanded = torch.cat(
                [
                    pair_hidden,
                    customer_hidden[:, :, None, :].expand_as(pair_hidden),
                    depot_hidden[:, None, :, :].expand_as(pair_hidden),
                    (global_customer + global_depot).expand_as(pair_hidden),
                ],
                dim=-1,
            )
            return self.global_head(expanded).squeeze(-1)

        if self.method == 'hlgp':
            coarse = torch.softmax(base + pair_score, dim=-1)
            cluster_mass = coarse.sum(dim=1).clamp(min=1e-6)
            cluster_context = torch.einsum('bnk,bnh->bkh', coarse, customer_hidden)
            cluster_context = cluster_context / cluster_mass.unsqueeze(-1)
            refined = torch.einsum(
                'bnh,bkh->bnk',
                self.refine_customer(customer_hidden),
                self.refine_cluster(cluster_context + depot_hidden),
            ) / math.sqrt(self.hidden_dim)
            return base + pair_score + refined

        if self.method == 'md_mta':
            _, attention = self.multi_task_attention(
                customer_hidden,
                depot_hidden,
                depot_hidden,
                need_weights=True,
                average_attn_weights=True,
            )
            navigation = -self.navigation_head(batch['pair_features']).squeeze(-1)
            return base + torch.log(attention.clamp(min=1e-8)) + navigation

        if self.method == 'ncc':
            prototypes = depot_hidden
            for _ in range(3):
                scores = self._compatibility(customer_hidden, prototypes) + pair_score
                weights = torch.softmax(scores, dim=-1)
                mass = weights.sum(dim=1).clamp(min=1e-6)
                cluster_mean = torch.einsum('bnk,bnh->bkh', weights, customer_hidden)
                cluster_mean = cluster_mean / mass.unsqueeze(-1)
                prototypes = 0.5 * prototypes + 0.5 * cluster_mean
            return self._compatibility(customer_hidden, prototypes) + pair_score

        if self.method == 'dpn':
            navigation = -self.navigation_head(batch['pair_features']).squeeze(-1)
            gate = torch.sigmoid(self.partition_navigation_gate)
            return gate * (base + pair_score) + (1.0 - gate) * navigation

        if self.method == 'udc':
            relation = batch['customer_relations'][..., 0] + batch['customer_relations'][..., 1]
            neighbor_count = min(8, max(1, relation.size(-1) - 1))
            neighbor_indices = torch.topk(
                relation, k=neighbor_count + 1, dim=-1, largest=False
            ).indices[..., 1:]
            expanded = customer_hidden[:, None].expand(
                -1, customer_hidden.size(1), -1, -1
            )
            gather_index = neighbor_indices[..., None].expand(-1, -1, -1, self.hidden_dim)
            neighbor_hidden = torch.gather(expanded, 2, gather_index).mean(dim=2)
            reunited = customer_hidden + self.local_relation(neighbor_hidden)
            return self._compatibility(reunited, depot_hidden) + pair_score

        if self.method == 'parco':
            agent_scores = torch.einsum(
                'bkh,bnh->bnk',
                self.agent_query(depot_hidden),
                self.agent_key(customer_hidden),
            ) / math.sqrt(self.hidden_dim)
            # log-softmax 体现同一客户在五个并行智能体之间的竞争。
            return torch.log_softmax(agent_scores + pair_score, dim=-1)

        if self.method == 'rrnco':
            directional = self.direction_head(batch['pair_features'][..., 2:6]).squeeze(-1)
            return base + pair_score + directional

        return base + pair_score

    def sample(self, batch: Mapping, *, greedy: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        生成一个合法客户划分及其对数概率和熵。

        输入：策略批次与贪心开关。
        输出：`[B,N]` 仓库下标、每实例总 log-prob 和平均动作熵。
        逻辑：DeepMDV 分支序贯更新负载上下文，其余方法按各自全局 logits 并行采样。
        """

        logits = self.logits(batch)
        if self.method != 'deepmdv':
            distribution = torch.distributions.Categorical(logits=logits)
            assignment = logits.argmax(dim=-1) if greedy else distribution.sample()
            log_probability = distribution.log_prob(assignment).sum(dim=-1)
            entropy = distribution.entropy().mean(dim=-1)
            return assignment, log_probability, entropy

        batch_size, customer_count, depot_count = logits.shape
        loads = torch.zeros(batch_size, depot_count, device=logits.device)
        assignments = []
        log_probabilities = []
        entropies = []
        for customer_index in range(customer_count):
            step_fraction = torch.full_like(loads, customer_index / max(customer_count, 1))
            load_context = torch.stack(
                [loads / max(customer_count, 1), step_fraction], dim=-1
            )
            step_logits = logits[:, customer_index] + self.sequential_load_head(
                load_context
            ).squeeze(-1)
            distribution = torch.distributions.Categorical(logits=step_logits)
            selected = step_logits.argmax(dim=-1) if greedy else distribution.sample()
            assignments.append(selected)
            log_probabilities.append(distribution.log_prob(selected))
            entropies.append(distribution.entropy())
            loads.scatter_add_(1, selected[:, None], torch.ones_like(selected[:, None], dtype=loads.dtype))
        return (
            torch.stack(assignments, dim=1),
            torch.stack(log_probabilities, dim=1).sum(dim=1),
            torch.stack(entropies, dim=1).mean(dim=1),
        )


def _directed_nearest_neighbor_cost(truck: np.ndarray) -> float:
    """计算组内有向近邻闭合巡回锚点。"""

    if len(truck) <= 1:
        return 1e-6
    current = 0
    unvisited = set(range(1, len(truck)))
    total = 0.0
    while unvisited:
        next_node = min(unvisited, key=lambda node: (truck[current, node], node))
        total += float(truck[current, next_node])
        current = next_node
        unvisited.remove(next_node)
    return max(total + float(truck[current, 0]), 1e-6)


def _symmetric_mst_cost(truck: np.ndarray) -> float:
    """计算正反向均值道路图的 MST 成本锚点。"""

    if len(truck) <= 1:
        return 1e-6
    symmetric = 0.5 * (truck + truck.T)
    selected = np.zeros(len(truck), dtype=bool)
    selected[0] = True
    best_edges = symmetric[0].astype(float).copy()
    total = 0.0
    for _ in range(len(truck) - 1):
        candidates = np.where(selected, np.inf, best_edges)
        next_node = int(np.argmin(candidates))
        total += float(candidates[next_node])
        selected[next_node] = True
        best_edges = np.minimum(best_edges, symmetric[next_node])
    return max(total, 1e-6)


def build_surrogate_group_graph(
    instance: PartitionInstance,
    boundary_sizes: Sequence[int],
    depot_index: int,
    customer_indices: Sequence[int],
) -> GroupGraph:
    """
    直接从统一子矩阵构造与冻结代理兼容的仓库组图。

    输入：完整实例、客户边界规模、仓库下标和组内客户下标。
    输出：节点0为仓库的 GroupGraph。
    逻辑：严格复用成本代理训练时的8维节点、4维边和三解析锚点定义。
    """

    customers = tuple(sorted(int(value) for value in customer_indices))
    depot_count = int(instance.depot_count)
    node_indices = (int(depot_index),) + tuple(depot_count + value for value in customers)
    positions = np.asarray(instance.coordinates[list(node_indices)], dtype=np.float32)
    relative_positions = positions - positions[0]
    coordinate_scale = max(float(np.max(np.abs(relative_positions))), 1e-6)
    normalized_positions = relative_positions / coordinate_scale
    truck = np.asarray(instance.truck_distance[np.ix_(node_indices, node_indices)], dtype=np.float32)
    drone = np.asarray(instance.drone_distance[np.ix_(node_indices, node_indices)], dtype=np.float32)
    distance_scale = max(float(truck.max()), float(drone.max()), 1e-6)
    region_sizes = np.asarray(
        [1.0] + [float(boundary_sizes[index]) for index in customers], dtype=np.float32
    )
    region_scale = max(float(region_sizes.max()), 1.0)

    node_features = np.zeros((len(node_indices), 8), dtype=np.float32)
    node_features[:, :2] = normalized_positions
    node_features[0, 2] = 1.0
    node_features[:, 3] = truck[0] / distance_scale
    node_features[:, 4] = truck[:, 0] / distance_scale
    node_features[:, 5] = drone[0] / distance_scale
    node_features[:, 6] = np.log1p(region_sizes) / math.log1p(region_scale)
    node_features[:, 7] = math.log1p(len(node_indices)) / math.log(151.0)
    edge_features = np.zeros((len(node_indices), len(node_indices), 4), dtype=np.float32)
    edge_features[..., 0] = truck / distance_scale
    edge_features[..., 1] = truck.T / distance_scale
    edge_features[..., 2] = drone / distance_scale
    edge_features[..., 3] = (truck - truck.T) / distance_scale
    cost_scale = distance_scale * len(node_indices)
    anchors = np.asarray(
        [cost_scale, _directed_nearest_neighbor_cost(truck), _symmetric_mst_cost(truck)],
        dtype=np.float32,
    )
    return GroupGraph(
        node_features=node_features,
        edge_features=edge_features,
        cost_scale=cost_scale,
        instance_id=instance.instance_id,
        depot_index=int(depot_index),
        depot_node=int(instance.node_ids[depot_index]),
        customer_nodes=tuple(int(instance.node_ids[depot_count + value]) for value in customers),
        anchor_features=anchors,
    )


class FrozenPartitionCostEvaluator:
    """
    用冻结残差代理批量评价完整客户划分，并缓存重复仓库组。

    输入：代理检查点、统一实例、边界规模和推理设备。
    输出：每个完整划分的预测 Phase 2+3 总成本。
    逻辑：空仓库成本为零，非空组分别预测后求和；模型参数始终冻结。
    """

    def __init__(
        self,
        checkpoint_path: Path,
        instances: Mapping[str, PartitionInstance],
        boundary_sizes: Mapping[str, Sequence[int]],
        *,
        device: str = 'cpu',
        prediction_batch_size: int = 128,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        payload = torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)
        configuration = dict(payload.get('configuration_values', {}))
        self.model = ResidualAlignedCostRegressor(
            hidden_dim=64,
            relation_layers=2,
            anchor_mode=str(configuration.get('anchor_mode', 'learned')),
        )
        self.model.load_state_dict(payload['state_dict'])
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.instances = dict(instances)
        self.boundary_sizes = {
            key: np.asarray(value, dtype=np.float32) for key, value in boundary_sizes.items()
        }
        self.prediction_batch_size = int(prediction_batch_size)
        # 缓存键由实例、仓库和排序客户集合组成；同一组在局部搜索和多轨迹中只预测一次。
        self.group_cost_cache: dict[tuple[str, int, tuple[int, ...]], float] = {}
        self.checkpoint_metadata = {
            'configuration': payload.get('configuration'),
            'configuration_values': configuration,
            'seed': payload.get('seed'),
            'sha256': hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest(),
        }

    def _predict_missing(self, keys: Sequence[tuple[str, int, tuple[int, ...]]]) -> None:
        """批量预测尚未进入缓存的非空仓库组。"""

        unique_keys = list(dict.fromkeys(key for key in keys if key not in self.group_cost_cache))
        if not unique_keys:
            return
        graphs = [
            build_surrogate_group_graph(
                self.instances[instance_id],
                self.boundary_sizes[instance_id],
                depot_index,
                customer_indices,
            )
            for instance_id, depot_index, customer_indices in unique_keys
        ]
        predictions = []
        with torch.no_grad():
            for start in range(0, len(graphs), self.prediction_batch_size):
                batch = collate_group_graphs(
                    graphs[start:start + self.prediction_batch_size]
                )
                output = self.model(
                    batch['node_features'].to(self.device),
                    batch['edge_features'].to(self.device),
                    batch['node_mask'].to(self.device),
                    batch['anchor_features'].to(self.device),
                )
                predictions.extend(float(value) for value in output.cpu().numpy())
        for key, prediction in zip(unique_keys, predictions):
            self.group_cost_cache[key] = prediction

    def score(self, instance_ids: Sequence[str], assignments: np.ndarray) -> np.ndarray:
        """
        批量预测完整划分成本。

        输入：实例标识列表和 `[B,N]` 仓库下标矩阵。
        输出：长度为 B 的正成本数组。
        逻辑：先收集全部缺失仓库组统一推理，再按划分求和。
        """

        assignment_array = np.asarray(assignments, dtype=np.int64)
        partition_keys: list[list[tuple[str, int, tuple[int, ...]]]] = []
        missing = []
        for instance_id, assignment in zip(instance_ids, assignment_array):
            depot_count = int(self.instances[instance_id].depot_count)
            keys = []
            for depot_index in range(depot_count):
                customers = tuple(int(value) for value in np.flatnonzero(assignment == depot_index))
                if not customers:
                    continue
                key = (instance_id, depot_index, customers)
                keys.append(key)
                if key not in self.group_cost_cache:
                    missing.append(key)
            partition_keys.append(keys)
        self._predict_missing(missing)
        return np.asarray(
            [sum(self.group_cost_cache[key] for key in keys) for keys in partition_keys],
            dtype=np.float64,
        )


def nearest_assignment(record: E2FeatureRecord) -> np.ndarray:
    """按客户—仓库道路往返特征生成最近仓库候选。"""

    return np.argmin(record.pair_features[..., 6], axis=1).astype(np.int64)


def balanced_greedy_assignment(record: E2FeatureRecord) -> np.ndarray:
    """生成仅用于教师候选池的均衡贪心划分，不把均衡写入训练奖励。"""

    costs = record.pair_features[..., 6]
    customer_count, depot_count = costs.shape
    capacity = int(math.ceil(customer_count / depot_count))
    confidence = np.partition(costs, 1, axis=1)[:, 1] - costs.min(axis=1)
    order = np.argsort(-confidence)
    assignment = np.full(customer_count, -1, dtype=np.int64)
    loads = np.zeros(depot_count, dtype=np.int64)
    for customer in order:
        available = [depot for depot in np.argsort(costs[customer]) if loads[depot] < capacity]
        depot = int(available[0] if available else np.argmin(loads))
        assignment[customer] = depot
        loads[depot] += 1
    return assignment


def generate_initial_candidates(
    record: E2FeatureRecord,
    mst_assignment: Sequence[int],
    *,
    seed: int,
    perturbations: int = 24,
) -> list[tuple[str, np.ndarray]]:
    """
    生成代理教师搜索的多样化初始划分。

    输入：策略特征、MST划分、随机种子和扰动数量。
    输出：带来源名称的候选列表。
    逻辑：包含MST、最近、均衡、五个单仓和随机扰动，空仓库始终合法。
    """

    rng = np.random.default_rng(seed)
    mst = np.asarray(mst_assignment, dtype=np.int64)
    depot_count = int(record.pair_features.shape[1])
    candidates = [
        ('mst', mst.copy()),
        ('nearest', nearest_assignment(record)),
        ('balanced', balanced_greedy_assignment(record)),
    ]
    for depot_index in range(depot_count):
        candidates.append((f'collapsed_{depot_index}', np.full(len(mst), depot_index, dtype=np.int64)))
    for perturb_index in range(int(perturbations)):
        candidate = mst.copy()
        change_count = max(1, int(round(len(candidate) * rng.uniform(0.04, 0.25))))
        changed = rng.choice(len(candidate), size=change_count, replace=False)
        candidate[changed] = rng.integers(0, depot_count, size=change_count)
        candidates.append((f'perturb_{perturb_index:02d}', candidate))
    return candidates


def local_search_candidates(
    assignment: Sequence[int],
    *,
    depot_count: int,
    seed: int,
    candidate_count: int,
) -> list[np.ndarray]:
    """
    围绕当前最好划分生成 relocate、批量 relocate 和 swap 邻域。

    输入：当前划分、随机种子和候选数。
    输出：不含原解的候选划分列表。
    逻辑：不限制组规模和空仓库，避免把均衡偏好偷偷写入搜索空间。
    """

    rng = np.random.default_rng(seed)
    base = np.asarray(assignment, dtype=np.int64)
    depot_count = int(depot_count)
    output = []
    for candidate_index in range(int(candidate_count)):
        candidate = base.copy()
        mode = candidate_index % 3
        if mode == 0:
            customer = int(rng.integers(0, len(candidate)))
            candidate[customer] = int(rng.integers(0, depot_count))
        elif mode == 1:
            count = int(rng.integers(2, min(6, len(candidate)) + 1))
            customers = rng.choice(len(candidate), size=count, replace=False)
            candidate[customers] = rng.integers(0, depot_count, size=count)
        else:
            first, second = rng.choice(len(candidate), size=2, replace=False)
            candidate[first], candidate[second] = candidate[second], candidate[first]
        output.append(candidate)
    return output
