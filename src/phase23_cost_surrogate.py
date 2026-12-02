"""
Phase 2+3 组级成本代理的公共数据与模型实现。

本模块把“一个仓库及其客户集合”转换为带有道路和无人机距离的稠密小图，
并用轻量图注意力网络预测该客户组经过 Set-TSP 与多无人机 DP 后的最终成本。
历史 NPZ 只用于提供监督标签；最终路线仍由原始求解器生成。
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class GroupGraph:
    """
    保存单个仓库客户组的代理输入图。

    输入：节点特征、两两边特征、实际成本缩放量以及样本身份信息。
    输出：不可变图样本，供训练、验证和搜索阶段共享。
    逻辑：节点 0 固定为仓库，其余节点保持调用方给出的客户顺序。
    """

    node_features: np.ndarray
    edge_features: np.ndarray
    cost_scale: float
    instance_id: str
    depot_index: int
    depot_node: int
    customer_nodes: tuple[int, ...]
    target_cost: float | None = None
    # 解析锚点依次保存现有尺度、有向近邻巡回和对称道路 MST 成本。
    anchor_features: np.ndarray | None = None
    # 多分区数据中，多个 partition 共用同一个源客户实例身份。
    source_instance_id: str | None = None
    partition_name: str = 'mst'


@dataclass(frozen=True)
class HistoricalInstance:
    """
    保存一个历史 MA-FSTSP 实例及其基线分区。

    输入：实例身份、仓库/客户节点、MST 分区、基线成本和客户候选区域规模。
    输出：可用于留出评价和 GANCP 搜索的实例记录。
    逻辑：客户分配使用仓库下标表示，避免搜索过程反复比较路网节点编号。
    """

    instance_id: str
    source_file: str
    source_index: int
    depots: tuple[int, ...]
    cities: tuple[int, ...]
    baseline_assignment: tuple[int, ...]
    baseline_cost: float
    boundary_sizes: Mapping[int, int]
    drone_count: int
    drone_limit: float
    drone_speed: float
    theta: tuple[float, float]
    # `instance_id` 标识具体分区，`source_instance_id` 用于无泄漏切分与统计聚类。
    source_instance_id: str | None = None
    partition_name: str = 'mst'


class GroupFeatureBuilder:
    """
    将仓库和客户集合编码为可跨实例复用的图特征。

    输入：固定路网、卡车/无人机全对距离，以及可选的客户候选区域规模。
    输出：`GroupGraph`，其中节点特征描述仓库相对关系，边特征描述有向道路关系。
    逻辑：每个客户组单独归一化空间与距离，目标成本使用“距离尺度 × 节点数”归一化。
    """

    NODE_FEATURE_DIM = 8
    EDGE_FEATURE_DIM = 4

    def __init__(self, graph, distance, boundary_sizes: Mapping[int, int] | None = None):
        self.graph = graph
        self.distance = distance
        self.boundary_sizes = dict(boundary_sizes or {})

    def with_boundary_sizes(self, boundary_sizes: Mapping[int, int]):
        """
        创建共享路网距离、但使用另一实例候选区域规模的特征构造器。

        输入：当前实例的客户节点到候选边界规模映射。
        输出：新的 `GroupFeatureBuilder`，原构造器不发生修改。
        逻辑：路网和距离矩阵体积较大，因此只复制轻量的规模映射。
        """

        return GroupFeatureBuilder(self.graph, self.distance, boundary_sizes)

    def _position(self, node: int) -> np.ndarray:
        """
        读取标准化路网节点的二维经纬度。

        输入：路网节点编号。
        输出：形状为 `(2,)` 的浮点坐标。
        逻辑：主仓库在 `problem.py` 中统一把坐标保存为 `pos`。
        """

        return np.asarray(self.graph.nodes[node]['pos'], dtype=np.float32)

    @staticmethod
    def _directed_nearest_neighbor_cost(truck: np.ndarray) -> float:
        """计算有向近邻巡回锚点；输入含仓库的距离矩阵，输出闭合巡回成本。"""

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
        total += float(truck[current, 0])
        return max(total, 1e-6)

    @staticmethod
    def _symmetric_mst_cost(truck: np.ndarray) -> float:
        """计算道路 MST 锚点；输入有向距离矩阵，输出正反向均值图的 MST 成本。"""

        node_count = len(truck)
        if node_count <= 1:
            return 1e-6
        symmetric = 0.5 * (truck + truck.T)
        selected = np.zeros(node_count, dtype=bool)
        selected[0] = True
        best_edges = symmetric[0].astype(float).copy()
        total = 0.0
        for _ in range(node_count - 1):
            candidates = np.where(selected, np.inf, best_edges)
            next_node = int(np.argmin(candidates))
            total += float(candidates[next_node])
            selected[next_node] = True
            best_edges = np.minimum(best_edges, symmetric[next_node])
        return max(total, 1e-6)

    def build(
        self,
        depot_index: int,
        depot_node: int,
        customer_nodes: Sequence[int],
        *,
        instance_id: str = '',
        target_cost: float | None = None,
        boundary_sizes: Sequence[int] | None = None,
        source_instance_id: str | None = None,
        partition_name: str = 'mst',
    ) -> GroupGraph:
        """
        构造一个仓库客户组的稠密有向图特征。

        输入：仓库身份、客户节点序列、可选标签和与节点对齐的候选区域规模。
        输出：节点 0 为仓库的 `GroupGraph`。
        逻辑：坐标以仓库为原点；道路和无人机距离按当前组最大距离归一化，
        同时保留道路非对称性，使模型能够识别有向路网。
        """

        customers = tuple(int(node) for node in customer_nodes)
        nodes = (int(depot_node),) + customers
        node_count = len(nodes)

        positions = np.stack([self._position(node) for node in nodes])
        relative_positions = positions - positions[0]
        coordinate_scale = float(np.max(np.abs(relative_positions)))
        coordinate_scale = max(coordinate_scale, 1e-6)
        normalized_positions = relative_positions / coordinate_scale

        # 两张距离矩阵保持原求解器的有向卡车距离和对称无人机距离语义。
        truck = np.asarray(
            [[self.distance['truck'][start][end] for end in nodes] for start in nodes],
            dtype=np.float32,
        )
        drone = np.asarray(
            [[self.distance['drone'][start][end] for end in nodes] for start in nodes],
            dtype=np.float32,
        )
        distance_scale = max(float(np.max(truck)), float(np.max(drone)), 1e-6)

        if boundary_sizes is None:
            region_sizes = np.asarray(
                [1] + [self.boundary_sizes.get(node, 1) for node in customers],
                dtype=np.float32,
            )
        else:
            region_sizes = np.asarray(boundary_sizes, dtype=np.float32)
        region_scale = max(float(np.max(region_sizes)), 1.0)

        node_features = np.zeros((node_count, self.NODE_FEATURE_DIM), dtype=np.float32)
        node_features[:, 0:2] = normalized_positions
        node_features[0, 2] = 1.0
        node_features[:, 3] = truck[0, :] / distance_scale
        node_features[:, 4] = truck[:, 0] / distance_scale
        node_features[:, 5] = drone[0, :] / distance_scale
        node_features[:, 6] = np.log1p(region_sizes) / math.log1p(region_scale)
        # 归一化组规模是图级上下文的节点广播形式，便于小网络识别规模效应。
        node_features[:, 7] = math.log1p(node_count) / math.log(151.0)

        edge_features = np.zeros(
            (node_count, node_count, self.EDGE_FEATURE_DIM),
            dtype=np.float32,
        )
        edge_features[:, :, 0] = truck / distance_scale
        edge_features[:, :, 1] = truck.T / distance_scale
        edge_features[:, :, 2] = drone / distance_scale
        edge_features[:, :, 3] = (truck - truck.T) / distance_scale

        # 三类锚点分别覆盖旧尺度、道路巡回上界式代理和连通骨架成本。
        cost_scale = distance_scale * max(node_count, 1)
        anchor_features = np.asarray(
            [
                cost_scale,
                self._directed_nearest_neighbor_cost(truck),
                self._symmetric_mst_cost(truck),
            ],
            dtype=np.float32,
        )
        return GroupGraph(
            node_features=node_features,
            edge_features=edge_features,
            cost_scale=cost_scale,
            instance_id=instance_id,
            depot_index=int(depot_index),
            depot_node=int(depot_node),
            customer_nodes=customers,
            target_cost=None if target_cost is None else float(target_cost),
            anchor_features=anchor_features,
            source_instance_id=source_instance_id or instance_id,
            partition_name=str(partition_name),
        )


def _decode_json_row(value) -> list[dict]:
    """
    解码 NPZ 中保存的单行 Unicode JSON。

    输入：NumPy 标量或 Python 字符串。
    输出：阶段记录字典列表。
    逻辑：先转换成普通字符串，再交给标准 JSON 解析器。
    """

    return json.loads(str(value))


def load_historical_group_graphs(
    result_files: Sequence[str | Path],
    feature_builder: GroupFeatureBuilder,
) -> tuple[list[GroupGraph], dict[str, HistoricalInstance]]:
    """
    从历史路网 NPZ 构造组级成本监督样本和实例记录。

    输入：同一路网的结果文件列表以及共享特征构造器。
    输出：所有非空仓库组样本、按实例身份索引的历史实例字典。
    逻辑：严格使用 `phase_costs` 作为最终成本标签，并从 Phase 2 记录恢复与客户对齐的候选区域规模。
    """

    samples: list[GroupGraph] = []
    instances: dict[str, HistoricalInstance] = {}
    for result_file in (Path(path) for path in result_files):
        with np.load(result_file, allow_pickle=False) as data:
            depots_array = np.asarray(data['depots'])
            cities_array = np.asarray(data['cities'])
            phase_costs = np.asarray(data['phase_costs'], dtype=float)
            total_costs = np.asarray(data['stsp_cost'], dtype=float)
            drone_count = int(np.asarray(data['drones_per_truck']).item())
            drone_limit = float(np.asarray(data['drone_limit']).item())
            drone_speed = float(np.asarray(data['drone_speed']).item())
            theta = tuple(float(value) for value in np.asarray(data['theta']).reshape(-1))

            # 新多分区数据显式保存源实例和分区名称；旧文件继续使用原有身份规则。
            source_ids = (
                np.asarray(data['source_instance_ids']).reshape(-1)
                if 'source_instance_ids' in data.files else None
            )
            partition_names = (
                np.asarray(data['partition_names']).reshape(-1)
                if 'partition_names' in data.files else None
            )

            for row_index in range(len(depots_array)):
                source_instance_id = (
                    str(source_ids[row_index])
                    if source_ids is not None else f'{result_file.stem}__{row_index:04d}'
                )
                partition_name = (
                    str(partition_names[row_index])
                    if partition_names is not None else 'mst'
                )
                instance_id = (
                    f'{source_instance_id}::{partition_name}'
                    if source_ids is not None else source_instance_id
                )
                depots = tuple(int(node) for node in depots_array[row_index])
                cities = tuple(int(node) for node in cities_array[row_index])
                city_to_index = {node: index for index, node in enumerate(cities)}
                records = _decode_json_row(data['phase2_orders_json'][row_index])

                assignment = np.full(len(cities), -1, dtype=np.int64)
                boundary_size_map: dict[int, int] = {}
                for depot_index, record in enumerate(records):
                    customers = tuple(int(node) for node in record['customers'])
                    sizes = tuple(int(value) for value in record['convex_set_sizes'])
                    for customer, size in zip(customers, sizes[1:]):
                        assignment[city_to_index[customer]] = depot_index
                        boundary_size_map[customer] = size

                    if not customers:
                        continue
                    sample = feature_builder.build(
                        depot_index,
                        depots[depot_index],
                        customers,
                        instance_id=instance_id,
                        target_cost=phase_costs[row_index, depot_index],
                        boundary_sizes=sizes,
                        source_instance_id=source_instance_id,
                        partition_name=partition_name,
                    )
                    samples.append(sample)

                instances[instance_id] = HistoricalInstance(
                    instance_id=instance_id,
                    source_file=str(result_file),
                    source_index=row_index,
                    depots=depots,
                    cities=cities,
                    baseline_assignment=tuple(int(value) for value in assignment),
                    baseline_cost=float(total_costs[row_index]),
                    boundary_sizes=boundary_size_map,
                    drone_count=drone_count,
                    drone_limit=drone_limit,
                    drone_speed=drone_speed,
                    theta=(theta[0], theta[1]),
                    source_instance_id=source_instance_id,
                    partition_name=partition_name,
                )
    return samples, instances


def split_instance_ids(
    instances: Mapping[str, HistoricalInstance],
    seed: int = 261123,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, set[str]]:
    """
    按实例而非仓库组划分训练、验证和测试身份。

    输入：历史实例字典、随机种子以及验证/测试比例。
    输出：包含 `train`、`validation`、`test` 三个身份集合的字典。
    逻辑：先按客户规模分层，再在各层内打乱，防止同一实例的仓库组跨集合泄漏。
    """

    rng = random.Random(seed)
    # 先按源客户实例聚类，保证同一客户集合的多个分区不会跨集合泄漏。
    cluster_members: dict[str, list[str]] = {}
    cluster_sizes: dict[str, int] = {}
    for instance_id, instance in instances.items():
        source_id = instance.source_instance_id or instance_id
        cluster_members.setdefault(source_id, []).append(instance_id)
        cluster_sizes[source_id] = len(instance.cities)
    by_size: dict[int, list[str]] = {}
    for source_id, customer_size in cluster_sizes.items():
        by_size.setdefault(customer_size, []).append(source_id)

    split = {'train': set(), 'validation': set(), 'test': set()}
    for source_ids in by_size.values():
        source_ids = sorted(source_ids)
        rng.shuffle(source_ids)
        count = len(source_ids)
        test_count = max(1, round(count * test_fraction))
        validation_count = max(1, round(count * validation_fraction))
        test_end = test_count
        validation_end = min(count, test_end + validation_count)
        for source_id in source_ids[:test_end]:
            split['test'].update(cluster_members[source_id])
        for source_id in source_ids[test_end:validation_end]:
            split['validation'].update(cluster_members[source_id])
        for source_id in source_ids[validation_end:]:
            split['train'].update(cluster_members[source_id])
    return split


class GroupGraphDataset(Dataset):
    """
    向 PyTorch 暴露组级图样本。

    输入：已经构造完成的 `GroupGraph` 序列。
    输出：按下标返回单个图样本。
    逻辑：数据量较小时直接保留内存对象，避免训练阶段重复读取大 NPZ。
    """

    def __init__(self, samples: Sequence[GroupGraph]):
        self.samples = list(samples)

    def __len__(self):
        """返回组级样本数量；无输入，输出整数长度。"""

        return len(self.samples)

    def __getitem__(self, index):
        """按下标返回一个 `GroupGraph`；输入整数下标，输出对应样本。"""

        return self.samples[index]


def collate_group_graphs(samples: Sequence[GroupGraph]) -> dict[str, torch.Tensor | list[GroupGraph]]:
    """
    将不同节点数的客户组补齐成一个训练批次。

    输入：一批 `GroupGraph`。
    输出：补齐后的节点/边张量、节点掩码、归一化标签、缩放量及原样本。
    逻辑：只补齐批次内最大节点数，掩码确保注意力和池化不使用填充值。
    """

    batch_size = len(samples)
    max_nodes = max(sample.node_features.shape[0] for sample in samples)
    node_dim = samples[0].node_features.shape[1]
    edge_dim = samples[0].edge_features.shape[2]
    node_features = torch.zeros(batch_size, max_nodes, node_dim, dtype=torch.float32)
    edge_features = torch.zeros(batch_size, max_nodes, max_nodes, edge_dim, dtype=torch.float32)
    node_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    targets = torch.zeros(batch_size, dtype=torch.float32)
    scales = torch.zeros(batch_size, dtype=torch.float32)
    anchor_features = torch.zeros(batch_size, 3, dtype=torch.float32)

    for batch_index, sample in enumerate(samples):
        node_count = sample.node_features.shape[0]
        node_features[batch_index, :node_count] = torch.from_numpy(sample.node_features)
        edge_features[batch_index, :node_count, :node_count] = torch.from_numpy(sample.edge_features)
        node_mask[batch_index, :node_count] = True
        scales[batch_index] = sample.cost_scale
        anchors = sample.anchor_features
        if anchors is None:
            anchors = np.asarray(
                [sample.cost_scale, sample.cost_scale, sample.cost_scale],
                dtype=np.float32,
            )
        anchor_features[batch_index] = torch.as_tensor(anchors, dtype=torch.float32)
        if sample.target_cost is not None:
            targets[batch_index] = sample.target_cost / sample.cost_scale

    return {
        'node_features': node_features,
        'edge_features': edge_features,
        'node_mask': node_mask,
        'targets': targets,
        'scales': scales,
        'anchor_features': anchor_features,
        'samples': list(samples),
    }


class GraphAttentionBlock(nn.Module):
    """
    在单个客户组的完全图上执行一次边感知注意力更新。

    输入：节点隐向量、边特征和有效节点掩码。
    输出：更新后的节点隐向量。
    逻辑：以有向边特征修正注意力分数和消息，再通过残差与层归一化稳定训练。
    """

    def __init__(self, hidden_dim: int, edge_dim: int):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_key = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_value = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_hidden, edge_features, node_mask):
        """
        执行边感知注意力传播。

        输入：`[B,N,H]` 节点、`[B,N,N,E]` 边和 `[B,N]` 掩码。
        输出：同形状节点隐向量。
        逻辑：无效接收节点的分数设为极小值，有效发送节点按 softmax 聚合消息。
        """

        query = self.query(node_hidden).unsqueeze(2)
        key = self.key(node_hidden).unsqueeze(1)
        edge_key = self.edge_key(edge_features)
        scores = torch.sum(query * (key + edge_key), dim=-1) / math.sqrt(node_hidden.shape[-1])
        scores = scores.masked_fill(~node_mask.unsqueeze(1), -1e9)
        attention = torch.softmax(scores, dim=-1)

        value = self.value(node_hidden).unsqueeze(1)
        messages = value + self.edge_value(edge_features)
        aggregated = torch.sum(attention.unsqueeze(-1) * messages, dim=2)
        updated = self.norm(node_hidden + self.update(torch.cat([node_hidden, aggregated], dim=-1)))
        return updated * node_mask.unsqueeze(-1)


class GraphCostRegressor(nn.Module):
    """
    预测单仓库客户组的归一化 Phase 2+3 最终成本。

    输入：补齐后的节点特征、边特征和节点掩码。
    输出：每个图一个非负归一化成本。
    逻辑：节点编码后执行多层边感知注意力，再拼接仓库表示、均值、最大值和规模进行回归。
    """

    def __init__(
        self,
        node_dim: int = GroupFeatureBuilder.NODE_FEATURE_DIM,
        edge_dim: int = GroupFeatureBuilder.EDGE_FEATURE_DIM,
        hidden_dim: int = 64,
        message_layers: int = 2,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.message_layers = message_layers
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            GraphAttentionBlock(hidden_dim, edge_dim)
            for _ in range(message_layers)
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

    def forward(self, node_features, edge_features, node_mask):
        """
        前向预测归一化组成本。

        输入：批量节点、边特征和有效节点掩码。
        输出：形状为 `[B]` 的非负预测。
        逻辑：完整传播后对有效节点做均值和最大池化，并显式加入节点数对数。
        """

        hidden = self.node_encoder(node_features) * node_mask.unsqueeze(-1)
        for block in self.blocks:
            hidden = block(hidden, edge_features, node_mask)

        counts = node_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        mean_pool = hidden.sum(dim=1) / counts
        masked_hidden = hidden.masked_fill(~node_mask.unsqueeze(-1), -1e9)
        max_pool = masked_hidden.max(dim=1).values
        depot_hidden = hidden[:, 0, :]
        size_feature = torch.log1p(counts) / math.log(151.0)
        graph_hidden = torch.cat([depot_hidden, mean_pool, max_pool, size_feature], dim=-1)
        return self.readout(graph_hidden).squeeze(-1)


def _move_batch_to_device(batch: Mapping, device: torch.device) -> dict:
    """
    把训练批次中的张量移动到目标设备。

    输入：collate 结果和 PyTorch 设备。
    输出：保留非张量元数据、移动全部张量后的新字典。
    逻辑：不原地修改 DataLoader 返回对象，便于测试和复用。
    """

    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def train_graph_cost_regressor(
    train_samples: Sequence[GroupGraph],
    validation_samples: Sequence[GroupGraph],
    *,
    hidden_dim: int = 64,
    message_layers: int = 2,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    max_epochs: int = 200,
    patience: int = 25,
    seed: int = 261123,
    device: str = 'cpu',
) -> tuple[GraphCostRegressor, dict]:
    """
    训练图成本代理并按验证损失早停。

    输入：实例隔离后的训练/验证样本及网络和优化参数。
    输出：恢复到最佳验证轮次的模型和训练历史摘要。
    逻辑：优化归一化成本的 Smooth-L1 损失，验证集连续若干轮不改善后停止。
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_device = torch.device(device)
    model = GraphCostRegressor(hidden_dim=hidden_dim, message_layers=message_layers).to(torch_device)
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
    best_validation_loss = float('inf')
    stale_epochs = 0
    history = []
    for epoch in range(max_epochs):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for raw_batch in train_loader:
            batch = _move_batch_to_device(raw_batch, torch_device)
            optimizer.zero_grad()
            prediction = model(
                batch['node_features'],
                batch['edge_features'],
                batch['node_mask'],
            )
            loss = loss_function(prediction, batch['targets'])
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(prediction)
            train_count += len(prediction)

        model.eval()
        validation_loss_sum = 0.0
        validation_count = 0
        with torch.no_grad():
            for raw_batch in validation_loader:
                batch = _move_batch_to_device(raw_batch, torch_device)
                prediction = model(
                    batch['node_features'],
                    batch['edge_features'],
                    batch['node_mask'],
                )
                loss = loss_function(prediction, batch['targets'])
                validation_loss_sum += float(loss.item()) * len(prediction)
                validation_count += len(prediction)

        train_loss = train_loss_sum / max(train_count, 1)
        validation_loss = validation_loss_sum / max(validation_count, 1)
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'validation_loss': validation_loss,
        })
        if validation_loss < best_validation_loss - 1e-7:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.cpu().eval()
    report = {
        'epochs_completed': len(history),
        'best_validation_loss': best_validation_loss,
        'history': history,
        'train_sample_count': len(train_samples),
        'validation_sample_count': len(validation_samples),
        'seed': seed,
    }
    return model, report


def predict_group_costs(
    model: GraphCostRegressor,
    samples: Sequence[GroupGraph],
    *,
    batch_size: int = 32,
    device: str = 'cpu',
) -> np.ndarray:
    """
    批量预测客户组的实际 Phase 2+3 成本。

    输入：训练好的模型、无标签或有标签图样本和推理批量大小。
    输出：与输入顺序一致的实际成本 NumPy 数组。
    逻辑：网络输出乘回每个样本自己的成本尺度，空输入直接返回空数组。
    """

    if not samples:
        return np.empty(0, dtype=float)
    torch_device = torch.device(device)
    model = model.to(torch_device).eval()
    loader = DataLoader(
        GroupGraphDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_group_graphs,
    )
    predictions = []
    with torch.no_grad():
        for raw_batch in loader:
            batch = _move_batch_to_device(raw_batch, torch_device)
            normalized = model(
                batch['node_features'],
                batch['edge_features'],
                batch['node_mask'],
            )
            predictions.append((normalized * batch['scales']).cpu().numpy())
    model.cpu()
    return np.concatenate(predictions).astype(float)


def regression_metrics(samples: Sequence[GroupGraph], predictions: Sequence[float]) -> dict:
    """
    计算组成本代理的基础回归与排序指标。

    输入：带真实成本的样本和对应预测。
    输出：MAE、MAPE、R²、全局及实例内 Spearman 指标字典。
    逻辑：实例内排序只统计至少包含两个仓库组的实例，避免单点相关系数无意义。
    """

    from scipy.stats import spearmanr

    actual = np.asarray([sample.target_cost for sample in samples], dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    errors = predicted - actual
    mae = float(np.mean(np.abs(errors)))
    mape = float(np.mean(np.abs(errors) / np.maximum(np.abs(actual), 1e-9)) * 100.0)
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1.0 - float(np.sum(errors ** 2)) / denominator if denominator > 0 else 0.0
    if len(actual) > 1 and np.ptp(actual) > 0.0 and np.ptp(predicted) > 0.0:
        global_spearman = float(spearmanr(actual, predicted).statistic)
    else:
        global_spearman = 0.0

    by_instance: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        by_instance.setdefault(sample.instance_id, []).append(index)
    within_values = []
    for indices in by_instance.values():
        if len(indices) < 2:
            continue
        instance_actual = actual[indices]
        instance_predicted = predicted[indices]
        if np.ptp(instance_actual) == 0.0 or np.ptp(instance_predicted) == 0.0:
            continue
        value = spearmanr(instance_actual, instance_predicted).statistic
        if np.isfinite(value):
            within_values.append(float(value))

    return {
        'sample_count': len(samples),
        'mae': mae,
        'mape_percent': mape,
        'r2': r2,
        'spearman': global_spearman,
        'within_instance_spearman': float(np.mean(within_values)) if within_values else 0.0,
    }


def save_surrogate_checkpoint(
    path: str | Path,
    model: GraphCostRegressor,
    training_report: Mapping,
    split: Mapping[str, Iterable[str]],
):
    """
    保存可独立加载的成本代理检查点。

    输入：目标路径、模型、训练报告和实例级划分。
    输出：无返回值，在目标位置写入 PyTorch 检查点。
    逻辑：同时保存网络结构参数和实例身份，便于后续复核数据泄漏。
    """

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'model_config': {
                'node_dim': model.node_dim,
                'edge_dim': model.edge_dim,
                'hidden_dim': model.hidden_dim,
                'message_layers': model.message_layers,
            },
            'training_report': dict(training_report),
            'split': {key: sorted(value) for key, value in split.items()},
        },
        output_path,
    )


def load_surrogate_checkpoint(path: str | Path) -> tuple[GraphCostRegressor, dict]:
    """
    加载成本代理及其训练元数据。

    输入：由 `save_surrogate_checkpoint` 写出的文件。
    输出：处于评估模式的 CPU 模型和完整检查点字典。
    逻辑：根据保存的结构参数重建网络，再恢复权重。
    """

    checkpoint = torch.load(Path(path), map_location='cpu')
    model = GraphCostRegressor(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint
