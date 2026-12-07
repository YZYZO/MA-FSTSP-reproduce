"""使用 HLGP 的全局图分区策略生成 MA-FSTSP 客户划分。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from common import (
    balance_route_count,
    build_common_parser,
    load_partition_instance,
    match_groups_to_depots,
    normalize_coordinates,
    seed_everything,
    split_depot_delimited_routes,
    write_partition_prediction,
)


def select_checkpoint(paper_root, explicit_checkpoint=None):
    """返回显式检查点或 HLGP 官方 RL 最优权重。"""

    if explicit_checkpoint is not None:
        checkpoint = Path(explicit_checkpoint)
        return checkpoint if checkpoint.is_absolute() else Path(paper_root) / checkpoint
    return Path(paper_root) / 'pretrained' / 'hlgp_rl' / 'best-model.pth'


def run_adapter(args):
    """
    运行 HLGP 全局策略并将原生单仓库子路线转换为五仓库划分。

    输入：统一实例、HLGP 仓库与官方 RL 权重。
    输出：统一 prediction.json 和客户仓库归属。
    逻辑：E1 只验证全局策略接口；完整局部重分区在 E2 迁移训练后启用。
    """

    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    instance = load_partition_instance(args.instance.resolve())
    seed_everything(args.seed)
    checkpoint = select_checkpoint(paper_root, args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f'找不到 HLGP 检查点：{checkpoint}')

    module_root = paper_root / 'graph_partition' / 'hlgp_rl'
    sys.path.insert(0, str(paper_root))
    sys.path.insert(0, str(module_root))
    os.chdir(module_root)
    import torch
    from cvrp_env import OneShotCVRPEnv
    from cvrp_model import GNN

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    depot_count = int(instance['depot_count'])
    customer_count = len(instance['coordinates']) - depot_count
    k_sparse = min(100, customer_count + 1)
    model = GNN(
        units=48,
        node_feats=3,
        k_sparse=k_sparse,
        edge_feats=2,
        depth=12,
    ).to(device)
    payload = torch.load(checkpoint, map_location=device)
    model.load_state_dict(
        {**model.state_dict(), **payload['glb_part_model_state_dict']},
        strict=True,
    )
    model.eval()

    coordinates = normalize_coordinates(instance['coordinates'])
    virtual_depot = coordinates[:depot_count].mean(axis=0)
    depot_xy = torch.as_tensor(virtual_depot, device=device)[None, None]
    node_xy = torch.as_tensor(coordinates[depot_count:], device=device)[None]
    node_demand = torch.ones((1, customer_count), dtype=torch.int64, device=device)
    capacity = int(np.ceil(customer_count / depot_count))
    # 两个字段分别兼容环境中的历史命名和正式评估脚本命名。
    env_args = SimpleNamespace(gnn_topK=k_sparse, topK=k_sparse)
    env = OneShotCVRPEnv(env_args, 1, customer_count, 1, device)
    with torch.inference_mode():
        env.load_problems((depot_xy, node_xy, node_demand, capacity))
        reset_state = env.reset(max_vehicle=depot_count + 1)
        heatmap = model(reset_state)
        env.step(heatmap, sampling_type='greedy')
        sequence = env.selected_node_list[0, 0].detach().cpu().tolist()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    groups = split_depot_delimited_routes(sequence, depot_token=0)
    groups = balance_route_count(groups, depot_count)
    assignment, group_to_depot = match_groups_to_depots(
        groups,
        instance,
        customer_index_base=1,
    )
    write_partition_prediction(
        args.output.resolve(),
        method='hlgp',
        instance_id=instance['instance_id'],
        assignment=assignment,
        started_at=started_at,
        seed=args.seed,
        metadata={
            'checkpoint': str(checkpoint),
            'native_component': 'HLGP RL global partition policy',
            'e1_scope': 'global policy only; local boundary revision is reserved for E2',
            'group_to_depot': group_to_depot,
            'depot_alignment': 'minimum directed-road round-trip assignment',
            'uses_directed_truck_distance': 'only for deterministic group-to-depot alignment',
            'uses_drone_features': False,
            'device': str(device),
        },
    )
    return assignment


def main():
    """解析统一参数并运行 HLGP E1 适配器。"""

    args = build_common_parser(__doc__).parse_args()
    run_adapter(args)


if __name__ == '__main__':
    main()
