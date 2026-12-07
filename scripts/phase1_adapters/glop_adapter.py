"""使用 GLOP 全局 CVRP 分区网络生成 MA-FSTSP 客户划分。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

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
    """返回显式检查点或 GLOP 官方 CVRP1000 分区权重。"""

    if explicit_checkpoint is not None:
        checkpoint = Path(explicit_checkpoint)
        return checkpoint if checkpoint.is_absolute() else Path(paper_root) / checkpoint
    return Path(paper_root) / 'pretrained' / 'Partitioner' / 'cvrp' / 'cvrp-1000.pt'


def run_adapter(args):
    """
    执行 GLOP 全局分区并把无仓库标签的五个簇匹配到真实仓库。

    输入：统一 MA-FSTSP 实例与 GLOP 官方权重。
    输出：合法五仓库 assignment 和统一 JSON。
    逻辑：中央虚拟仓库只用于调用原生 CVRP 分区器，簇到仓库使用真实道路往返代价一一匹配。
    """

    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    instance = load_partition_instance(args.instance.resolve())
    seed_everything(args.seed)
    checkpoint = select_checkpoint(paper_root, args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f'找不到 GLOP 检查点：{checkpoint}')

    sys.path.insert(0, str(paper_root))
    os.chdir(paper_root)
    import torch
    from heatmap.cvrp.infer import infer, load_partitioner
    from heatmap.cvrp.sampler import Sampler

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    depot_count = int(instance['depot_count'])
    customer_count = len(instance['coordinates']) - depot_count
    coordinates = normalize_coordinates(instance['coordinates'])
    virtual_depot = coordinates[:depot_count].mean(axis=0, keepdims=True)
    model_coordinates = np.concatenate((virtual_depot, coordinates[depot_count:]), axis=0)
    coors = torch.as_tensor(model_coordinates, dtype=torch.float32, device=device)
    demand = torch.cat(
        (
            torch.zeros(1, device=device),
            torch.ones(customer_count, device=device),
        )
    )
    capacity = int(np.ceil(customer_count / depot_count))
    k_sparse = min(100, customer_count + 1)
    partitioner = load_partitioner(
        1000,
        device,
        str(checkpoint),
        k_sparse=k_sparse,
    )
    with torch.inference_mode():
        heatmap = infer(
            partitioner,
            coors,
            demand,
            capacity,
            k_sparse=k_sparse,
        )
        sampler = Sampler(demand, heatmap, capacity, 1, device)
        sequence = sampler.gen_subsets(greedy_mode=True)[0].detach().cpu().tolist()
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
        method='glop',
        instance_id=instance['instance_id'],
        assignment=assignment,
        started_at=started_at,
        seed=args.seed,
        metadata={
            'checkpoint': str(checkpoint),
            'native_component': 'GLOP CVRP non-autoregressive global partitioner',
            'native_input': 'Euclidean coordinates with one virtual central depot',
            'route_count_before_alignment': len(split_depot_delimited_routes(sequence)),
            'group_to_depot': group_to_depot,
            'depot_alignment': 'minimum directed-road round-trip assignment',
            'uses_directed_truck_distance': 'only for deterministic group-to-depot alignment',
            'uses_drone_features': False,
            'device': str(device),
        },
    )
    return assignment


def main():
    """解析统一参数并运行 GLOP 第一阶段适配器。"""

    args = build_common_parser(__doc__).parse_args()
    run_adapter(args)


if __name__ == '__main__':
    main()
