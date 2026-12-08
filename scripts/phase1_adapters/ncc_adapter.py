"""使用 Neural Capacitated Clustering 生成 MA-FSTSP 客户划分。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from common import (
    build_common_parser,
    load_partition_instance,
    match_groups_to_depots,
    normalize_coordinates,
    seed_everything,
    write_partition_prediction,
)


DEFAULT_CHECKPOINT = Path(
    'outputs/final/ccp_200/gnn_pool_pointwise/'
    '2023-01-09_11-19-49_057495/checkpoints/epoch=198_val_acc=0.9858.ckpt'
)


def select_checkpoint(paper_root, explicit_checkpoint=None):
    """返回显式检查点或论文发布的 CCP200 最优 NCC 权重。"""

    if explicit_checkpoint is not None:
        checkpoint = Path(explicit_checkpoint)
        return checkpoint if checkpoint.is_absolute() else Path(paper_root) / checkpoint
    return Path(paper_root) / DEFAULT_CHECKPOINT


def run_adapter(args):
    """
    用 NCC 学习型约束聚类器生成五个客户簇并匹配真实仓库。

    输入：统一实例和 NCC 官方 CCP200 检查点。
    输出：统一 prediction.json 与客户仓库归属。
    逻辑：每个客户权重设为 5/n，使五个容量为 1 的簇近似均衡。
    """

    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    instance = load_partition_instance(args.instance.resolve())
    seed_everything(args.seed)
    checkpoint = select_checkpoint(paper_root, args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f'找不到 NCC 检查点：{checkpoint}')

    sys.path.insert(0, str(paper_root))
    os.chdir(paper_root)
    import torch
    from lib.ltr.ccp.method import CKMeans
    from lib.ltr.utils import load_model

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    depot_count = int(instance['depot_count'])
    customer_count = len(instance['coordinates']) - depot_count
    coordinates = normalize_coordinates(instance['coordinates'])[depot_count:]
    coords = torch.as_tensor(coordinates, dtype=torch.float32, device=device)[None]
    # 保留 1% 浮点余量，避免总权重恰为五倍容量时被旧版约束求解器误判不可行。
    customer_weight = 0.99 * float(depot_count) / float(customer_count)
    weights = torch.full(
        (1, customer_count),
        customer_weight,
        dtype=torch.float32,
        device=device,
    )
    model = load_model('ccp', str(checkpoint), map_location=device)
    method = CKMeans(
        max_iter=50,
        num_init=1,
        n_clusters=depot_count,
        model=model,
        seed=args.seed,
        init_method='ckm++',
        tol=0.001,
        pre_iter=0,
        verbose=False,
        opt_last_frac=0.25,
        opt_last_samples=1,
        opt_last_prio=True,
        # 旧 NCC 在 CUDA 上构造了 CUDA generator，却用未指定 device 的 randperm；
        # 固定簇轮转顺序可绕开该版本缺陷，并保持 E1 贪心推理完全确定。
        permute_k=False,
    )
    with torch.inference_mode():
        result = method(x=coords, weights=weights, k=depot_count)
        labels = result.labels
        while labels.ndim > 2:
            labels = labels[:, 0]
        labels = labels[0].detach().cpu().numpy()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    groups = [np.flatnonzero(labels == cluster).tolist() for cluster in range(depot_count)]
    assignment, group_to_depot = match_groups_to_depots(groups, instance)
    write_partition_prediction(
        args.output.resolve(),
        method='ncc',
        instance_id=instance['instance_id'],
        assignment=assignment,
        started_at=started_at,
        seed=args.seed,
        metadata={
            'checkpoint': str(checkpoint),
            'native_component': 'NCC CCP learned capacitated clustering',
            'cluster_count': depot_count,
            'customer_weight': customer_weight,
            'capacity_slack': 0.01,
            'cluster_cycle': 'fixed order for legacy CUDA compatibility',
            'group_to_depot': group_to_depot,
            'depot_alignment': 'minimum directed-road round-trip assignment',
            'uses_directed_truck_distance': 'only for deterministic group-to-depot alignment',
            'uses_drone_features': False,
            'device': str(device),
        },
    )
    return assignment


def main():
    """解析统一参数并运行 NCC 第一阶段适配器。"""

    args = build_common_parser(__doc__).parse_args()
    run_adapter(args)


if __name__ == '__main__':
    main()
