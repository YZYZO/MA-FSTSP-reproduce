"""使用 DPN min-max mTSP 解码器生成 MA-FSTSP 客户划分。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from common import (
    assignment_from_multidepot_sequence,
    build_common_parser,
    load_partition_instance,
    match_groups_to_depots,
    normalize_coordinates,
    seed_everything,
    write_partition_prediction,
)


def run_adapter(args):
    """
    使用显式 DPN 权重解码五条 min-max mTSP 路线并匹配真实仓库。

    输入：统一实例与 E2 重训产生的 --checkpoint。
    输出：统一 prediction.json 与客户仓库归属。
    逻辑：原仓库没有发布官方权重，因此 E1 默认只检查入口而不产生随机预测。
    """

    if args.checkpoint is None:
        raise FileNotFoundError('DPN 仓库没有官方预训练权重；请在 E2 重训后通过 --checkpoint 指定权重。')
    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    project_root = paper_root / 'single_objective' / 'DPN-minmaxVRP-master'
    checkpoint = Path(args.checkpoint)
    checkpoint = checkpoint if checkpoint.is_absolute() else project_root / checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(f'找不到 DPN 检查点：{checkpoint}')
    instance = load_partition_instance(args.instance.resolve())
    seed_everything(args.seed)

    sys.path.insert(0, str(project_root))
    os.chdir(project_root)
    import torch
    from nets.attention_model import set_decode_type
    from utils import load_model

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    depot_count = int(instance['depot_count'])
    customer_count = len(instance['coordinates']) - depot_count
    coordinates = normalize_coordinates(instance['coordinates'])
    virtual_depot = coordinates[:depot_count].mean(axis=0, keepdims=True)
    model_input = np.concatenate((virtual_depot, coordinates[depot_count:]), axis=0)
    model, _ = load_model(str(checkpoint), agent_num=depot_count)
    model.agent_num = depot_count
    model.agent_per = torch.arange(depot_count, device=device)[None]
    model.to(device).eval()
    set_decode_type(model, 'greedy')
    with torch.inference_mode():
        _, _, route = model(
            torch.as_tensor(model_input, dtype=torch.float32, device=device)[None],
            return_pi=True,
        )
        sequence = route[0].detach().cpu().tolist()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    virtual_assignment = assignment_from_multidepot_sequence(
        sequence,
        depot_count,
        customer_count,
    )
    groups = [
        [
            customer_index
            for customer_index, virtual_depot in enumerate(virtual_assignment)
            if virtual_depot == group_index
        ]
        for group_index in range(depot_count)
    ]
    assignment, group_to_depot = match_groups_to_depots(
        groups,
        instance,
        customer_index_base=0,
    )
    write_partition_prediction(
        args.output.resolve(),
        method='dpn',
        instance_id=instance['instance_id'],
        assignment=assignment,
        started_at=started_at,
        seed=args.seed,
        metadata={
            'checkpoint': str(checkpoint),
            'checkpoint_provenance': 'E2 target-scene retraining required',
            'native_objective': 'min-max mTSP',
            'group_to_depot': group_to_depot,
            'uses_directed_truck_distance': 'only for deterministic group-to-depot alignment',
            'uses_drone_features': False,
            'device': str(device),
        },
    )
    return assignment


def main():
    """解析统一参数并运行 DPN 适配器。"""

    args = build_common_parser(__doc__).parse_args()
    run_adapter(args)


if __name__ == '__main__':
    main()
