"""使用 PARCO 并行多智能体策略生成 MA-FSTSP 客户划分。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from common import (
    assignment_from_parallel_actions,
    build_common_parser,
    load_partition_instance,
    normalize_coordinates,
    seed_everything,
    write_partition_prediction,
)


def select_checkpoint(paper_root, explicit_checkpoint=None):
    """返回显式检查点或 PARCO 官方 HCVRP 权重。"""

    if explicit_checkpoint is not None:
        checkpoint = Path(explicit_checkpoint)
        return checkpoint if checkpoint.is_absolute() else Path(paper_root) / checkpoint
    return Path(paper_root) / 'checkpoints' / 'hcvrp' / 'parco.ckpt'


def run_adapter(args):
    """
    运行 PARCO 五智能体并行解码并提取每个智能体服务的客户。

    输入：统一实例与官方 HCVRP 检查点。
    输出：统一 prediction.json 和客户仓库归属。
    逻辑：环境原生支持每个智能体不同仓库；容量设为客户总数以去除额外容量约束。
    """

    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    instance = load_partition_instance(args.instance.resolve())
    seed_everything(args.seed)
    checkpoint = select_checkpoint(paper_root, args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f'找不到 PARCO 检查点：{checkpoint}')

    sys.path.insert(0, str(paper_root))
    os.chdir(paper_root)
    import torch
    from tensordict import TensorDict
    from parco.envs import HCVRPEnv
    from parco.models import PARCORLModule

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    depot_count = int(instance['depot_count'])
    customer_count = len(instance['coordinates']) - depot_count
    coordinates = normalize_coordinates(instance['coordinates'])
    td = TensorDict(
        {
            'depot': torch.as_tensor(
                coordinates[:depot_count], dtype=torch.float32
            )[None],
            'locs': torch.as_tensor(
                coordinates[depot_count:], dtype=torch.float32
            )[None],
            'num_agents': torch.tensor([depot_count], dtype=torch.int64),
            'demand': torch.ones((1, customer_count), dtype=torch.float32),
            'capacity': torch.full(
                (1, depot_count), float(customer_count), dtype=torch.float32
            ),
            'speed': torch.ones((1, depot_count), dtype=torch.float32),
        },
        batch_size=[1],
    )
    model = PARCORLModule.load_from_checkpoint(
        str(checkpoint),
        map_location='cpu',
        strict=False,
    )
    policy = model.policy.to(device).eval()
    env = HCVRPEnv(check_solution=False)
    with torch.inference_mode():
        reset_state = env.reset(td).to(device)
        output = policy(
            reset_state,
            env,
            decode_type='greedy',
            return_actions=True,
        )
        actions = output['actions'][0].detach().cpu().numpy()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    assignment = assignment_from_parallel_actions(
        actions,
        depot_count,
        customer_count,
    )
    write_partition_prediction(
        args.output.resolve(),
        method='parco',
        instance_id=instance['instance_id'],
        assignment=assignment,
        started_at=started_at,
        predicted_objective=-float(output['reward'].reshape(-1)[0].item()),
        seed=args.seed,
        metadata={
            'checkpoint': str(checkpoint),
            'native_component': 'PARCO HCVRP parallel multi-agent policy',
            'agent_count': depot_count,
            'capacity_adaptation': 'each agent capacity equals customer count',
            'native_input': 'instance-normalized Euclidean coordinates',
            'uses_directed_truck_distance': False,
            'uses_drone_features': False,
            'device': str(device),
        },
    )
    return assignment


def main():
    """解析统一参数并运行 PARCO 第一阶段适配器。"""

    args = build_common_parser(__doc__).parse_args()
    run_adapter(args)


if __name__ == '__main__':
    main()
