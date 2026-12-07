"""使用 FiLMMeD-MTPOMO 的多仓库解码器生成 MA-FSTSP 客户划分。"""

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
    normalize_coordinates,
    seed_everything,
    write_partition_prediction,
)


def select_checkpoint(paper_root, customer_count, explicit_checkpoint=None):
    """
    选择 FiLMMeD 官方 MTPOMO-MDVRP 检查点。

    输入：论文仓库、客户数和可选显式检查点。
    输出：checkpoint-300.pt 路径。
    逻辑：50 客户使用 MDVRP50，其余规模使用最接近的 MDVRP100。
    """

    if explicit_checkpoint is not None:
        checkpoint = Path(explicit_checkpoint)
        return checkpoint if checkpoint.is_absolute() else Path(paper_root) / checkpoint
    size = 50 if int(customer_count) <= 50 else 100
    return (
        Path(paper_root)
        / 'MTPOMO'
        / 'checkpoints'
        / f'MDVRP{size}'
        / 'checkpoint-300.pt'
    )


def run_adapter(args):
    """
    加载 FiLMMeD 官方权重并执行一次五仓库贪心解码。

    输入：统一实例、论文仓库、输出路径、随机种子和可选检查点。
    输出：统一 prediction.json 与客户仓库归属列表。
    逻辑：保留论文的 FiLM 条件编码和 POMO 解码，容量设为不约束当前问题。
    """

    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    instance = load_partition_instance(args.instance.resolve())
    seed_everything(args.seed)
    depot_count = int(instance['depot_count'])
    customer_count = len(instance['coordinates']) - depot_count
    checkpoint = select_checkpoint(paper_root, customer_count, args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f'找不到 FiLMMeD 检查点：{checkpoint}')

    backend_root = paper_root / 'MTPOMO'
    sys.path.insert(0, str(paper_root))
    sys.path.insert(0, str(backend_root))
    os.chdir(backend_root)
    import torch
    from MDVRPEnv import MDVRPEnv
    from VRPModel import VRPModel

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        # 原仓库中的环境张量不显式传 device，因此沿用其官方评估设置。
        torch.set_default_tensor_type('torch.cuda.FloatTensor')

    model_params = {
        'embedding_dim': 128,
        'sqrt_embedding_dim': 128 ** 0.5,
        'encoder_layer_num': 6,
        'qkv_dim': 16,
        'head_num': 8,
        'logit_clipping': 10,
        'ff_hidden_dim': 512,
        'eval_type': 'argmax',
        'norm': 'instance',
        'use_film': True,
    }
    env_params = {
        'problem_type': 'MDVRP',
        'problem_size': customer_count,
        'pomo_size': customer_count + depot_count - 1,
        'depot_size': depot_count,
        'depot_trick': False,
        'num_virtual_depots': depot_count,
    }
    model = VRPModel(**model_params).to(device)
    checkpoint_payload = torch.load(checkpoint, map_location=device)
    model.load_state_dict(checkpoint_payload['model_state_dict'], strict=True)
    model.eval()
    env = MDVRPEnv(**env_params)

    coordinates = normalize_coordinates(instance['coordinates'])
    depots = torch.as_tensor(coordinates[:depot_count], device=device)[None]
    customers = torch.as_tensor(coordinates[depot_count:], device=device)[None]
    demands = torch.full(
        (1, customer_count),
        1.0 / max(1, customer_count),
        device=device,
    )
    zeros = torch.zeros((1, customer_count), device=device)
    problems = (
        depots,
        customers,
        demands,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        torch.zeros((1, 1), device=device),
    )

    with torch.inference_mode():
        env.load_problems(1, aug_factor=1, problems=problems)
        reset_state, _, _ = env.reset()
        model.pre_forward(reset_state)
        state, reward, done = env.pre_step()
        while not done:
            selected, _ = model(state)
            state, reward, done = env.step(selected)
        best_index = int(reward[0].argmax().item())
        sequence = env.selected_node_list[0, best_index].detach().cpu().tolist()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    assignment = assignment_from_multidepot_sequence(
        sequence,
        depot_count,
        customer_count,
    )
    write_partition_prediction(
        args.output.resolve(),
        method='filmmed',
        instance_id=instance['instance_id'],
        assignment=assignment,
        started_at=started_at,
        predicted_objective=-float(reward[0, best_index].item()),
        seed=args.seed,
        metadata={
            'checkpoint': str(checkpoint),
            'backend': 'MTPOMO-MDVRP',
            'decode_strategy': 'greedy POMO',
            'native_input': 'instance-normalized Euclidean coordinates',
            'capacity_adaptation': 'uniform demands summing to one',
            'uses_directed_truck_distance': False,
            'uses_drone_features': False,
            'target_depot_count': depot_count,
            'device': str(device),
        },
    )
    return assignment


def main():
    """解析统一参数并运行 FiLMMeD 第一阶段适配器。"""

    args = build_common_parser(__doc__).parse_args()
    run_adapter(args)


if __name__ == '__main__':
    main()
