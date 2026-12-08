"""使用 RRNCO 的非对称道路矩阵策略生成 MA-FSTSP 客户划分。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from common import (
    build_common_parser,
    load_partition_instance,
    load_trusted_lightning_checkpoint,
    normalize_coordinates,
    normalize_distance_matrix,
    seed_everything,
    write_partition_prediction,
)


def select_checkpoint(paper_root, explicit_checkpoint=None):
    """返回显式检查点或 RRNCO 官方 ATSP 权重。"""

    if explicit_checkpoint is not None:
        checkpoint = Path(explicit_checkpoint)
        return checkpoint if checkpoint.is_absolute() else Path(paper_root) / checkpoint
    return Path(paper_root) / 'checkpoints' / 'atsp' / 'epoch_199.ckpt'


def tour_to_depot_assignment(tour, depot_count, customer_count):
    """
    将含五个仓库分隔符的循环 ATSP 路线转换为客户归属。

    输入：全节点循环顺序、仓库数与客户数。
    输出：按客户原顺序排列的仓库下标。
    逻辑：从路线中的第一个仓库开始循环扫描，客户归于最近经过的仓库。
    """

    tour = [int(value) for value in tour]
    start = next(index for index, value in enumerate(tour) if value < depot_count)
    ordered = tour[start:] + tour[:start]
    assignment = np.full(customer_count, -1, dtype=np.int64)
    current_depot = ordered[0]
    for node in ordered:
        if node < depot_count:
            current_depot = node
        else:
            assignment[node - depot_count] = current_depot
    if np.any(assignment < 0):
        raise RuntimeError('RRNCO 循环路线没有覆盖全部客户。')
    return assignment.tolist()


def run_adapter(args):
    """
    在完整有向道路矩阵上运行 RRNCO ATSP 策略，并用仓库节点切分客户。

    输入：统一实例和 RRNCO 官方 ATSP 检查点。
    输出：统一 prediction.json 与客户仓库归属。
    逻辑：五个真实仓库作为循环中的分隔节点；该迁移保留道路非对称性但不显式使用无人机信息。
    """

    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    instance = load_partition_instance(args.instance.resolve())
    seed_everything(args.seed)
    checkpoint = select_checkpoint(paper_root, args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f'找不到 RRNCO 检查点：{checkpoint}')

    sys.path.insert(0, str(paper_root))
    os.chdir(paper_root)
    import torch
    from tensordict import TensorDict
    from rrnco.envs.atsp import ATSPEnv
    from rrnco.models import RRNet

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    depot_count = int(instance['depot_count'])
    customer_count = len(instance['coordinates']) - depot_count
    coordinates = normalize_coordinates(instance['coordinates'])
    distance_matrix, distance_scale = normalize_distance_matrix(
        instance['truck_distance']
    )
    td = TensorDict(
        {
            'locs': torch.as_tensor(coordinates, dtype=torch.float32)[None],
            'distance_matrix': torch.as_tensor(
                distance_matrix, dtype=torch.float32
            )[None],
        },
        batch_size=[1],
    )
    env = ATSPEnv(generator_params={'num_loc': len(coordinates)}, normalize=True)
    model = load_trusted_lightning_checkpoint(
        RRNet,
        checkpoint,
        map_location='cpu',
        strict=False,
        load_baseline=False,
    )
    policy = model.policy.to(device).eval()
    with torch.inference_mode():
        initial_state = env.reset(td).to(device)
        starts = min(8, len(coordinates))
        output = policy(
            initial_state,
            env,
            phase='test',
            calc_reward=True,
            return_actions=True,
            decode_type='multistart_greedy',
            num_starts=starts,
        )
        best_index = int(output['reward'].argmax().item())
        tour = output['actions'][best_index].detach().cpu().tolist()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    assignment = tour_to_depot_assignment(tour, depot_count, customer_count)
    write_partition_prediction(
        args.output.resolve(),
        method='rrnco',
        instance_id=instance['instance_id'],
        assignment=assignment,
        started_at=started_at,
        predicted_objective=(
            -float(output['reward'][best_index].item()) * float(distance_scale)
        ),
        seed=args.seed,
        metadata={
            'checkpoint': str(checkpoint),
            'native_component': 'RRNCO ATSP asymmetric matrix policy',
            'adaptation': 'five depot nodes act as cyclic route separators',
            'num_starts': starts,
            'distance_scale': float(distance_scale),
            'uses_directed_truck_distance': True,
            'uses_drone_features': False,
            'device': str(device),
        },
    )
    return assignment


def main():
    """解析统一参数并运行 RRNCO 第一阶段适配器。"""

    args = build_common_parser(__doc__).parse_args()
    run_adapter(args)


if __name__ == '__main__':
    main()
