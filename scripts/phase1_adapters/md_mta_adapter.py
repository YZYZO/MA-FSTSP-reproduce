"""使用 MD-MTA 多仓库注意力模型生成 MA-FSTSP 客户划分。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from common import (
    assignment_from_multidepot_sequence,
    build_common_parser,
    load_partition_instance,
    normalize_coordinates,
    seed_everything,
    write_partition_prediction,
)


def run_adapter(args):
    """
    使用用户提供的 MD-MTA 检查点执行五仓库贪心解码。

    输入：统一实例与显式 --checkpoint；仓库未发布官方预训练权重。
    输出：统一 prediction.json 和客户仓库归属。
    逻辑：E1 资源预检会跳过无权重状态，E2 重训产出权重后本入口可直接复用。
    """

    if args.checkpoint is None:
        raise FileNotFoundError('MD-MTA 没有官方预训练权重；请在 E2 重训后通过 --checkpoint 指定权重。')
    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    checkpoint = Path(args.checkpoint)
    checkpoint = checkpoint if checkpoint.is_absolute() else paper_root / checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(f'找不到 MD-MTA 检查点：{checkpoint}')
    instance = load_partition_instance(args.instance.resolve())
    seed_everything(args.seed)

    module_root = paper_root / 'MDVRP'
    sys.path.insert(0, str(paper_root))
    sys.path.insert(0, str(module_root))
    os.chdir(module_root)
    import torch
    from MDVRP_EnvEval import MDVRPEnvEval
    from MDVRP_Model import MDVRPModel

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    depot_count = int(instance['depot_count'])
    customer_count = len(instance['coordinates']) - depot_count
    mt_size = customer_count + depot_count - 1
    env_params = {
        'customer_size': customer_count,
        'mt_size': mt_size,
        'depot_size': depot_count,
        'capacity': customer_count,
        'demand_min': 1,
        'demand_max': 1,
        'load_path': '',
        'synthetic_dataset': True,
        'sample': False,
        'device': device,
    }
    model_params = {
        'embedding_dim': 256,
        'sqrt_embedding_dim': 256 ** 0.5,
        'encoder_layer_num': 6,
        'qkv_dim': 16,
        'head_num': 16,
        'clip': 10,
        'ff_hidden_dim': 512,
        'sample': False,
    }
    env = MDVRPEnvEval(**env_params)
    model = MDVRPModel(**model_params).to(device)
    payload = torch.load(checkpoint, map_location=device)
    model.load_state_dict(payload.get('model_state_dict', payload), strict=True)
    model.eval()

    coordinates = normalize_coordinates(instance['coordinates'])
    depots = torch.as_tensor(coordinates[:depot_count], device=device)[None]
    customers = torch.as_tensor(coordinates[depot_count:], device=device)[None]
    demands = torch.full((1, customer_count), 1.0 / customer_count, device=device)
    env.batch_size = 1
    env.depot_customer_x_y = torch.cat((depots, customers), dim=1)
    env.depot_customer_demand = torch.cat(
        (torch.zeros((1, depot_count), device=device), demands), dim=1
    )
    env.batch_idx = torch.arange(1, device=device)[:, None].expand(1, mt_size)
    env.mt_idx = torch.arange(mt_size, device=device)[None]
    env.reset_state.depot_x_y = depots
    env.reset_state.customer_x_y = customers
    env.reset_state.customer_demand = demands
    env.reset_state.depot_size = depot_count
    env.reset_state.customer_size = customer_count
    env.reset_state.mt_size = mt_size
    env.reset_state.capacity = customer_count
    env.step_state.batch_idx = env.batch_idx
    env.step_state.mt_idx = env.mt_idx

    with torch.inference_mode():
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

    assignment = assignment_from_multidepot_sequence(sequence, depot_count, customer_count)
    write_partition_prediction(
        args.output.resolve(),
        method='md_mta',
        instance_id=instance['instance_id'],
        assignment=assignment,
        started_at=started_at,
        predicted_objective=-float(reward[0, best_index].item()),
        seed=args.seed,
        metadata={
            'checkpoint': str(checkpoint),
            'checkpoint_provenance': 'E2 target-scene retraining required',
            'uses_directed_truck_distance': False,
            'uses_drone_features': False,
            'device': str(device),
        },
    )
    return assignment


def main():
    """解析统一参数并运行 MD-MTA 适配器。"""

    args = build_common_parser(__doc__).parse_args()
    run_adapter(args)


if __name__ == '__main__':
    main()
