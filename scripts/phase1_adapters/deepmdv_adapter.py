"""使用 DeepMDV 的序贯多仓库解码器生成 MA-FSTSP 客户划分。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from common import (
    build_common_parser,
    load_partition_instance,
    normalize_coordinates,
    seed_everything,
    write_partition_prediction,
)


def select_checkpoint(paper_root, customer_count, explicit_checkpoint=None):
    """
    选择最接近当前客户规模的 DeepMDV 四仓库预训练检查点。

    输入：论文仓库、客户数和可选显式检查点。
    输出：检查点目录或文件路径。
    逻辑：50/100 客户使用 n=100，150 客户使用 n=200；五仓库属于仓库数外泛化。
    """

    paper_root = Path(paper_root)
    if explicit_checkpoint is not None:
        checkpoint = Path(explicit_checkpoint)
        if not checkpoint.is_absolute():
            checkpoint = paper_root / checkpoint
        return checkpoint
    pretrained_size = 100 if int(customer_count) <= 100 else 200
    return paper_root / "pretrained" / f"vrp_4_{pretrained_size}"


def build_model_arrays(instance):
    """
    把统一实例转换为 DeepMDV 的坐标、仓库和无容量需求数组。

    输入：common.load_partition_instance 返回的字典。
    输出：仓库坐标、客户坐标和客户需求三个 float32 数组。
    逻辑：DeepMDV 不接受路网矩阵；所有客户总需求缩放为一，表示当前场景没有容量约束。
    """

    normalized = normalize_coordinates(instance["coordinates"])
    depot_count = int(instance["depot_count"])
    depots = normalized[:depot_count]
    customers = normalized[depot_count:]
    demands = np.full(
        customers.shape[0],
        1.0 / float(customers.shape[0]),
        dtype=np.float32,
    )
    return depots, customers, demands


def run_adapter(args):
    """
    执行一次 DeepMDV 五仓库划分推理。

    输入：统一适配器参数与 DeepMDV 专用解码参数。
    输出：写入统一 prediction.json，并返回客户仓库归属列表。
    逻辑：加载真实预训练网络，以贪心方式解码客户—仓库事件，不调用其簇内 TSP 成本。
    """

    started_at = time.perf_counter()
    paper_root = args.paper_root.resolve()
    instance_path = args.instance.resolve()
    output_path = args.output.resolve()
    instance = load_partition_instance(instance_path)
    seed_everything(args.seed)

    depots, customers, demands = build_model_arrays(instance)
    checkpoint = select_checkpoint(
        paper_root,
        customers.shape[0],
        args.checkpoint,
    )
    if not checkpoint.exists():
        raise FileNotFoundError(f"找不到 DeepMDV 检查点：{checkpoint}")

    # DeepMDV 使用从仓库根目录解析的历史相对路径，切换目录后再导入原论文模块。
    sys.path.insert(0, str(paper_root))
    os.chdir(paper_root)
    import torch
    from utils import load_model

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, checkpoint_args = load_model(str(checkpoint))
    model.to(device)
    model.eval()
    model.set_decode_type("greedy")
    model.set_k_value(max(1, int(round(customers.shape[0] * args.k_percent / 100.0))))

    model_input = {
        "depot": torch.from_numpy(depots)[None, ...].to(device),
        "loc": torch.from_numpy(customers)[None, ...].to(device),
        "demand": torch.from_numpy(demands)[None, ...].to(device),
    }
    with torch.no_grad():
        assignment_tensor = model(model_input, return_assignment=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    assignment = assignment_tensor[0].detach().cpu().tolist()

    write_partition_prediction(
        output_path,
        method="deepmdv",
        instance_id=instance["instance_id"],
        assignment=assignment,
        started_at=started_at,
        seed=args.seed,
        metadata={
            "checkpoint": str(checkpoint),
            "checkpoint_customer_size": int(checkpoint_args.get("graph_size", 0)),
            "checkpoint_depot_count": int(checkpoint_args.get("depot_size", 0)),
            "target_depot_count": int(instance["depot_count"]),
            "decode_strategy": "greedy",
            "k_percent": float(args.k_percent),
            "native_input": "instance-normalized Euclidean coordinates",
            "capacity_adaptation": "uniform demands summing to one",
            "uses_directed_truck_distance": False,
            "uses_drone_features": False,
            "depot_generalization": "hard-coded 2/3/4 branches tensorized without new parameters",
            "device": str(device),
        },
    )
    return assignment


def main():
    """解析统一命令行参数并运行 DeepMDV 适配器。"""

    parser = build_common_parser(__doc__)
    parser.add_argument(
        "--k-percent",
        type=float,
        default=40.0,
        help="DeepMDV 局部候选客户比例，默认沿用论文示例的 40%%。",
    )
    args = parser.parse_args()
    run_adapter(args)


if __name__ == "__main__":
    main()
