"""检查单个第一阶段论文环境的依赖与可选 CUDA 实算。"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from importlib import metadata
from pathlib import Path


# 每种方法只检查会直接参与适配器执行的核心依赖，避免导入训练入口产生副作用。
METHOD_IMPORTS: dict[str, tuple[str, ...]] = {
    "deepmdv": ("torch", "numpy", "scipy", "tqdm"),
    "filmmed": ("torch", "numpy", "tensordict", "torchrl"),
    "glop": ("torch", "torch_scatter", "torch_sparse", "torch_geometric"),
    "hlgp": ("torch", "numpy", "entmax", "tensorboardX"),
    "md_mta": ("torch", "numpy", "pandas"),
    "ncc": ("torch", "torch_geometric", "torch_kmeans", "pytorch_lightning"),
    "dpn": ("torch", "numpy", "scipy", "tsplib95"),
    "udc": ("torch", "torch_geometric", "networkx", "pandas"),
    "parco": ("torch", "tensordict", "torchrl", "rl4co", "parco"),
    "rrnco": ("torch", "tensordict", "torchrl", "rl4co", "rrnco"),
}


def build_parser() -> argparse.ArgumentParser:
    """构造环境检查参数；输入来自命令行，输出解析器。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=tuple(METHOD_IMPORTS))
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--cuda-smoke", action="store_true")
    return parser


def distribution_version(module_name: str) -> str | None:
    """
    查询导入模块对应的软件包版本。

    输入：Python 模块名；输出：版本字符串或空值。
    逻辑：兼容模块名下划线与软件包名连字符不一致的常见情况。
    """

    candidates = (module_name, module_name.replace("_", "-"))
    for candidate in candidates:
        try:
            return metadata.version(candidate)
        except metadata.PackageNotFoundError:
            continue
    return None


def configure_repository_path(method: str, repository: Path) -> None:
    """
    把论文仓库加入当前环境的模块搜索路径。

    输入：方法标识与仓库根目录；输出：更新后的 sys.path。
    逻辑：DPN、UDC 位于 NCO_code 子目录，其余方法直接使用仓库根目录。
    """

    if method == "dpn":
        repository = repository / "single_objective" / "DPN-minmaxVRP-master"
    elif method == "udc":
        repository = repository / "single_objective" / "UDC-Large-scale-CO-master"
    sys.path.insert(0, str(repository.resolve()))


def run_cuda_smoke(torch_module: object) -> dict[str, object]:
    """
    在当前可见 GPU 上执行一次极小矩阵乘法。

    输入：已经导入的 torch 模块；输出：设备、架构与有限数值信息。
    逻辑：显式同步 CUDA，确保测试覆盖真实内核而不只是驱动探测。
    """

    torch = torch_module
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境没有检测到可用 CUDA 设备")
    left = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
    result = left @ left.T
    torch.cuda.synchronize()
    return {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "supported_arches": list(torch.cuda.get_arch_list()),
        "result_sum": float(result.sum().item()),
    }


def main() -> None:
    """导入方法核心依赖，打印可供安装器记录的 JSON 检查结果。"""

    args = build_parser().parse_args()
    configure_repository_path(args.method, args.repository)

    # 导入结果同时保存模块对象与版本，CUDA 测试直接复用 torch，避免二次初始化。
    imported_modules: dict[str, object] = {}
    versions: dict[str, str | None] = {}
    for module_name in METHOD_IMPORTS[args.method]:
        imported_modules[module_name] = importlib.import_module(module_name)
        versions[module_name] = distribution_version(module_name)

    torch = imported_modules["torch"]
    if args.method == "ncc":
        # CUDA 11.3 的 NVRTC 不认识 RTX 4090 的 sm_89，必须使用 CUDA 11.8 以上构建。
        cuda_parts = tuple(int(part) for part in str(torch.version.cuda).split(".")[:2])
        if cuda_parts < (11, 8):
            raise RuntimeError(
                f"NCC 需要支持 RTX 4090 的 CUDA 构建，当前仅为 {torch.version.cuda}"
            )
        # NCC 编码器直接依赖旧版 PyG 的 Graph Multiset Transformer SAB 接口。
        gmt_module = importlib.import_module("torch_geometric.nn.aggr.gmt")
        if not hasattr(gmt_module, "SAB"):
            raise RuntimeError("NCC 所需的 torch_geometric.nn.aggr.gmt.SAB 不存在")
    result: dict[str, object] = {
        "method": args.method,
        "python": sys.version.split()[0],
        "packages": versions,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "status": "ok",
    }
    if args.cuda_smoke:
        result["cuda_smoke"] = run_cuda_smoke(torch)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
