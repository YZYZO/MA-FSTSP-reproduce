"""定义第一阶段 E1 冒烟实验所需的论文权重与运行资格。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class E1AssetSpec:
    """
    描述一种论文方法在 E1 中的权重和运行状态。

    输入：方法标识、仓库、相对权重、是否可运行及说明。
    输出：供资源预检和服务器编排共用的不可变配置。
    逻辑：没有官方权重或原生规模不兼容的方法显式跳过，不生成随机预测。
    """

    key: str
    repository: str
    checkpoint: str | None
    runnable: bool
    adaptation: str
    unavailable_reason: str | None = None
    support_files: tuple[str, ...] = ()

    def checkpoint_path(self, dev_root: Path) -> Path | None:
        """把相对权重位置解析为服务器或本地开发目录下的绝对路径。"""

        if self.checkpoint is None:
            return None
        return Path(dev_root) / self.repository / self.checkpoint

    def support_paths(self, dev_root: Path) -> tuple[Path, ...]:
        """把方法运行所需的辅助文件解析为论文仓库下的绝对路径。"""

        repository_root = Path(dev_root) / self.repository
        return tuple(repository_root / relative for relative in self.support_files)


E1_ASSETS: tuple[E1AssetSpec, ...] = (
    E1AssetSpec(
        'deepmdv',
        'DeepMDV',
        'pretrained/vrp_4_100/epoch-98.pt',
        True,
        '原生多仓库序贯解码，四仓库权重外推到五仓库',
        support_files=(
            'tsp_solver/pre_trained/tsp_10/args.json',
            'tsp_solver/pre_trained/tsp_10/epoch-99.pt',
        ),
    ),
    E1AssetSpec(
        'filmmed',
        'FiLMMeD',
        'MTPOMO/checkpoints/MDVRP50/checkpoint-300.pt',
        True,
        'FiLMMeD-MTPOMO 多仓库解码',
    ),
    E1AssetSpec(
        'glop',
        'GLOP',
        'pretrained/Partitioner/cvrp/cvrp-1000.pt',
        True,
        'GLOP 全局 CVRP 分区后匹配真实仓库',
    ),
    E1AssetSpec(
        'hlgp',
        'hlgp_cvrp',
        'pretrained/hlgp_rl/best-model.pth',
        True,
        'HLGP 全局分区策略；E1 不运行局部边界修复',
    ),
    E1AssetSpec(
        'md_mta',
        'MD_MTA',
        None,
        False,
        '原生多仓库注意力解码入口已接通',
        '作者仓库没有发布预训练权重，进入 E2 目标场景重训',
    ),
    E1AssetSpec(
        'ncc',
        'NCC',
        (
            'outputs/final/ccp_200/gnn_pool_pointwise/'
            '2023-01-09_11-19-49_057495/checkpoints/'
            'epoch=198_val_acc=0.9858.ckpt'
        ),
        True,
        'NCC 五簇约束聚类后匹配真实仓库',
    ),
    E1AssetSpec(
        'dpn',
        'NCO_code',
        None,
        False,
        'DPN 五智能体 min-max mTSP 解码入口已接通',
        '作者仓库没有发布预训练权重，进入 E2 目标场景重训',
    ),
    E1AssetSpec(
        'udc',
        'NCO_code',
        None,
        False,
        'UDC 分治框架保留统一入口',
        '官方分区权重固定 100 邻居且训练于 500/1000 节点，E2 改为可变邻域后重训',
    ),
    E1AssetSpec(
        'parco',
        'parco',
        'checkpoints/hcvrp/parco.ckpt',
        True,
        'PARCO 五智能体异仓库并行解码',
    ),
    E1AssetSpec(
        'rrnco',
        'real-routing-nco',
        'checkpoints/atsp/epoch_199.ckpt',
        True,
        'RRNCO 有向道路矩阵回路，以仓库节点分隔客户组',
    ),
)

E1_ASSET_BY_KEY = {spec.key: spec for spec in E1_ASSETS}
