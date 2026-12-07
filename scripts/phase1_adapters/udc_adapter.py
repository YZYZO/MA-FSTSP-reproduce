"""为 UDC 第一阶段迁移保留统一适配入口。"""

from common import build_common_parser


def main():
    """
    解析统一参数并阻止把原生超大规模权重误用于 E1 小实例。

    输入：标准适配器参数。
    输出：无；给出进入 E2 目标场景重训的明确原因。
    逻辑：官方 mTSP 分区器固定 100 邻居且训练于 500/1000 节点，直接补点会改变问题定义。
    """

    build_common_parser(__doc__).parse_args()
    raise RuntimeError(
        'UDC 官方分区器固定 100 邻居并训练于 500/1000 节点；'
        'E1 不用复制客户补点伪造兼容性，待 E2 改为可变邻域并在 MA-FSTSP 上重训。'
    )


if __name__ == '__main__':
    main()
