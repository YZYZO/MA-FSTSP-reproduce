"""GANCP 试验入口参数连线的独立测试。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.run_gancp_cost_surrogate_pilot import _build_partition_evaluator


class TestRunnerEvaluatorWiring(unittest.TestCase):
    """验证搜索参数只传给分区评价器。"""

    @patch('scripts.run_gancp_cost_surrogate_pilot.SurrogatePartitionEvaluator')
    def test_access_ratio_is_passed_to_partition_evaluator(self, evaluator_class):
        """
        用轻量占位对象调用评价器构造辅助函数。

        输入：批量 8、CPU 和 2.0 可达性倍数。
        输出：断言评价器收到批量下限 32 以及正确的信任域参数。
        逻辑：该测试直接覆盖曾导致正式对照失败的参数连线位置。
        """

        arguments = SimpleNamespace(
            batch_size=8,
            device='cpu',
            max_access_ratio=2.0,
        )
        model = object()
        feature_builder = object()
        instance = object()

        _build_partition_evaluator(model, feature_builder, instance, arguments)

        evaluator_class.assert_called_once_with(
            model,
            feature_builder,
            instance,
            batch_size=32,
            device='cpu',
            max_access_ratio=2.0,
        )


if __name__ == '__main__':
    unittest.main()
