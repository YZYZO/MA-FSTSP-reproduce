"""七方法校正实验精确实例选择的独立测试。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from scripts.run_seven_method_scale_pilot import select_exact_test_instances


class SevenMethodInstanceOverrideTest(unittest.TestCase):
    """验证精确选择不会绕过严格测试集身份。"""

    def test_selection_preserves_requested_order_and_groups_by_size(self):
        """指定身份应保持运行顺序，并按实际客户规模建立报告分组。"""

        instances = {
            'fifty': SimpleNamespace(instance_id='fifty', cities=tuple(range(50))),
            'large_b': SimpleNamespace(instance_id='large_b', cities=tuple(range(150))),
            'large_a': SimpleNamespace(instance_id='large_a', cities=tuple(range(150))),
        }
        selected = select_exact_test_instances(
            instances,
            {'fifty', 'large_a', 'large_b'},
            ['large_b', 'large_a'],
        )
        self.assertEqual(
            [instance.instance_id for instance in selected[150]],
            ['large_b', 'large_a'],
        )

    def test_selection_rejects_non_test_instance(self):
        """训练或验证实例不能通过精确身份入口进入正式复核。"""

        instances = {
            'train_item': SimpleNamespace(instance_id='train_item', cities=tuple(range(50))),
        }
        with self.assertRaisesRegex(ValueError, '严格测试集'):
            select_exact_test_instances(instances, set(), ['train_item'])


if __name__ == '__main__':
    unittest.main()
