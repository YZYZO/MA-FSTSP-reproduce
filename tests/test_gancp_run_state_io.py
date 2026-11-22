"""GANCP 长实验状态文件写入接口的独立测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.run_gancp_cost_surrogate_pilot import _write_json


class TestAtomicRunStateWrite(unittest.TestCase):
    """验证状态更新完成后只暴露完整 JSON。"""

    def test_write_json_replaces_previous_state_and_removes_temporary_file(self):
        """
        连续写入两个状态并检查最终文件。

        输入：包含 NumPy 标量和路径的状态字典。
        输出：目标文件只包含第二次完整状态，且同目录临时文件不存在。
        逻辑：覆盖场景模拟长实验从训练阶段切换到搜索阶段。
        """

        with tempfile.TemporaryDirectory() as temporary_directory:
            state_path = Path(temporary_directory) / 'run_state.json'
            _write_json(state_path, {'status': 'training', 'epoch': np.int64(3)})
            _write_json(
                state_path,
                {
                    'status': 'search',
                    'output': Path('results/example'),
                    'scores': np.asarray([1.0, np.nan]),
                },
            )

            with state_path.open('r', encoding='utf-8') as handle:
                saved = json.load(handle)

            self.assertEqual(saved['status'], 'search')
            self.assertEqual(saved['output'], 'results\\example')
            self.assertEqual(saved['scores'], [1.0, None])
            self.assertFalse((state_path.parent / '.run_state.json.tmp').exists())


if __name__ == '__main__':
    unittest.main()
