"""GANCP 一次性定时状态采集器的独立测试。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.capture_gancp_run_status import inspect_process


class TestOneShotStatusMonitor(unittest.TestCase):
    """验证采集器只生成一次可读快照并识别目标进程。"""

    def test_monitor_captures_current_process_and_saved_state(self):
        """
        用当前测试进程模拟正在运行的长实验。

        输入：当前 Python PID、一个阶段状态 JSON 和过去的检查时刻。
        输出：断言快照识别进程存活并保留阶段状态。
        逻辑：过去的时刻使测试无需等待，同时覆盖真实采集路径。
        """

        project_root = Path(__file__).resolve().parents[1]
        monitor_script = project_root / 'scripts' / 'capture_gancp_run_status.py'
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_root = Path(temporary_directory)
            state_path = temporary_root / 'run_state.json'
            snapshot_path = temporary_root / 'snapshot.json'
            state_path.write_text(
                json.dumps({'status': 'training_surrogate', 'sample_count': 700}),
                encoding='utf-8',
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(monitor_script),
                    '--process-id',
                    str(os.getpid()),
                    '--state-path',
                    str(state_path),
                    '--snapshot-path',
                    str(snapshot_path),
                    '--check-at',
                    '2000-01-01T00:00:00',
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

            with snapshot_path.open('r', encoding='utf-8') as handle:
                snapshot = json.load(handle)

            self.assertTrue(snapshot['process_alive'])
            self.assertEqual(snapshot['process_id'], os.getpid())
            self.assertEqual(snapshot['state']['status'], 'training_surrogate')
            self.assertIsNone(snapshot['state_read_error'])

    def test_process_probe_rejects_missing_pid(self):
        """
        用超出常见进程范围的 PID 验证不存在分支。

        输入：整数上界附近的进程 ID。
        输出：存活标志为假并带有系统错误信息。
        逻辑：与当前进程存活测试配对，覆盖监测快照的两种句柄状态。
        """

        status = inspect_process(2_147_483_647)
        self.assertFalse(status['process_alive'])
        self.assertIsNotNone(status['process_check_error'])


if __name__ == '__main__':
    unittest.main()
