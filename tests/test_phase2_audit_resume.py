"""Phase 2 稳定性审计断点身份的独立测试。"""

from __future__ import annotations

import unittest

from scripts.run_phase2_determinism_audit import completed_trial_keys


class Phase2AuditResumeTest(unittest.TestCase):
    """验证成功和失败记录都能在恢复时稳定跳过。"""

    def test_completed_keys_include_success_and_recorded_failure(self):
        """已落盘失败是有效审计结果，不能在每次恢复时无限重试。"""

        trials = [
            {
                'instance_id': 'case_a',
                'configuration': 'single_120',
                'repeat_index': 1,
                'success': True,
            },
            {
                'instance_id': 'case_a',
                'configuration': 'single_120',
                'repeat_index': 2,
                'success': False,
            },
        ]
        self.assertEqual(
            completed_trial_keys(trials),
            {
                ('case_a', 'single_120', 1),
                ('case_a', 'single_120', 2),
            },
        )


if __name__ == '__main__':
    unittest.main()
