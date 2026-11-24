"""七方法扩规模实验断点恢复缓存的独立测试。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from scripts.run_seven_method_scale_pilot import preload_instance_report_cache


def _group(depot_index: int, customers: list[int], cost: float) -> dict:
    """构造包含缓存键和真实成本的最小仓库组记录。"""

    return {
        'depot_index': depot_index,
        'customers': customers,
        'cost': cost,
    }


class SevenMethodResumeCacheTest(unittest.TestCase):
    """验证恢复后的方法继续使用中断前首次落盘的真实成本。"""

    def test_preload_keeps_first_cost_and_reports_conflict(self):
        """重复仓库组成本冲突时应保留首次值，并加载其余唯一仓库组。"""

        oracle = SimpleNamespace(group_cache={})
        instance = SimpleNamespace(cities=(10, 11, 12))
        instance_record = {
            'methods': {
                'first_method': {
                    'exact_validation': {
                        'candidates': [{
                            'groups': [_group(0, [10, 12], 4.0)],
                        }],
                    },
                },
                'second_method': {
                    'exact_validation': {
                        'candidates': [{
                            'groups': [
                                _group(0, [10, 12], 9.0),
                                _group(1, [11], 2.0),
                                _group(1, [999], 3.0),
                            ],
                        }],
                    },
                },
            },
        }

        diagnostics = preload_instance_report_cache(oracle, instance, instance_record)

        self.assertEqual(oracle.group_cache[(0, (0, 2))]['cost'], 4.0)
        self.assertEqual(oracle.group_cache[(1, (1,))]['cost'], 2.0)
        self.assertEqual(diagnostics['loaded_group_count'], 2)
        self.assertEqual(diagnostics['duplicate_group_count'], 1)
        self.assertEqual(diagnostics['conflicting_cost_count'], 1)
        self.assertEqual(diagnostics['unmapped_group_count'], 1)


if __name__ == '__main__':
    unittest.main()
