"""十种论文方法统一第一阶段实验协议的独立测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.phase1_partition_benchmark import (
    METHOD_BY_KEY,
    PHASE1_METHODS,
    PartitionInstance,
    PartitionPrediction,
    build_adapter_command,
    build_mst_assignment,
    evaluate_prediction,
)


class _FakeModel:
    """提供实例导出和 MST 分组测试所需的最小主论文模型接口。"""

    def __init__(self):
        # 图坐标故意只使用主仓库规范化后的 pos 字段，覆盖真实数据格式。
        self.graph = SimpleNamespace(nodes={
            10: {'pos': [0.0, 0.0]},
            20: {'pos': [1.0, 0.0]},
            30: {'pos': [0.0, 1.0]},
            40: {'pos': [1.0, 1.0]},
            50: {'pos': [2.0, 1.0]},
        })
        self.depots = [10, 20]
        self.cities = [30, 40, 50]
        nodes = self.depots + self.cities
        self.distance = {
            'truck': {
                start: {
                    end: float((start // 10) * 10 + end // 10)
                    for end in nodes
                }
                for start in nodes
            },
            'drone': {
                start: {end: float(abs(start - end)) for end in nodes}
                for start in nodes
            },
        }
        self.drone = 3
        self.limit = 1.5
        self.speed = 1.6
        self.theta = (0.5, 0.5)
        self.groups = {10: [], 20: []}

    def get_boundary_convex_sets(self, theta):
        """返回仅供测试 set_mst 调用的占位边界集合。"""

        return {'theta': theta}

    def set_mst(self, convex_sets):
        """模拟 MST 将两个客户交给首仓、一个客户交给次仓。"""

        self.groups = {10: [30, 50], 20: [40]}


class _FakeOracle:
    """记录传入划分并返回确定成本，隔离真实 Phase 2+3 的耗时。"""

    def evaluate(self, assignment):
        """返回分区下标和求和成本，供包装函数连线测试。"""

        return {
            'assignment': list(assignment),
            'cost': float(sum(assignment)),
            'groups': [],
        }


class TestPhase1PartitionBenchmark(unittest.TestCase):
    """验证统一协议能保留道路方向并隔离十个外部环境。"""

    def test_registry_contains_all_ten_independent_environments(self):
        """十个方法必须具有唯一标识，并覆盖当前本地复现清单。"""

        self.assertEqual(len(PHASE1_METHODS), 10)
        self.assertEqual(
            set(METHOD_BY_KEY),
            {'deepmdv', 'filmmed', 'glop', 'hlgp', 'md_mta', 'ncc', 'dpn', 'udc', 'parco', 'rrnco'},
        )
        self.assertEqual(METHOD_BY_KEY['rrnco'].conda_environment, 'real-routing-nco')

    def test_instance_round_trip_preserves_directed_truck_distance(self):
        """NPZ 往返后有向卡车矩阵不得被对称化或替换成欧氏距离。"""

        instance = PartitionInstance.from_model(_FakeModel(), 'test-i000')
        self.assertNotEqual(instance.truck_distance[0, 1], instance.truck_distance[1, 0])
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / 'instance.npz'
            instance.save(path)
            restored = PartitionInstance.load(path)
        np.testing.assert_array_equal(restored.truck_distance, instance.truck_distance)
        np.testing.assert_array_equal(restored.coordinates, instance.coordinates)
        self.assertEqual(restored.customer_count, 3)

    def test_prediction_allows_empty_depot_but_rejects_invalid_index(self):
        """全部客户分给一个仓库是合法解，越界仓库下标不是合法解。"""

        instance = PartitionInstance.from_model(_FakeModel(), 'test-i001')
        PartitionPrediction('ncc', 'test-i001', [0, 0, 0]).validate(instance)
        with self.assertRaisesRegex(ValueError, '仓库下标'):
            PartitionPrediction('ncc', 'test-i001', [0, 1, 2]).validate(instance)

    def test_mst_assignment_uses_original_customer_order(self):
        """MST 字典内的分组顺序不得改变统一输出向量的客户顺序。"""

        assignment = build_mst_assignment(_FakeModel())
        self.assertEqual(assignment, [0, 1, 0])

    def test_adapter_command_uses_method_specific_python(self):
        """外部命令必须使用论文环境解释器，而不是主仓库当前 Python。"""

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            python_path = root / 'conda' / 'envs' / 'ncc' / 'python.exe'
            python_path.parent.mkdir(parents=True)
            python_path.touch()
            command = build_adapter_command(
                METHOD_BY_KEY['ncc'],
                dev_root=root / 'dev',
                conda_root=root / 'conda',
                adapter_root=root / 'adapters',
                instance_path=root / 'instance.npz',
                output_path=root / 'prediction.json',
                seed=7,
            )
        self.assertEqual(command[0], str(python_path))
        self.assertIn(str(root / 'dev' / 'NCC'), command)
        self.assertEqual(command[-1], '7')

    def test_exact_evaluation_uses_shared_oracle_result(self):
        """最终记录必须来自统一 oracle，而不是论文方法自报的代理目标。"""

        instance = PartitionInstance.from_model(_FakeModel(), 'test-i002')
        prediction = PartitionPrediction(
            'glop',
            'test-i002',
            [1, 0, 1],
            predicted_objective=-999.0,
        )
        result = evaluate_prediction(_FakeOracle(), instance, prediction)
        self.assertEqual(result['cost'], 2.0)
        self.assertEqual(result['predicted_objective'], -999.0)


if __name__ == '__main__':
    unittest.main()
