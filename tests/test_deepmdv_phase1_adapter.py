"""DeepMDV 第一阶段适配器的独立协议测试。"""

from pathlib import Path
import sys
import unittest

import numpy as np


ADAPTER_ROOT = Path(__file__).resolve().parents[1] / "scripts" / "phase1_adapters"
if str(ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTER_ROOT))

from deepmdv_adapter import build_model_arrays, select_checkpoint


class DeepMDVPhase1AdapterTest(unittest.TestCase):
    """检查尺度选择和无容量输入转换，不依赖 DeepMDV 的外部环境。"""

    def test_checkpoint_selection_uses_nearest_available_customer_scale(self) -> None:
        """50/100 客户使用 n100，150 客户使用 n200 检查点。"""

        paper_root = Path("paper")
        self.assertEqual(
            select_checkpoint(paper_root, 50),
            paper_root / "pretrained" / "vrp_4_100",
        )
        self.assertEqual(
            select_checkpoint(paper_root, 100),
            paper_root / "pretrained" / "vrp_4_100",
        )
        self.assertEqual(
            select_checkpoint(paper_root, 150),
            paper_root / "pretrained" / "vrp_4_200",
        )

    def test_model_arrays_keep_five_depots_and_remove_capacity_constraint(self) -> None:
        """五仓库与客户顺序保持不变，统一需求总和为一。"""

        coordinates = np.asarray(
            [[float(index), float(index % 3)] for index in range(11)],
            dtype=np.float32,
        )
        instance = {
            "coordinates": coordinates,
            "depot_count": 5,
        }
        depots, customers, demands = build_model_arrays(instance)

        self.assertEqual(depots.shape, (5, 2))
        self.assertEqual(customers.shape, (6, 2))
        self.assertEqual(demands.shape, (6,))
        self.assertAlmostEqual(float(demands.sum()), 1.0, places=6)
        self.assertTrue(np.all(depots >= 0.0) and np.all(depots <= 1.0))
        self.assertTrue(np.all(customers >= 0.0) and np.all(customers <= 1.0))


if __name__ == "__main__":
    unittest.main()
