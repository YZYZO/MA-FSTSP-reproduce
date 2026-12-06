"""十环境 CUDA 批量检查脚本的独立静态测试。"""

from pathlib import Path
import unittest

from src.phase1_partition_benchmark import PHASE1_METHODS


class Phase1CudaVerificationScriptTest(unittest.TestCase):
    """检查 CUDA 实算脚本覆盖全部方法且不会启动训练。"""

    @classmethod
    def setUpClass(cls) -> None:
        """读取服务器 CUDA 检查脚本供全部测试共享。"""

        project_root = Path(__file__).resolve().parents[1]
        script_path = project_root / "scripts" / "server" / "verify_all_phase1_cuda.sh"
        cls.script = script_path.read_text(encoding="utf-8")

    def test_script_covers_every_method_and_environment(self) -> None:
        """统一注册表中的方法与环境名称必须全部出现。"""

        for method in PHASE1_METHODS:
            with self.subTest(method=method.key):
                self.assertIn(method.key, self.script)
                self.assertIn(method.conda_environment, self.script)

    def test_script_runs_real_cuda_smoke_without_training(self) -> None:
        """检查器必须触发真实 CUDA 运算，同时不得调用论文训练入口。"""

        self.assertIn("--cuda-smoke", self.script)
        self.assertIn("CUDA_VISIBLE_DEVICES", self.script)
        self.assertNotIn("train.py", self.script)


if __name__ == "__main__":
    unittest.main()
