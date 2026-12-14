"""第一阶段服务器环境安装产物的独立静态测试。"""

from pathlib import Path
import unittest

from scripts.server.verify_phase1_environment import METHOD_IMPORTS
from src.phase1_partition_benchmark import PHASE1_METHODS


class Phase1ServerEnvironmentSetupTest(unittest.TestCase):
    """检查十环境安装器与统一方法注册表保持一致。"""

    @classmethod
    def setUpClass(cls) -> None:
        """读取安装脚本；输入为空，输出供全部测试共享的 UTF-8 文本。"""

        project_root = Path(__file__).resolve().parents[1]
        cls.script_path = project_root / "scripts" / "server" / "create_phase1_environments.sh"
        cls.script = cls.script_path.read_text(encoding="utf-8")

    def test_all_registered_environment_names_are_installed(self) -> None:
        """注册表中的十个独立环境名必须全部由安装器覆盖。"""

        for method in PHASE1_METHODS:
            with self.subTest(method=method.key):
                self.assertIn(f'environment_name="{method.conda_environment}"', self.script)

    def test_verifier_covers_all_registered_methods(self) -> None:
        """每种论文方法都必须有独立的核心依赖导入清单。"""

        registered_keys = {method.key for method in PHASE1_METHODS}
        self.assertEqual(registered_keys, set(METHOD_IMPORTS))

    def test_modern_environments_are_pinned_below_server_driver_limit(self) -> None:
        """现代环境固定 CUDA 12.4，不能被解析器升级到服务器驱动不支持的 CUDA 13。"""

        self.assertIn("https://download.pytorch.org/whl/cu124", self.script)
        self.assertIn("torch==2.6.0", self.script)
        self.assertNotIn("cu126", self.script)
        self.assertNotIn("cu130", self.script)

    def test_installer_is_resumable_and_does_not_start_training(self) -> None:
        """安装器必须复核完成标记后续跑，且不得意外启动论文训练。"""

        self.assertIn(".mafstsp_phase1_ready", self.script)
        self.assertIn(
            'if verify_environment "${method_key}" "${environment_name}" "${repository_path}"',
            self.script,
        )
        self.assertIn("完成标记存在，但当前导入检查失败", self.script)
        self.assertIn("PIP_NO_CACHE_DIR=1", self.script)
        self.assertNotIn("train.py", self.script)
        self.assertNotIn("rm -rf", self.script)

    def test_ncc_uses_pip_compatible_with_legacy_lightning_metadata(self) -> None:
        """NCC 必须使用能接受 Lightning 1.8.3 历史元数据的 pip 版本。"""

        self.assertIn("pip==24.0", self.script)
        self.assertIn("pytorch-lightning==1.8.3.post1", self.script)

    def test_conda_environment_update_uses_supported_arguments(self) -> None:
        """当前 Miniforge 的 env update 不接受交互确认参数。"""

        update_block = self.script.split('env update \\\n', 1)[1].split("else", 1)[0]
        self.assertIn('--file "${isolated_yaml}"', update_block)
        self.assertNotIn("--yes", update_block)


if __name__ == "__main__":
    unittest.main()
