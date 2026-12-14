"""新服务器 Conda 频道隔离与旧版命令兼容性的独立测试。"""

from pathlib import Path
import unittest


class Phase1ServerCondaIsolationTest(unittest.TestCase):
    """验证十环境安装器不会继承服务器失效镜像或使用不兼容参数。"""

    @classmethod
    def setUpClass(cls) -> None:
        """读取环境安装器；输入为空，输出为测试共享的 UTF-8 脚本文本。"""

        project_root = Path(__file__).resolve().parents[1]
        cls.script_path = project_root / "scripts" / "server" / "create_phase1_environments.sh"
        cls.script = cls.script_path.read_text(encoding="utf-8")

    def test_all_conda_creation_paths_override_existing_channels(self) -> None:
        """YAML 环境和轻量 Python 环境都必须显式覆盖用户级镜像配置。"""

        self.assertIn("CONDA_CHANNEL_ARGS=(", self.script)
        self.assertIn("--override-channels", self.script)
        self.assertIn("https://repo.anaconda.com/pkgs/main", self.script)
        self.assertIn("https://conda.anaconda.org/conda-forge", self.script)
        self.assertIn("https://conda.anaconda.org/pytorch", self.script)
        self.assertGreaterEqual(self.script.count('"${CONDA_CHANNEL_ARGS[@]}"'), 3)

    def test_conda_env_create_avoids_unsupported_yes_argument(self) -> None:
        """Conda 23.5.2 的 env create 子命令不得接收 --yes。"""

        create_marker = 'run_without_proxy "${CONDA_EXE_PATH}" env create \\\n'
        create_block = self.script.split(create_marker, 1)[1].split("\n    fi", 1)[0]
        self.assertIn('--file "${yaml_path}"', create_block)
        self.assertIn('"${CONDA_CHANNEL_ARGS[@]}"', create_block)
        self.assertNotIn("--yes", create_block)


if __name__ == "__main__":
    unittest.main()
