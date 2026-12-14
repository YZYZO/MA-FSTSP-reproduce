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

    def test_python_environment_creation_overrides_existing_channels(self) -> None:
        """轻量 Python 环境必须用完整 URL 显式覆盖用户级镜像配置。"""

        self.assertIn("CONDA_CHANNEL_ARGS=(", self.script)
        self.assertIn("--override-channels", self.script)
        self.assertIn("https://repo.anaconda.com/pkgs/main", self.script)
        self.assertIn("https://conda.anaconda.org/conda-forge", self.script)
        self.assertIn("https://conda.anaconda.org/pytorch", self.script)
        self.assertGreaterEqual(self.script.count('"${CONDA_CHANNEL_ARGS[@]}"'), 2)

    def test_conda_env_create_uses_isolated_yaml_without_unsupported_arguments(self) -> None:
        """旧 conda-env 应读取 nodefaults YAML，且不接收频道参数或 --yes。"""

        create_marker = 'run_without_proxy "${CONDA_EXE_PATH}" env create \\\n'
        create_block = self.script.split(create_marker, 1)[1].split("\n    fi", 1)[0]
        self.assertIn('--file "${isolated_yaml}"', create_block)
        self.assertNotIn('"${CONDA_CHANNEL_ARGS[@]}"', create_block)
        self.assertNotIn("--yes", create_block)
        self.assertIn('print "  - nodefaults"', self.script)
        self.assertIn('print "  - https://repo.anaconda.com/pkgs/main"', self.script)

    def test_glop_receives_matching_cuda_runtime(self) -> None:
        """GLOP 的旧 PyG 扩展必须获得 CUDA 11.7 动态运行库。"""

        self.assertIn('install_conda_runtime "${environment_name}" "cudatoolkit=11.7.1"', self.script)
        self.assertIn("environment_library_path", self.script)
        self.assertIn("LD_LIBRARY_PATH=", self.script)


if __name__ == "__main__":
    unittest.main()
