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

    def test_legacy_conda_env_solver_is_not_used(self) -> None:
        """六个旧 YAML 环境应改用轻量 Python 环境与固定 pip 依赖。"""

        self.assertNotIn('"${CONDA_EXE_PATH}" env create', self.script)
        self.assertNotIn('"${CONDA_EXE_PATH}" env update', self.script)
        self.assertNotIn("create_from_yaml", self.script)
        for python_version in ("3.8", "3.9", "3.10"):
            with self.subTest(python_version=python_version):
                self.assertIn(
                    f'create_python_environment "${{environment_name}}" {python_version}',
                    self.script,
                )

    def test_legacy_pytorch_builds_remain_explicitly_pinned(self) -> None:
        """绕开 Conda 求解器时仍须保持六篇论文原来的 CUDA 构建版本。"""

        required_torch_specs = (
            "torch==2.6.0+cu124",
            "torch==2.0.1+cu118",
            "torch==1.11.0+cu113",
            "torch==1.10.2+cu113",
            "torch==1.13.1+cu117",
            "torch==1.12.1+cu116",
        )
        for torch_spec in required_torch_specs:
            with self.subTest(torch_spec=torch_spec):
                self.assertIn(torch_spec, self.script)

    def test_glop_receives_matching_cuda_runtime(self) -> None:
        """GLOP 的旧 PyG 扩展必须获得 CUDA 11.7 动态运行库。"""

        self.assertIn('install_conda_runtime "${environment_name}" "cudatoolkit=11.7.1"', self.script)
        self.assertIn("environment_library_path", self.script)
        self.assertIn("LD_LIBRARY_PATH=", self.script)


if __name__ == "__main__":
    unittest.main()
