"""论文适配器原生动态库运行环境的独立测试。"""

from pathlib import Path
from unittest import mock
import os
import tempfile
import unittest

from src.phase1_partition_benchmark import METHOD_BY_KEY, build_adapter_environment


class Phase1AdapterRuntimeEnvironmentTest(unittest.TestCase):
    """验证后续真实推理能找到各自 Conda 环境中的 CUDA 动态库。"""

    def test_linux_environment_contains_conda_and_torch_library_paths(self) -> None:
        """输入 GLOP 环境根目录，输出应包含 Conda lib 与 PyTorch lib。"""

        with tempfile.TemporaryDirectory() as temporary_directory:
            conda_root = Path(temporary_directory) / 'miniconda3'
            environment_prefix = conda_root / 'envs' / 'glop'
            conda_lib = environment_prefix / 'lib'
            torch_lib = environment_prefix / 'lib/python3.10/site-packages/torch/lib'
            conda_lib.mkdir(parents=True)
            torch_lib.mkdir(parents=True)

            with mock.patch.dict(os.environ, {'LD_LIBRARY_PATH': '/system/cuda'}, clear=False):
                environment = build_adapter_environment(
                    METHOD_BY_KEY['glop'],
                    conda_root,
                    platform_name='posix',
                )

        paths = environment['LD_LIBRARY_PATH'].split(os.pathsep)
        self.assertIn(str(conda_lib), paths)
        self.assertIn(str(torch_lib), paths)
        self.assertIn('/system/cuda', paths)


if __name__ == '__main__':
    unittest.main()
