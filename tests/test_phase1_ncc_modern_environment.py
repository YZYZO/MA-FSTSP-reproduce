"""测试 NCC 的 RTX 4090 GPU 环境升级方案。"""

from __future__ import annotations

import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Phase1NCCModernEnvironmentTest(unittest.TestCase):
    """保证 NCC 单独升级，而不改变其余九个论文环境版本。"""

    def test_ncc_has_independent_v3_marker_and_cuda12_stack(self) -> None:
        """安装器应只为 NCC 使用 v3 标记及支持 4090 的 CUDA 12.1 轮子。"""

        script = (
            PROJECT_ROOT / 'scripts/server/create_phase1_environments.sh'
        ).read_text(encoding='utf-8')
        self.assertIn('SETUP_VERSION="1"', script)
        self.assertIn('NCC_SETUP_VERSION="3"', script)
        self.assertIn('required_setup_version="${NCC_SETUP_VERSION}"', script)
        self.assertIn('torch==2.1.2 torchvision==0.16.2', script)
        self.assertIn('https://download.pytorch.org/whl/cu121', script)
        self.assertIn('torch-2.1.0+cu121.html', script)
        self.assertIn('torch-geometric==2.1.0.post1', script)
        self.assertIn('ncc_modern_torch_ready', script)

    def test_verifier_rejects_pre_ada_ncc_cuda_build(self) -> None:
        """环境检查器应拒绝 CUDA 11.3，防止只做矩阵乘法后误判环境可用。"""

        verifier = (
            PROJECT_ROOT / 'scripts/server/verify_phase1_environment.py'
        ).read_text(encoding='utf-8')
        self.assertIn('if args.method == "ncc"', verifier)
        self.assertIn('cuda_parts < (11, 8)', verifier)
        self.assertIn('torch_geometric.nn.aggr.gmt', verifier)
        self.assertIn('hasattr(gmt_module, "SAB")', verifier)


if __name__ == '__main__':
    unittest.main()
