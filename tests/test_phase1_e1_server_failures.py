"""测试服务器 E1 首轮暴露出的三项环境兼容修复。"""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import torch

from scripts.phase1_adapters.common import load_trusted_lightning_checkpoint
from src.phase1_e1_assets import E1_ASSET_BY_KEY


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Phase1E1ServerFailureTest(unittest.TestCase):
    """保证 DeepMDV、NCC 和 RRNCO 的服务器修复不会回退。"""

    def test_deepmdv_declares_and_downloads_auxiliary_tsp_model(self) -> None:
        """DeepMDV 的预检和资源脚本必须同时包含 TSP 辅助模型。"""

        support_files = E1_ASSET_BY_KEY['deepmdv'].support_files
        self.assertEqual(
            set(support_files),
            {
                'tsp_solver/pre_trained/tsp_10/args.json',
                'tsp_solver/pre_trained/tsp_10/epoch-99.pt',
            },
        )
        asset_script = (
            PROJECT_ROOT / 'scripts/server/prepare_phase1_e1_assets.sh'
        ).read_text(encoding='utf-8')
        for relative_path in support_files:
            self.assertIn(relative_path, asset_script)

    def test_ncc_uses_modern_cuda_and_device_aware_permutation(self) -> None:
        """NCC 应升级 4090 环境并保留设备感知的随机簇轮转。"""

        adapter = (
            PROJECT_ROOT / 'scripts/phase1_adapters/ncc_adapter.py'
        ).read_text(encoding='utf-8')
        environment_script = (
            PROJECT_ROOT / 'scripts/server/create_phase1_environments.sh'
        ).read_text(encoding='utf-8')
        self.assertIn('patch_cycle_idx_cuda_device(CycleIdx, torch)', adapter)
        self.assertIn('permute_k=True', adapter)
        self.assertIn("torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')", adapter)
        self.assertIn('torch==2.1.2', environment_script)
        self.assertIn('torch-2.1.0+cu121.html', environment_script)
        self.assertIn('NCC_SETUP_VERSION="2"', environment_script)

    def test_trusted_lightning_loader_restores_torch_load(self) -> None:
        """可信检查点应以完整模式加载，且临时包装不能泄漏到后续代码。"""

        original_torch_load = torch.load
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / 'trusted.ckpt'
            torch.save({'value': 7}, checkpoint)

            class FakeLightningModel:
                """模拟 Lightning 在内部再次调用 torch.load 的行为。"""

                received_kwargs = None

                @classmethod
                def load_from_checkpoint(cls, path, **kwargs):
                    """读取测试检查点并记录构造参数。"""

                    cls.received_kwargs = kwargs
                    return torch.load(path, map_location='cpu')

            payload = load_trusted_lightning_checkpoint(
                FakeLightningModel,
                checkpoint,
                strict=False,
                load_baseline=False,
            )

        self.assertEqual(payload['value'], 7)
        self.assertNotIn('weights_only', FakeLightningModel.received_kwargs)
        self.assertIs(torch.load, original_torch_load)


if __name__ == '__main__':
    unittest.main()
