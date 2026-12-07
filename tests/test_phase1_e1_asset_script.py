"""测试 E1 服务器权重准备脚本采用小粒度、可续传下载。"""

from __future__ import annotations

import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSET_SCRIPT = PROJECT_ROOT / 'scripts' / 'server' / 'prepare_phase1_e1_assets.sh'


class Phase1E1AssetScriptTest(unittest.TestCase):
    """验证网络修复不会重新引入整目录稀疏检出。"""

    def test_exact_weights_and_retry_are_used(self) -> None:
        """四个 GitHub 权重必须逐文件下载，并由统一重试函数保护。"""

        content = ASSET_SCRIPT.read_text(encoding='utf-8')
        expected_files = (
            'pretrained/vrp_4_100/epoch-98.pt',
            'MTPOMO/checkpoints/MDVRP50/checkpoint-300.pt',
            'pretrained/hlgp_rl/best-model.pth',
            'epoch=198_val_acc=0.9858.ckpt',
        )
        for expected_file in expected_files:
            self.assertIn(expected_file, content)
        self.assertIn('wget --no-proxy --continue', content)
        self.assertIn('retry_command()', content)
        self.assertNotIn('sparse-checkout add', content)


if __name__ == '__main__':
    unittest.main()
