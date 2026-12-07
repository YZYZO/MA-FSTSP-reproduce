"""测试 E1 交付物的十方法登记与双跑验证流程。"""

from __future__ import annotations

import argparse
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.validate_phase1_e1_smoke import validate_smoke
from src.phase1_e1_assets import E1_ASSET_BY_KEY
from src.phase1_partition_benchmark import (
    METHOD_BY_KEY,
    PHASE1_METHODS,
    PartitionInstance,
    PartitionPrediction,
    build_adapter_command,
)


class Phase1E1DeliveryTest(unittest.TestCase):
    """验证 E1 清单完整，并能识别合法、可复现与不一致的划分。"""

    def test_asset_registry_covers_ten_methods(self) -> None:
        """资源登记必须覆盖统一接口中的十篇论文且不伪造缺失权重。"""

        method_keys = {method.key for method in PHASE1_METHODS}
        self.assertEqual(set(E1_ASSET_BY_KEY), method_keys)
        self.assertEqual(
            {key for key, spec in E1_ASSET_BY_KEY.items() if spec.runnable},
            {'deepmdv', 'filmmed', 'glop', 'hlgp', 'ncc', 'parco', 'rrnco'},
        )
        self.assertEqual(
            {key for key, spec in E1_ASSET_BY_KEY.items() if not spec.runnable},
            {'md_mta', 'dpn', 'udc'},
        )

    def test_validate_smoke_detects_reproducibility(self) -> None:
        """两次相同划分应通过，更改一个客户归属后应被判定失败。"""

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_dir = root / 'dataset'
            first_run = root / 'first'
            second_run = root / 'second'
            methods_file = root / 'methods.txt'
            output = root / 'validation.json'
            methods_file.write_text('demo\n', encoding='utf-8')

            instance = self._build_instance()
            instance.save(dataset_dir / 'instances' / 'demo-000.npz')
            first_path = first_run / 'demo' / instance.instance_id / 'prediction.json'
            second_path = second_run / 'demo' / instance.instance_id / 'prediction.json'
            prediction = PartitionPrediction(
                method='demo',
                instance_id=instance.instance_id,
                assignment=[0, 0, 1, 1],
                seed=261206,
            )
            prediction.save(first_path)
            prediction.save(second_path)

            args = argparse.Namespace(
                dataset_dir=dataset_dir,
                first_run=first_run,
                second_run=second_run,
                methods_file=methods_file,
                output=output,
            )
            self.assertTrue(validate_smoke(args)['overall_pass'])

            changed = PartitionPrediction(
                method='demo',
                instance_id=instance.instance_id,
                assignment=[1, 0, 1, 1],
                seed=261206,
            )
            changed.save(second_path)
            self.assertFalse(validate_smoke(args)['overall_pass'])

    def test_adapter_paths_are_absolute_before_cwd_changes(self) -> None:
        """论文子进程切换工作目录后仍应读取主仓库中的实例和输出路径。"""

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            conda_root = root / 'conda'
            python_path = conda_root / 'envs' / 'ncc' / ('python.exe' if os.name == 'nt' else 'bin/python')
            python_path.parent.mkdir(parents=True)
            python_path.touch()
            command = build_adapter_command(
                METHOD_BY_KEY['ncc'],
                dev_root=root / 'dev',
                conda_root=conda_root,
                adapter_root=Path('scripts/phase1_adapters'),
                instance_path=Path('relative/instance.npz'),
                output_path=Path('relative/prediction.json'),
                seed=1,
            )

        instance_argument = Path(command[command.index('--instance') + 1])
        output_argument = Path(command[command.index('--output') + 1])
        self.assertTrue(instance_argument.is_absolute())
        self.assertTrue(output_argument.is_absolute())

    @staticmethod
    def _build_instance() -> PartitionInstance:
        """构造一个只用于协议测试的两仓库四客户统一实例。"""

        node_count = 6
        coordinates = np.arange(node_count * 2, dtype=np.float64).reshape(node_count, 2)
        distance = np.ones((node_count, node_count), dtype=np.float64)
        np.fill_diagonal(distance, 0.0)
        return PartitionInstance(
            instance_id='demo-000',
            node_ids=np.asarray([str(index) for index in range(node_count)]),
            coordinates=coordinates,
            truck_distance=distance,
            drone_distance=distance,
            depot_count=2,
            drone_count=2,
            drone_limit=10.0,
            drone_speed=1.0,
        )


if __name__ == '__main__':
    unittest.main()
