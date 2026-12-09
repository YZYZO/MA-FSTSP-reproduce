"""E2 目标场景结构训练的独立单元测试。"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.phase1_e2_target import (
    E2_METHOD_SPECS,
    E2PartitionPolicy,
    FrozenPartitionCostEvaluator,
    balanced_greedy_assignment,
    build_policy_features,
    build_surrogate_group_graph,
    collate_policy_features,
    generate_initial_candidates,
    local_search_candidates,
    save_feature_record,
)
from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction
from src.residual_cost_surrogate import ResidualAlignedCostRegressor
from scripts.train_phase1_e2_method import train_method


class Phase1E2TargetTrainingTests(unittest.TestCase):
    """验证十种策略、候选搜索和冻结成本代理之间的统一协议。"""

    @staticmethod
    def _build_instance() -> PartitionInstance:
        """
        构造一个小型有向道路实例。

        输入：无。
        输出：3 个仓库、6 个客户的 PartitionInstance。
        逻辑：卡车距离显式加入方向差，无人机距离保持欧氏对称。
        """

        coordinates = np.asarray(
            [
                [0.0, 0.0], [3.0, 0.0], [1.5, 3.0],
                [0.4, 0.5], [2.5, 0.4], [1.4, 2.5],
                [0.8, 1.4], [2.2, 1.5], [1.5, 1.0],
            ],
            dtype=np.float64,
        )
        delta = coordinates[:, None, :] - coordinates[None, :, :]
        drone = np.linalg.norm(delta, axis=-1)
        direction_bias = np.maximum(delta[..., 0], 0.0) * 0.25
        truck = drone * 1.3 + direction_bias
        np.fill_diagonal(truck, 0.0)
        return PartitionInstance(
            instance_id='e2-unit-instance',
            node_ids=np.arange(len(coordinates)).astype(str),
            coordinates=coordinates,
            truck_distance=truck,
            drone_distance=drone,
            depot_count=3,
            drone_count=3,
            drone_limit=1.5,
            drone_speed=1.6,
        )

    def setUp(self) -> None:
        """为每个测试重新创建实例和策略特征，避免模型状态相互污染。"""

        self.instance = self._build_instance()
        self.boundary_sizes = np.asarray([1, 2, 1, 3, 2, 1], dtype=np.float32)
        self.record = build_policy_features(self.instance, self.boundary_sizes)

    def test_all_ten_structures_return_legal_and_finite_assignments(self) -> None:
        """十种论文结构都应输出合法仓库下标、有限概率与稳定贪心结果。"""

        batch = collate_policy_features([self.record, self.record], torch.device('cpu'))
        self.assertEqual(len(E2_METHOD_SPECS), 10)
        for spec in E2_METHOD_SPECS:
            with self.subTest(method=spec.key):
                torch.manual_seed(261209)
                model = E2PartitionPolicy(spec.key, hidden_dim=32, heads=4)
                sampled, log_probability, entropy = model.sample(batch, greedy=False)
                greedy_first, _, _ = model.sample(batch, greedy=True)
                greedy_second, _, _ = model.sample(batch, greedy=True)
                self.assertEqual(tuple(sampled.shape), (2, self.instance.customer_count))
                self.assertTrue(torch.all(sampled >= 0))
                self.assertTrue(torch.all(sampled < self.instance.depot_count))
                self.assertTrue(torch.isfinite(log_probability).all())
                self.assertTrue(torch.isfinite(entropy).all())
                self.assertTrue(torch.equal(greedy_first, greedy_second))

    def test_candidate_generators_preserve_assignment_protocol(self) -> None:
        """教师候选和局部邻域应覆盖单仓解，同时始终保持客户完整分配。"""

        mst_assignment = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int64)
        candidates = generate_initial_candidates(
            self.record,
            mst_assignment,
            seed=261209,
            perturbations=6,
        )
        self.assertTrue(any(name == 'collapsed_0' for name, _ in candidates))
        self.assertEqual(len(balanced_greedy_assignment(self.record)), 6)
        for _, assignment in candidates:
            self.assertEqual(tuple(assignment.shape), (6,))
            self.assertTrue(np.all((assignment >= 0) & (assignment < 3)))

        neighbors = local_search_candidates(
            mst_assignment,
            depot_count=3,
            seed=261210,
            candidate_count=12,
        )
        self.assertEqual(len(neighbors), 12)
        self.assertTrue(all(len(assignment) == 6 for assignment in neighbors))
        self.assertTrue(all(np.all((assignment >= 0) & (assignment < 3)) for assignment in neighbors))

    def test_group_graph_matches_frozen_surrogate_dimensions(self) -> None:
        """仓库组图必须保持成本代理训练时的节点、边和锚点维度。"""

        graph = build_surrogate_group_graph(
            self.instance,
            self.boundary_sizes,
            depot_index=1,
            customer_indices=[1, 4, 5],
        )
        self.assertEqual(graph.node_features.shape, (4, 8))
        self.assertEqual(graph.edge_features.shape, (4, 4, 4))
        self.assertEqual(graph.anchor_features.shape, (3,))
        self.assertTrue(np.all(graph.anchor_features > 0))
        self.assertEqual(graph.customer_nodes, (4, 7, 8))

    def test_frozen_evaluator_scores_complete_partitions_and_reuses_cache(self) -> None:
        """冻结代理应对含空仓库的完整划分求和，并复用相同仓库组的缓存。"""

        model = ResidualAlignedCostRegressor(
            hidden_dim=64,
            relation_layers=2,
            anchor_mode='learned',
        )
        checkpoint = {
            'configuration': 'unit_test',
            'configuration_values': {'anchor_mode': 'learned'},
            'seed': 261209,
            'state_dict': model.state_dict(),
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / 'surrogate.pt'
            torch.save(checkpoint, checkpoint_path)
            evaluator = FrozenPartitionCostEvaluator(
                checkpoint_path,
                {self.instance.instance_id: self.instance},
                {self.instance.instance_id: self.boundary_sizes},
                device='cpu',
                prediction_batch_size=4,
            )
            assignments = np.asarray(
                [
                    [0, 1, 2, 0, 1, 2],
                    [0, 0, 0, 0, 0, 0],
                ],
                dtype=np.int64,
            )
            costs = evaluator.score(
                [self.instance.instance_id, self.instance.instance_id],
                assignments,
            )
            cache_size = len(evaluator.group_cost_cache)
            repeated = evaluator.score(
                [self.instance.instance_id, self.instance.instance_id],
                assignments,
            )
            self.assertTrue(np.all(np.isfinite(costs)))
            self.assertTrue(np.all(costs > 0))
            np.testing.assert_allclose(costs, repeated)
            self.assertEqual(cache_size, len(evaluator.group_cost_cache))

    def test_supervised_and_reinforce_training_complete_one_epoch(self) -> None:
        """监督学习与 REINFORCE 两条完整训练链都应能在 CPU 上产出检查点和报告。"""

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_dir = root / 'data'
            feature_dir = root / 'features'
            teacher_dir = root / 'teachers'
            checkpoint_path = root / 'surrogate.pt'

            surrogate = ResidualAlignedCostRegressor(
                hidden_dim=64,
                relation_layers=2,
                anchor_mode='learned',
            )
            torch.save(
                {
                    'configuration': 'unit_test',
                    'configuration_values': {'anchor_mode': 'learned'},
                    'seed': 261209,
                    'state_dict': surrogate.state_dict(),
                },
                checkpoint_path,
            )

            # 训练与验证使用不同身份，目录结构与服务器 E2 数据完全一致。
            split_ids = {'train': ['unit-train'], 'validation': ['unit-validation']}
            mst_assignment = [0, 1, 2, 0, 1, 2]
            for split, identifiers in split_ids.items():
                for instance_id in identifiers:
                    instance = replace(self.instance, instance_id=instance_id)
                    instance.save(dataset_dir / split / 'instances' / f'{instance_id}.npz')
                    PartitionPrediction(
                        method='mst',
                        instance_id=instance_id,
                        assignment=mst_assignment,
                        seed=261209,
                    ).save(dataset_dir / split / 'mst_baseline' / f'{instance_id}.json')
                    record = build_policy_features(instance, self.boundary_sizes)
                    save_feature_record(feature_dir / split / f'{instance_id}.npz', record)
                    teacher_path = teacher_dir / split / f'{instance_id}.json'
                    teacher_path.parent.mkdir(parents=True, exist_ok=True)
                    teacher_path.write_text(
                        json.dumps(
                            {
                                'status': 'complete',
                                'teacher_assignment': mst_assignment,
                            },
                            ensure_ascii=False,
                        ),
                        encoding='utf-8',
                    )

            for method in ('glop', 'rrnco'):
                with self.subTest(method=method):
                    output_dir = root / 'methods' / method
                    args = argparse.Namespace(
                        method=method,
                        dataset_dir=dataset_dir,
                        feature_cache_dir=feature_dir,
                        teacher_dir=teacher_dir,
                        surrogate_checkpoint=checkpoint_path,
                        output_dir=output_dir,
                        seed=261209,
                        device='cpu',
                        hidden_dim=32,
                        epochs=1,
                        patience=1,
                        batch_size=1,
                        samples_per_instance=2,
                        learning_rate=3e-4,
                        entropy_weight=0.01,
                        gradient_clip=2.0,
                        prediction_batch_size=8,
                        torch_threads=1,
                        resume=False,
                    )
                    report = train_method(args)
                    self.assertEqual(report['status'], 'complete')
                    self.assertEqual(report['epochs_completed'], 1)
                    self.assertTrue((output_dir / 'policy.pt').exists())
                    self.assertTrue((output_dir / 'report.json').exists())


if __name__ == '__main__':
    unittest.main()
