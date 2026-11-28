"""隔离式 Phase 2 诊断运行器的独立测试。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.run_phase2_isolated_diagnostic import (
    build_worker_command,
    read_process_memory_mb,
)
from scripts.run_phase2_determinism_audit import build_isolated_trial_command
from src.fstsp import MultiAgentFlyingSidekickTSP


class Phase2IsolatedDiagnosticTest(unittest.TestCase):
    """验证子进程参数、资源读取和 Set-TSP 阶段诊断。"""

    def test_worker_command_preserves_resource_and_solver_limits(self):
        """工作进程命令应携带时限、线程、内存与诊断开关。"""

        args = SimpleNamespace(
            history_dir=Path('history'),
            graph_path=Path('graph.graphml'),
            instance_id='case_150',
            customer_size=150,
            time_limit=30.0,
            num_search_workers=1,
            seed=261123,
            relative_gap=1e-4,
            solver_memory_mb=2048,
            phase2_only=True,
            export_model=True,
        )
        command = build_worker_command(args, Path('diagnostic-output'))

        self.assertIn('-u', command)
        self.assertIn('--worker', command)
        self.assertIn('--phase2-only', command)
        self.assertIn('--export-model', command)
        self.assertEqual(command[command.index('--solver-memory-mb') + 1], '2048')
        self.assertEqual(command[command.index('--num-search-workers') + 1], '1')

    def test_audit_command_runs_each_trial_through_isolated_controller(self):
        """正式审计命令应把实例、求解配置和两层资源限制传给隔离控制器。"""

        args = SimpleNamespace(
            history_dir=Path('history'),
            graph_path=Path('graph.graphml'),
            watchdog_timeout_seconds=None,
            seed=261123,
            relative_gap=1e-4,
            solver_memory_mb=2048,
            watchdog_memory_mb=4096.0,
        )
        configuration = {
            'time_limit_seconds': 600.0,
            'num_search_workers': 1,
        }

        command = build_isolated_trial_command(
            args,
            Path('isolated-trial'),
            'case_150',
            150,
            configuration,
        )

        self.assertIn('run_phase2_isolated_diagnostic.py', command[2])
        self.assertEqual(command[command.index('--time-limit') + 1], '600.0')
        self.assertEqual(command[command.index('--watchdog-timeout-seconds') + 1], '900.0')
        self.assertEqual(command[command.index('--watchdog-memory-mb') + 1], '4096.0')

    def test_process_memory_reader_observes_current_process(self):
        """平台只读接口应能返回当前测试进程的正工作集。"""

        memory = read_process_memory_mb(os.getpid())

        self.assertIsNotNone(memory)
        self.assertGreater(memory['working_set_mb'], 0.0)
        self.assertGreaterEqual(memory['peak_working_set_mb'], memory['working_set_mb'])

    def test_small_set_tsp_reports_stages_and_exports_model(self):
        """小模型应报告构模和求解阶段，并保存配置后的内存上限。"""

        solver_owner = MultiAgentFlyingSidekickTSP.__new__(MultiAgentFlyingSidekickTSP)
        solver_owner.last_set_tsp_diagnostics = None
        stages = []
        old_values = (
            MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS,
            MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED,
            MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS,
            MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB,
            MultiAgentFlyingSidekickTSP.SET_TSP_LOG_SEARCH_PROGRESS,
            MultiAgentFlyingSidekickTSP.SET_TSP_MODEL_EXPORT_PATH,
            MultiAgentFlyingSidekickTSP.SET_TSP_STAGE_CALLBACK,
        )
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                export_path = Path(temporary_directory) / 'small_model.pb'
                MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS = 5.0
                MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED = 7
                MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS = 1
                MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB = 256
                MultiAgentFlyingSidekickTSP.SET_TSP_LOG_SEARCH_PROGRESS = False
                MultiAgentFlyingSidekickTSP.SET_TSP_MODEL_EXPORT_PATH = export_path
                MultiAgentFlyingSidekickTSP.SET_TSP_STAGE_CALLBACK = (
                    lambda stage, details: stages.append((stage, details))
                )
                convex_sets = [[0], [1], [2]]
                distance = [
                    [[[0.0]], [[1.0]], [[2.0]]],
                    [[[1.0]], [[0.0]], [[1.0]]],
                    [[[2.0]], [[1.0]], [[0.0]]],
                ]
                convex_set_distance = [[[0.0]], [[0.0]], [[0.0]]]

                sequence = solver_owner.set_tsp(
                    convex_sets,
                    distance,
                    convex_set_distance,
                )

                self.assertTrue(export_path.exists())
        finally:
            (
                MultiAgentFlyingSidekickTSP.SET_TSP_TIME_LIMIT_SECONDS,
                MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED,
                MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS,
                MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB,
                MultiAgentFlyingSidekickTSP.SET_TSP_LOG_SEARCH_PROGRESS,
                MultiAgentFlyingSidekickTSP.SET_TSP_MODEL_EXPORT_PATH,
                MultiAgentFlyingSidekickTSP.SET_TSP_STAGE_CALLBACK,
            ) = old_values

        stage_names = [stage for stage, _ in stages]
        self.assertEqual(sequence[0], 0)
        self.assertEqual(sequence[-1], 0)
        self.assertEqual(
            stage_names,
            [
                'model_build_started',
                'model_built',
                'model_exported',
                'solve_started',
                'solve_finished',
            ],
        )
        diagnostics = solver_owner.last_set_tsp_diagnostics
        self.assertEqual(diagnostics['max_memory_mb'], 256)
        self.assertEqual(diagnostics['model']['variable_count'], 15)
        self.assertGreater(diagnostics['model']['constraint_count'], 0)


if __name__ == '__main__':
    unittest.main()
