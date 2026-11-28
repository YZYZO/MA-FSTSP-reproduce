"""在受监控的独立子进程中诊断单个 Phase 2+3 仓库组。"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANHATTAN1k_GRAPH_PATH, RESULTS_DIR
from problem import prepare_manhattan_road_network
from scripts.run_gancp_cost_surrogate_pilot import DEFAULT_HISTORY_DIR, _discover_result_files, _write_json
from scripts.run_phase2_determinism_audit import select_largest_baseline_group
from scripts.run_seven_method_comparison import _build_oracle, _environment_report
from src.fstsp import MultiAgentFlyingSidekickTSP
from src.phase23_cost_surrogate import GroupFeatureBuilder, load_historical_group_graphs


def build_parser() -> argparse.ArgumentParser:
    """构造控制器和内部工作进程共用的命令行参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-dir', type=Path, default=DEFAULT_HISTORY_DIR)
    parser.add_argument('--graph-path', type=Path, default=MANHATTAN1k_GRAPH_PATH)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument(
        '--instance-id',
        default='20260825-112859-manhattan_1k-150__0003',
    )
    parser.add_argument('--customer-size', type=int, default=150)
    parser.add_argument('--time-limit', type=float, default=30.0)
    parser.add_argument('--num-search-workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=261123)
    parser.add_argument('--relative-gap', type=float, default=1e-4)
    parser.add_argument('--solver-memory-mb', type=int, default=2048)
    parser.add_argument('--watchdog-memory-mb', type=float, default=4096.0)
    parser.add_argument('--watchdog-timeout-seconds', type=float, default=240.0)
    parser.add_argument('--poll-seconds', type=float, default=1.0)
    parser.add_argument('--phase2-only', action='store_true')
    parser.add_argument('--export-model', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return parser


class ProcessMemoryCounters(ctypes.Structure):
    """映射 Windows `PROCESS_MEMORY_COUNTERS`，只读取工作集等进程指标。"""

    _fields_ = [
        ('cb', ctypes.c_ulong),
        ('PageFaultCount', ctypes.c_ulong),
        ('PeakWorkingSetSize', ctypes.c_size_t),
        ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t),
        ('PeakPagefileUsage', ctypes.c_size_t),
    ]


def read_process_memory_mb(process_id: int) -> dict | None:
    """读取指定进程的工作集和页面文件用量。

    输入：目标进程 PID。
    输出：包含当前/峰值工作集和页面文件用量的 MB 字典；进程已退出时返回空值。
    逻辑：Linux 读取 `/proc/<pid>/status`，Windows 调用只读 Win32 API，
    避免诊断环境额外依赖 `psutil`。
    """

    if os.name != 'nt':
        status_path = Path('/proc') / str(process_id) / 'status'
        try:
            fields = {}
            for line in status_path.read_text(encoding='utf-8').splitlines():
                name, separator, value = line.partition(':')
                if separator and name in {'VmRSS', 'VmHWM', 'VmSwap'}:
                    fields[name] = float(value.strip().split()[0]) / 1024.0
            working_set_mb = fields.get('VmRSS', 0.0)
            peak_working_set_mb = fields.get('VmHWM', working_set_mb)
            pagefile_mb = fields.get('VmSwap', 0.0)
            return {
                'working_set_mb': working_set_mb,
                'peak_working_set_mb': peak_working_set_mb,
                'pagefile_mb': pagefile_mb,
                'peak_pagefile_mb': pagefile_mb,
            }
        except (FileNotFoundError, ProcessLookupError):
            return None
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCounters),
        ctypes.c_ulong,
    ]
    process_query_information = 0x0400
    process_vm_read = 0x0010
    handle = kernel32.OpenProcess(
        process_query_information | process_vm_read,
        False,
        int(process_id),
    )
    if not handle:
        return None
    try:
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        succeeded = psapi.GetProcessMemoryInfo(
            handle,
            ctypes.byref(counters),
            counters.cb,
        )
        if not succeeded:
            return None
        scale = 1024.0 * 1024.0
        return {
            'working_set_mb': counters.WorkingSetSize / scale,
            'peak_working_set_mb': counters.PeakWorkingSetSize / scale,
            'pagefile_mb': counters.PagefileUsage / scale,
            'peak_pagefile_mb': counters.PeakPagefileUsage / scale,
        }
    finally:
        kernel32.CloseHandle(handle)


def build_worker_command(args, output_dir: Path) -> list[str]:
    """构造独立工作进程命令，完整传递影响求解结果的参数。"""

    command = [
        sys.executable,
        '-u',
        str(Path(__file__).resolve()),
        '--worker',
        '--history-dir',
        str(args.history_dir),
        '--graph-path',
        str(args.graph_path),
        '--output-dir',
        str(output_dir),
        '--instance-id',
        args.instance_id,
        '--customer-size',
        str(args.customer_size),
        '--time-limit',
        str(args.time_limit),
        '--num-search-workers',
        str(args.num_search_workers),
        '--seed',
        str(args.seed),
        '--relative-gap',
        str(args.relative_gap),
        '--solver-memory-mb',
        str(args.solver_memory_mb),
    ]
    if args.phase2_only:
        command.append('--phase2-only')
    if args.export_model:
        command.append('--export-model')
    return command


def run_worker(args) -> dict:
    """在子进程中加载指定实例并执行一个受诊断的仓库组求解。

    输入：工作进程命令行参数。
    输出：Phase 2 或 Phase 2+3 结果字典，同时逐阶段原子写入状态文件。
    逻辑：只加载指定客户规模；回调在模型构造、导出和求解前后立即落盘。
    """

    faulthandler.enable(all_threads=True)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / 'worker_state.json'
    result_path = output_dir / 'worker_result.json'
    process_id = os.getpid()
    common_state = {
        'pid': process_id,
        'instance_id': args.instance_id,
        'customer_size': args.customer_size,
        'time_limit_seconds': args.time_limit,
        'num_search_workers': args.num_search_workers,
        'solver_memory_mb': args.solver_memory_mb,
    }

    def write_stage(stage: str, details: dict | None = None) -> None:
        """记录工作进程最后到达的阶段，并立即刷新到标准输出。"""

        payload = {
            **common_state,
            'stage': stage,
            'time': datetime.now().isoformat(timespec='seconds'),
            'memory': read_process_memory_mb(process_id),
            'details': details or {},
        }
        _write_json(state_path, payload)
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    try:
        write_stage('preparing_network')
        result_files = _discover_result_files(args.history_dir, [args.customer_size])
        graph, distance, distance_stats = prepare_manhattan_road_network(
            args.graph_path,
            show_distance_progress=False,
        )
        write_stage('network_ready', distance_stats)
        feature_builder = GroupFeatureBuilder(graph, distance)
        _, instances = load_historical_group_graphs(result_files, feature_builder)
        instance = instances[args.instance_id]
        depot_index, customer_indices = select_largest_baseline_group(instance)
        write_stage('history_ready', {
            'loaded_instance_count': len(instances),
            'depot_index': depot_index,
            'group_customer_count': len(customer_indices),
        })

        MultiAgentFlyingSidekickTSP.SET_TSP_RANDOM_SEED = args.seed
        MultiAgentFlyingSidekickTSP.SET_TSP_NUM_SEARCH_WORKERS = args.num_search_workers
        MultiAgentFlyingSidekickTSP.SET_TSP_RELATIVE_GAP = args.relative_gap
        MultiAgentFlyingSidekickTSP.SET_TSP_MAX_MEMORY_MB = args.solver_memory_mb
        MultiAgentFlyingSidekickTSP.SET_TSP_LOG_SEARCH_PROGRESS = True
        MultiAgentFlyingSidekickTSP.SET_TSP_STAGE_CALLBACK = write_stage
        MultiAgentFlyingSidekickTSP.SET_TSP_MODEL_EXPORT_PATH = (
            output_dir / 'set_tsp_model.pb' if args.export_model else None
        )
        oracle = _build_oracle(graph, distance, instance, args.time_limit)
        write_stage('oracle_ready')

        started = time.perf_counter()
        if args.phase2_only:
            depot = int(oracle.model.depots[depot_index])
            customers = [int(oracle.model.cities[index]) for index in customer_indices]
            local_convex_sets = [[depot]] + [oracle.convex_sets[city] for city in customers]
            oracle.model.groups[depot] = list(customers)
            sequence = oracle.model.get_seq(depot, local_convex_sets)
            result = {
                'phase2_only': True,
                'depot_index': depot_index,
                'group_customer_count': len(customers),
                'sequence': sequence,
                'set_tsp_diagnostics': oracle.model.last_set_tsp_diagnostics,
                'elapsed_seconds': time.perf_counter() - started,
            }
        else:
            evaluated = oracle._evaluate_group(depot_index, customer_indices)
            result = {
                'phase2_only': False,
                **evaluated,
                'elapsed_seconds': time.perf_counter() - started,
            }
        _write_json(result_path, result)
        write_stage('complete', {
            'result_path': str(result_path),
            'elapsed_seconds': result['elapsed_seconds'],
        })
        return result
    except BaseException as error:
        write_stage('failed', {'error': f'{type(error).__name__}: {error}'})
        raise


def run_controller(args) -> dict:
    """启动并监控独立工作进程，在越过内存或时间警戒线时终止它。"""

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = args.output_dir or (RESULTS_DIR / 'phase2_isolated_diagnostic' / timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = output_dir / 'worker_stdout.log'
    stderr_path = output_dir / 'worker_stderr.log'
    monitor_path = output_dir / 'resource_monitor.jsonl'
    report_path = output_dir / 'diagnostic_report.json'
    command = build_worker_command(args, output_dir)
    environment = os.environ.copy()
    environment.update({
        'PYTHONUNBUFFERED': '1',
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
    })
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    started = time.perf_counter()
    peak_working_set_mb = 0.0
    termination_reason = None
    with stdout_path.open('w', encoding='utf-8', buffering=1) as stdout_handle, \
            stderr_path.open('w', encoding='utf-8', buffering=1) as stderr_handle:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=stdout_handle,
            stderr=stderr_handle,
            creationflags=creation_flags,
        )
        with monitor_path.open('w', encoding='utf-8', buffering=1) as monitor_handle:
            while process.poll() is None:
                elapsed_seconds = time.perf_counter() - started
                memory = read_process_memory_mb(process.pid)
                if memory is not None:
                    peak_working_set_mb = max(
                        peak_working_set_mb,
                        float(memory['peak_working_set_mb']),
                    )
                sample = {
                    'time': datetime.now().isoformat(timespec='seconds'),
                    'elapsed_seconds': elapsed_seconds,
                    'pid': process.pid,
                    'memory': memory,
                }
                monitor_handle.write(json.dumps(sample, ensure_ascii=False) + '\n')
                if memory and memory['working_set_mb'] > args.watchdog_memory_mb:
                    termination_reason = 'watchdog_memory_limit'
                    process.kill()
                    break
                if elapsed_seconds > args.watchdog_timeout_seconds:
                    termination_reason = 'watchdog_timeout'
                    process.kill()
                    break
                time.sleep(args.poll_seconds)
        exit_code = process.wait(timeout=30)

    state_path = output_dir / 'worker_state.json'
    result_path = output_dir / 'worker_result.json'
    last_state = None
    if state_path.exists():
        last_state = json.loads(state_path.read_text(encoding='utf-8'))
    worker_result = None
    if result_path.exists():
        worker_result = json.loads(result_path.read_text(encoding='utf-8'))
    status = 'success' if exit_code == 0 and worker_result is not None else 'failed'
    report = {
        'status': status,
        'environment': _environment_report(),
        'configuration': vars(args),
        'command': command,
        'worker_pid': process.pid,
        'worker_exit_code': exit_code,
        'termination_reason': termination_reason,
        'elapsed_seconds': time.perf_counter() - started,
        'peak_working_set_mb': peak_working_set_mb,
        'last_state': last_state,
        'worker_result': worker_result,
        'files': {
            'stdout': str(stdout_path),
            'stderr': str(stderr_path),
            'monitor': str(monitor_path),
            'state': str(state_path),
            'model': str(output_dir / 'set_tsp_model.pb') if args.export_model else None,
        },
    }
    _write_json(report_path, report)
    print(json.dumps({
        'status': status,
        'output_dir': str(output_dir),
        'worker_exit_code': exit_code,
        'termination_reason': termination_reason,
        'peak_working_set_mb': peak_working_set_mb,
        'last_stage': last_state.get('stage') if last_state else None,
    }, ensure_ascii=False, indent=2))
    return report


def main(argv=None) -> dict:
    """根据内部工作进程标志执行求解或受监控控制流程。"""

    args = build_parser().parse_args(argv)
    if args.worker:
        return run_worker(args)
    return run_controller(args)


if __name__ == '__main__':
    outcome = main()
    if not build_parser().parse_args().worker and outcome.get('status') != 'success':
        raise SystemExit(1)
