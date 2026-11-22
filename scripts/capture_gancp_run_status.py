"""在指定时刻一次性采集 GANCP 长实验状态，不执行持续轮询。"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import time
from datetime import datetime
from pathlib import Path


def inspect_process(process_id: int) -> dict:
    """
    通过标准库的零信号探测单个进程。

    输入：目标进程 ID。
    输出：进程是否存活以及可能的探测错误。
    逻辑：信号 0 只检查进程句柄，不会终止或改变目标进程。
    """

    process_check_error = None
    if os.name == 'nt':
        # Windows 的 os.kill(pid, 0) 会返回参数错误；改用只读查询句柄判断进程是否存在。
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        process_query_limited_information = 0x1000
        handle = kernel32.OpenProcess(
            process_query_limited_information,
            False,
            process_id,
        )
        process_alive = bool(handle)
        if handle:
            kernel32.CloseHandle(handle)
        else:
            process_check_error = f'WinError {ctypes.get_last_error()}'
    else:
        process_alive = True
        try:
            os.kill(process_id, 0)
        except OSError as error:
            process_alive = False
            process_check_error = str(error)
    return {
        'process_alive': process_alive,
        'process_check_error': process_check_error,
    }


def capture_status(
    process_id: int,
    state_path: Path,
    snapshot_path: Path,
    check_at: datetime,
) -> dict:
    """
    等待指定时刻并采集一次进程与阶段状态。

    输入：进程 ID、状态文件、输出路径和本地检查时刻。
    输出：写入磁盘并同时返回的状态快照字典。
    逻辑：等待结束后各读取一次，不在等待期间轮询实验。
    """

    remaining_seconds = (check_at - datetime.now()).total_seconds()
    if remaining_seconds > 0:
        time.sleep(remaining_seconds)

    process_status = inspect_process(process_id)
    saved_state = None
    state_read_error = None
    if state_path.exists():
        try:
            with state_path.open('r', encoding='utf-8-sig') as handle:
                saved_state = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            state_read_error = str(error)

    snapshot = {
        'checked_at': datetime.now().astimezone().isoformat(),
        'requested_check_at': check_at.astimezone().isoformat(),
        'process_id': process_id,
        **process_status,
        'state': saved_state,
        'state_read_error': state_read_error,
    }
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = snapshot_path.with_name(f'.{snapshot_path.name}.tmp')
    with temporary_path.open('w', encoding='utf-8') as handle:
        json.dump(snapshot, handle, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temporary_path, snapshot_path)
    return snapshot


def build_parser() -> argparse.ArgumentParser:
    """
    构造一次性状态采集命令行参数。

    输入：无。
    输出：进程、文件路径和检查时刻参数解析器。
    逻辑：检查时刻使用本地 ISO 格式；省略时立即采集一次。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--process-id', type=int, required=True)
    parser.add_argument('--state-path', type=Path, required=True)
    parser.add_argument('--snapshot-path', type=Path, required=True)
    parser.add_argument('--check-at', type=datetime.fromisoformat, default=datetime.now())
    return parser


def main(argv=None) -> dict:
    """
    解析参数并执行一次定时采集。

    输入：可选命令行参数序列。
    输出：状态快照字典。
    逻辑：所有工作委托给 `capture_status`，便于独立测试复用。
    """

    args = build_parser().parse_args(argv)
    return capture_status(
        args.process_id,
        args.state_path,
        args.snapshot_path,
        args.check_at,
    )


if __name__ == '__main__':
    main()
