"""检查十种第一阶段方法的仓库、适配器与 E1 官方权重。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_e1_assets import E1_ASSETS
from src.phase1_partition_benchmark import METHOD_BY_KEY, resolve_conda_python


def build_parser() -> argparse.ArgumentParser:
    """构造 E1 资源预检命令行参数。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev-root', type=Path, required=True)
    parser.add_argument('--conda-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runnable-file', type=Path, default=None)
    return parser


def inspect_assets(args: argparse.Namespace) -> dict:
    """
    逐方法检查 E1 所需文件并生成机器可读清单。

    输入：论文仓库根目录、Conda 根目录和输出位置。
    输出：包含可运行、待 E2 和缺失资源三类状态的字典。
    逻辑：理论上可运行但缺权重记为 missing_asset；方法性不可用记为 deferred_e2。
    """

    methods = []
    runnable = []
    for spec in E1_ASSETS:
        method = METHOD_BY_KEY[spec.key]
        repository = args.dev_root / spec.repository
        adapter = PROJECT_ROOT / 'scripts' / 'phase1_adapters' / method.adapter_file
        checkpoint = spec.checkpoint_path(args.dev_root)
        # 部分论文主模型还会在构造阶段加载辅助网络，预检必须一并覆盖。
        support_paths = spec.support_paths(args.dev_root)
        try:
            python_path = resolve_conda_python(args.conda_root, method.conda_environment)
            python_exists = True
        except FileNotFoundError:
            python_path = None
            python_exists = False

        checkpoint_present = checkpoint is None or checkpoint.exists()
        support_files_present = all(path.exists() for path in support_paths)
        assets_present = checkpoint_present and support_files_present
        if not spec.runnable:
            status = 'deferred_e2'
        elif repository.exists() and adapter.exists() and python_exists and assets_present:
            status = 'runnable'
            runnable.append(spec.key)
        else:
            status = 'missing_asset'
        methods.append(
            {
                'method': spec.key,
                'status': status,
                'repository': str(repository),
                'repository_exists': repository.exists(),
                'python': None if python_path is None else str(python_path),
                'adapter': str(adapter),
                'adapter_exists': adapter.exists(),
                'checkpoint': None if checkpoint is None else str(checkpoint),
                'checkpoint_exists': checkpoint_present,
                'support_files': [str(path) for path in support_paths],
                'support_files_exist': support_files_present,
                'adaptation': spec.adaptation,
                'unavailable_reason': spec.unavailable_reason,
            }
        )

    report = {
        'schema_version': 1,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'stage': 'E1',
        'methods': methods,
        'runnable_methods': runnable,
        'deferred_methods': [
            item['method'] for item in methods if item['status'] == 'deferred_e2'
        ],
        'missing_asset_methods': [
            item['method'] for item in methods if item['status'] == 'missing_asset'
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    if args.runnable_file is not None:
        args.runnable_file.parent.mkdir(parents=True, exist_ok=True)
        args.runnable_file.write_text(' '.join(runnable) + '\n', encoding='utf-8')
    return report


def main() -> None:
    """执行 E1 资源预检并打印可运行方法。"""

    report = inspect_assets(build_parser().parse_args())
    print('E1 可运行方法：' + ' '.join(report['runnable_methods']))
    if report['missing_asset_methods']:
        print('E1 缺少资源：' + ' '.join(report['missing_asset_methods']))
    if report['deferred_methods']:
        print('进入 E2 重训：' + ' '.join(report['deferred_methods']))


if __name__ == '__main__':
    main()
