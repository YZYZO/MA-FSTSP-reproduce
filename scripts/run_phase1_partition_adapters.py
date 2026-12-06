"""在各自 Conda 环境中批量运行十种第一阶段划分方法。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase1_partition_benchmark import (
    METHOD_BY_KEY,
    PartitionInstance,
    PartitionPrediction,
    build_adapter_command,
    run_method_adapter,
)


def build_parser() -> argparse.ArgumentParser:
    """
    构造外部论文适配器批量运行参数。

    输入：无。
    输出：支持选择方法、路径、断点续跑和仅检查模式的参数解析器。
    逻辑：默认路径匹配本机 D 盘布局，服务器运行时可全部由命令行覆盖。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dev-root', type=Path, default=Path(r'D:\dev'))
    parser.add_argument('--conda-root', type=Path, default=Path(r'D:\anaconda3'))
    parser.add_argument(
        '--adapter-root',
        type=Path,
        default=PROJECT_ROOT / 'scripts' / 'phase1_adapters',
    )
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=list(METHOD_BY_KEY),
        default=list(METHOD_BY_KEY),
    )
    parser.add_argument('--seed', type=int, default=261206)
    parser.add_argument('--timeout-seconds', type=float, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    return parser


def _write_manifest(path: Path, payload: dict) -> None:
    """将批量运行状态写入一个可断点检查的 UTF-8 JSON 文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def check_method_layout(args: argparse.Namespace) -> list[dict]:
    """
    检查十种方法的仓库、解释器与适配器路径。

    输入：批量运行参数。
    输出：逐方法路径状态列表。
    逻辑：只读检查，不导入外部仓库，也不改变任何论文环境。
    """

    checks = []
    for key in args.methods:
        method = METHOD_BY_KEY[key]
        # 利用命令构造函数同时验证 Conda 解释器能否被解析。
        try:
            command = build_adapter_command(
                method,
                dev_root=args.dev_root,
                conda_root=args.conda_root,
                adapter_root=args.adapter_root,
                instance_path=Path('instance.npz'),
                output_path=Path('prediction.json'),
                seed=args.seed,
            )
            python_path = command[0]
            error = None
        except FileNotFoundError as exc:
            python_path = None
            error = str(exc)
        adapter_path = args.adapter_root / method.adapter_file
        repository_path = args.dev_root / method.repository
        checks.append({
            'method': key,
            'paper': method.paper,
            'repository': str(repository_path),
            'repository_exists': repository_path.exists(),
            'python': python_path,
            'adapter': str(adapter_path),
            'adapter_exists': adapter_path.exists(),
            'error': error,
        })
    return checks


def run_all(args: argparse.Namespace) -> dict:
    """
    对全部统一实例运行所选论文适配器。

    输入：数据集、机器路径、方法集合和恢复策略。
    输出：包含每次退出码与产物路径的运行清单。
    逻辑：一篇论文失败不会吞掉日志；成功结果必须再次通过统一划分校验。
    """

    instance_paths = sorted((args.dataset_dir / 'instances').glob('*.npz'))
    manifest = {
        'schema_version': 1,
        'started_at': datetime.now().isoformat(timespec='seconds'),
        'dataset_dir': str(args.dataset_dir),
        'methods': list(args.methods),
        'seed': int(args.seed),
        'environment_checks': check_method_layout(args),
        'runs': [],
        'status': 'checking' if args.check_only else 'running',
    }
    manifest_path = args.output_dir / 'adapter_run_manifest.json'
    _write_manifest(manifest_path, manifest)
    if args.check_only:
        manifest['status'] = 'check_complete'
        manifest['completed_at'] = datetime.now().isoformat(timespec='seconds')
        _write_manifest(manifest_path, manifest)
        return manifest

    missing = [
        check for check in manifest['environment_checks']
        if not check['repository_exists'] or not check['adapter_exists'] or check['error']
    ]
    if missing:
        names = ', '.join(check['method'] for check in missing)
        raise FileNotFoundError(f'以下方法的仓库、环境或适配器尚不完整：{names}')

    for instance_path in instance_paths:
        instance = PartitionInstance.load(instance_path)
        for key in args.methods:
            method = METHOD_BY_KEY[key]
            run_dir = args.output_dir / key / instance.instance_id
            prediction_path = run_dir / 'prediction.json'
            if args.resume and prediction_path.exists():
                prediction = PartitionPrediction.load(prediction_path)
                prediction.validate(instance)
                manifest['runs'].append({
                    'method': key,
                    'instance_id': instance.instance_id,
                    'status': 'resumed',
                    'prediction': str(prediction_path),
                })
                continue

            result = run_method_adapter(
                method,
                dev_root=args.dev_root,
                conda_root=args.conda_root,
                adapter_root=args.adapter_root,
                instance_path=instance_path,
                result_directory=run_dir,
                seed=args.seed,
                timeout_seconds=args.timeout_seconds,
            )
            status = 'failed'
            if result.return_code == 0 and result.prediction_path.exists():
                prediction = PartitionPrediction.load(result.prediction_path)
                prediction.validate(instance)
                status = 'complete'
            manifest['runs'].append({
                'method': key,
                'instance_id': instance.instance_id,
                'status': status,
                'return_code': result.return_code,
                'elapsed_seconds': result.elapsed_seconds,
                'prediction': str(result.prediction_path),
                'stdout': str(result.stdout_path),
                'stderr': str(result.stderr_path),
            })
            _write_manifest(manifest_path, manifest)

    manifest['status'] = 'complete'
    manifest['completed_at'] = datetime.now().isoformat(timespec='seconds')
    _write_manifest(manifest_path, manifest)
    return manifest


def main() -> None:
    """解析参数，检查环境或执行全部外部论文适配器。"""

    args = build_parser().parse_args()
    run_all(args)
    print(f'适配器运行清单：{args.output_dir / "adapter_run_manifest.json"}', flush=True)


if __name__ == '__main__':
    main()
