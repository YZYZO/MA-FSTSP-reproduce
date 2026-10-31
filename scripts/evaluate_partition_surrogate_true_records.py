"""在主动学习真实候选上评价统一监督代理。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partition_learning.surrogate_bundle import PartitionSurrogateBundle  # noqa: E402
from src.partition_learning.surrogate_true_evaluation import (  # noqa: E402
    evaluate_surrogate_on_true_records,
    load_exact_true_records,
    render_true_evaluation_markdown,
)


def parse_arguments() -> argparse.Namespace:
    """解析部署包、真实记录、实例和输出目录。"""
    parser = argparse.ArgumentParser(description="评价监督代理在主动学习真值上的表现")
    parser.add_argument("--bundle-manifest", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument(
        "--candidate-records",
        type=Path,
        action="append",
        required=True,
        help="可重复指定不同真实复核目录中的candidate_records.jsonl。",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--true-cost-limit", type=float, default=0.10)
    return parser.parse_args()


def main() -> int:
    """加载去重真值与统一代理，写出JSON和Markdown评价报告。"""
    arguments = parse_arguments()
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_exact_true_records(
        arguments.candidate_records,
        arguments.instance_id,
    )
    bundle = PartitionSurrogateBundle(
        arguments.bundle_manifest.resolve(),
        arguments.result_root.resolve(),
        arguments.instance_id,
    )
    report = evaluate_surrogate_on_true_records(
        bundle,
        records,
        kappa=arguments.kappa,
        true_cost_limit=arguments.true_cost_limit,
    )
    report["configuration"] = {
        "bundle_manifest": str(arguments.bundle_manifest.resolve()),
        "candidate_records": [
            str(path.resolve()) for path in arguments.candidate_records
        ],
        "instance_id": arguments.instance_id,
    }
    (output_dir / "true_record_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "true_record_evaluation.md").write_text(
        render_true_evaluation_markdown(report),
        encoding="utf-8",
    )
    print(f"主动学习真值评价完成：{output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
