"""把从零构造候选拆分为50/100客户服务器主动标注任务。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partition_learning.dataset import discover_result_files, load_instances  # noqa: E402
from src.partition_learning.rl_validation import parse_validation_candidates  # noqa: E402


def parse_arguments() -> argparse.Namespace:
    """解析候选文件、原始NPZ目录和标注包输出目录。"""
    parser = argparse.ArgumentParser(description="打包构造划分服务器标注任务")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _customer_count(instance_id: str) -> int:
    """从稳定实例编号提取50或100客户规模。"""
    for count in (50, 100):
        if f"-{count}__" in instance_id:
            return count
    raise ValueError(f"无法识别客户规模：{instance_id}")


def _instance_lookup(result_root: Path) -> dict[str, object]:
    """只读取1K/11K的50和100客户NPZ，返回候选合法性审计实例。"""
    lookup = {}
    for path in discover_result_files(result_root):
        if "manhattan_55k" in path.name or "-150" in path.name:
            continue
        if "-50" not in path.name and "-100" not in path.name:
            continue
        with __import__("numpy").load(path, allow_pickle=True) as data:
            indices = range(len(data["instance_indices"]))
        for instance in load_instances(path, indices):
            lookup[instance.instance_id] = instance
    return lookup


def _server_markdown(filename: str, customer_count: int) -> str:
    """返回在服务器仓库根目录直接执行的nohup标注命令。"""
    output = f"results/constructive_stage3_labels_{customer_count}/tl600"
    log = f"results/constructive_stage3_labels_{customer_count}.log"
    return "\n".join([
        f"# 从零构造划分{customer_count}客户主动标注",
        "",
        "在服务器项目根目录执行：",
        "",
        "```bash",
        "nohup python -u scripts/run_partition_rl_validation.py \\",
        f"  --candidates results/constructive_labeling/{filename} \\",
        "  --result-root results/服务器运行结果下载/260826_55k_master_results \\",
        f"  --output-dir {output} \\",
        "  --solver-time-limit 600 \\",
        "  --solver-threads 1 \\",
        "  --solver-seed 0 \\",
        "  --solver-mip-gap 0.0001 \\",
        "  --max-binary-variables 0 \\",
        f"  --customer-counts {customer_count} \\",
        f"  > {log} 2>&1 &",
        "```",
        "",
        "先运行50客户任务并下载结果；监督门槛通过前不要启动100客户任务。",
        "本任务不包含150客户，也不会加载manhattan_55k。",
        "",
    ])


def main() -> int:
    """验证候选完整性，按规模写出JSON和服务器启动说明。"""
    arguments = parse_arguments()
    payload = json.loads(arguments.candidates.read_text(encoding="utf-8"))
    instances = _instance_lookup(arguments.result_root.resolve())
    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"kind": "constructive_active_labeling_package", "jobs": {}}
    for count in (50, 100):
        filtered = {
            instance_id: rows
            for instance_id, rows in payload.items()
            if _customer_count(instance_id) == count
        }
        parsed_counts = {}
        for instance_id, rows in filtered.items():
            instance = instances[instance_id]
            parsed = parse_validation_candidates({instance_id: rows}, instance)
            # 解析器自动加入MST；这里记录实际服务器任务总数，便于估计求解规模。
            parsed_counts[instance_id] = len(parsed)
        filename = f"constructive_candidates_{count}_for_active_labeling.json"
        (output_dir / filename).write_text(
            json.dumps(filtered, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        markdown_name = f"SERVER_LABELING_{count}.md"
        (output_dir / markdown_name).write_text(
            _server_markdown(filename, count),
            encoding="utf-8",
        )
        report["jobs"][str(count)] = {
            "instance_count": len(filtered),
            "selected_candidate_count": sum(map(len, filtered.values())),
            "server_candidate_count_with_mst": sum(parsed_counts.values()),
            "per_instance_count_with_mst": parsed_counts,
            "candidate_file": filename,
            "instruction_file": markdown_name,
        }
    (output_dir / "labeling_package_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[constructive labeling] 输出={output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
