"""E2 代理奖励审计的候选构造、求解质量与硬负样本导出工具。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from src.phase1_partition_benchmark import PartitionInstance, PartitionPrediction


@dataclass
class AuditCandidate:
    """
    保存一个去重后的奖励审计划分。

    输入：稳定候选编号、客户分配、来源名称和可选代理成本。
    输出：可写入进程任务及 JSON 报告的候选对象。
    逻辑：同一个完整分配可同时来自教师、单仓或论文方法，来源合并但只真实求解一次。
    """

    candidate_id: str
    assignment: tuple[int, ...]
    sources: list[str] = field(default_factory=list)
    proxy_cost: float | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """把候选转换成不依赖 NumPy 的 JSON 字典。"""

        return {
            'candidate_id': self.candidate_id,
            'assignment': [int(value) for value in self.assignment],
            'sources': list(self.sources),
            'proxy_cost': None if self.proxy_cost is None else float(self.proxy_cost),
            'metadata': dict(self.metadata),
        }


def _load_teacher_assignment(path: Path) -> tuple[int, ...]:
    """读取代理教师分配；输入标签路径，输出客户仓库下标元组。"""

    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    return tuple(int(value) for value in payload['teacher_assignment'])


def build_reward_audit_candidates(
    instance: PartitionInstance,
    dataset_dir: Path,
    target_run_dir: Path,
    *,
    paper_methods: Sequence[str] = ('glop', 'ncc'),
) -> list[AuditCandidate]:
    """
    为一个实例构造 MST、五个单仓、教师及代表论文方法候选。

    输入：统一实例、验证数据目录、E2 训练结果目录和论文方法名称。
    输出：按完整分配去重且保留全部来源的候选列表。
    逻辑：MST 固定排第一作为基线；单仓候选覆盖代理最明显的分布外区域。
    """

    baseline = PartitionPrediction.load(
        Path(dataset_dir) / 'mst_baseline' / f'{instance.instance_id}.json'
    )
    sources_and_assignments: list[tuple[str, tuple[int, ...]]] = [
        ('mst', tuple(int(value) for value in baseline.assignment))
    ]
    for depot_index in range(instance.depot_count):
        sources_and_assignments.append(
            (
                f'collapsed_{depot_index}',
                tuple([int(depot_index)] * instance.customer_count),
            )
        )
    sources_and_assignments.append(
        (
            'teacher',
            _load_teacher_assignment(
                Path(target_run_dir)
                / 'teacher_labels'
                / 'validation'
                / f'{instance.instance_id}.json'
            ),
        )
    )
    for method in paper_methods:
        prediction = PartitionPrediction.load(
            Path(target_run_dir)
            / 'methods'
            / method
            / 'validation_predictions'
            / instance.instance_id
            / 'prediction.json'
        )
        sources_and_assignments.append(
            (method, tuple(int(value) for value in prediction.assignment))
        )

    # assignment_to_candidate 保证重复划分只求解一次，同时保留解释所需的全部来源。
    assignment_to_candidate: dict[tuple[int, ...], AuditCandidate] = {}
    for source, assignment in sources_and_assignments:
        if assignment not in assignment_to_candidate:
            assignment_to_candidate[assignment] = AuditCandidate(
                candidate_id=f'candidate_{len(assignment_to_candidate):02d}',
                assignment=assignment,
                sources=[source],
            )
        elif source not in assignment_to_candidate[assignment].sources:
            assignment_to_candidate[assignment].sources.append(source)
    return list(assignment_to_candidate.values())


def group_sizes(assignment: Sequence[int], depot_count: int) -> list[int]:
    """统计包含空仓库的完整组规模；输入分配和仓库数，输出定长列表。"""

    return np.bincount(
        np.asarray(assignment, dtype=np.int64), minlength=int(depot_count)
    ).astype(int).tolist()


def summarize_solver_quality(groups: Sequence[Mapping]) -> dict:
    """
    汇总一个完整分区中 Set-TSP 的最差求解质量。

    输入：Phase23Oracle 返回的仓库组记录。
    输出：非空组数、最差 gap、是否全部最优以及各状态计数。
    逻辑：空组没有 Set-TSP 诊断，不进入最优性统计。
    """

    diagnostics = [
        dict(group.get('set_tsp_diagnostics') or {})
        for group in groups
        if group.get('customers')
    ]
    statuses: dict[str, int] = {}
    gaps = []
    for diagnostic in diagnostics:
        status = str(diagnostic.get('status', 'UNKNOWN'))
        statuses[status] = statuses.get(status, 0) + 1
        gap = diagnostic.get('relative_gap')
        if gap is not None:
            gaps.append(float(gap))
    return {
        'nonempty_group_count': len(diagnostics),
        'all_groups_optimal': bool(diagnostics) and all(
            str(value.get('status')) == 'OPTIMAL' for value in diagnostics
        ),
        'max_relative_gap': max(gaps, default=0.0),
        'status_counts': statuses,
    }


def save_hard_negative_npz(
    path: Path,
    *,
    source_instance_id: str,
    partition_name: str,
    model,
    oracle,
    exact: Mapping,
    audit_metadata: Mapping,
) -> None:
    """
    导出兼容现有成本代理加载器的真实审计划分。

    输入：目标路径、实例/分区身份、主问题模型、真实结果和审计元数据。
    输出：一个 schema v3 压缩 NPZ 硬负样本。
    逻辑：除标准多分区字段外追加代理成本与来源，旧加载器会安全忽略扩展字段。
    """

    records = []
    phase_costs = np.zeros(len(model.depots), dtype=float)
    for group in exact['groups']:
        depot_index = int(group['depot_index'])
        customers = [int(city) for city in group['customers']]
        phase_costs[depot_index] = float(group['cost'])
        records.append({
            'depot_index': depot_index,
            'depot_node': int(group['depot_node']),
            'customers': customers,
            'convex_set_sizes': [1]
            + [len(oracle.convex_sets[city]) for city in customers],
            'set_tsp_solver': 'Set-TSP' if customers else 'none',
            'set_tsp_sequence': [],
            'visit_route': list(group['visit_route']),
            'set_tsp_diagnostics': group.get('set_tsp_diagnostics'),
            'set_tsp_seconds': float(group['phase2_seconds']),
            'local_search_seconds': float(group['phase3_seconds']),
            'objective_contribution': float(group['cost']),
        })

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.stem}.tmp.npz')
    np.savez_compressed(
        temporary,
        result_schema_version=np.asarray(3, dtype=np.int64),
        depots=np.asarray([model.depots], dtype=np.int64),
        cities=np.asarray([model.cities], dtype=np.int64),
        drones_per_truck=np.asarray(model.drone, dtype=np.int64),
        drone_limit=np.asarray(model.limit, dtype=float),
        drone_speed=np.asarray(model.speed, dtype=float),
        theta=np.asarray(model.theta, dtype=float),
        stsp_cost=np.asarray([exact['cost']], dtype=float),
        stsp_time=np.asarray([exact['elapsed_seconds']], dtype=float),
        phase_costs=np.asarray([phase_costs], dtype=float),
        phase2_time=np.asarray(
            [[group['phase2_seconds'] for group in exact['groups']]], dtype=float
        ),
        phase3_time=np.asarray(
            [[group['phase3_seconds'] for group in exact['groups']]], dtype=float
        ),
        phase2_orders_json=np.asarray(
            [json.dumps(records, ensure_ascii=False)], dtype=np.str_
        ),
        source_instance_ids=np.asarray([source_instance_id], dtype=np.str_),
        partition_names=np.asarray([partition_name], dtype=np.str_),
        partition_assignments=np.asarray([exact['assignment']], dtype=np.int64),
        audit_metadata_json=np.asarray(
            [json.dumps(dict(audit_metadata), ensure_ascii=False)], dtype=np.str_
        ),
    )
    temporary.replace(path)
