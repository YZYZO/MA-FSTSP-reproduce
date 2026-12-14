"""十种学习型方法在 MA-FSTSP 第一阶段上的统一实验协议。"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class Phase1MethodSpec:
    """
    描述一个外部论文方法的仓库、Conda 环境与适配器入口。

    输入：方法标识、论文名称、仓库目录名、环境名和适配器文件名。
    输出：不可变的方法配置，供批量运行器解析外部解释器与代码路径。
    逻辑：这里只保存可移植的相对名称，机器相关根目录由命令行显式传入。
    """

    key: str
    paper: str
    repository: str
    conda_environment: str
    adapter_file: str


# 十种方法只在这里登记一次；训练、推理和统计脚本共用同一份顺序与环境映射。
PHASE1_METHODS: tuple[Phase1MethodSpec, ...] = (
    Phase1MethodSpec(
        'deepmdv',
        'DeepMDV',
        'DeepMDV',
        'DeepMDV',
        'deepmdv_adapter.py',
    ),
    Phase1MethodSpec(
        'filmmed',
        'FiLMMeD',
        'FiLMMeD',
        'filmmed',
        'filmmed_adapter.py',
    ),
    Phase1MethodSpec(
        'glop',
        'GLOP',
        'GLOP',
        'glop',
        'glop_adapter.py',
    ),
    Phase1MethodSpec(
        'hlgp',
        'Hierarchical Learning-based Graph Partitioning',
        'hlgp_cvrp',
        'hlgp_env',
        'hlgp_adapter.py',
    ),
    Phase1MethodSpec(
        'md_mta',
        'MD_MTA',
        'MD_MTA',
        'md_mta',
        'md_mta_adapter.py',
    ),
    Phase1MethodSpec(
        'ncc',
        'Neural Capacitated Clustering',
        'NCC',
        'ncc',
        'ncc_adapter.py',
    ),
    Phase1MethodSpec(
        'dpn',
        'DPN for Min-max Multiple Traveling Salesman Problem',
        'NCO_code',
        'dpn-minmaxvrp',
        'dpn_adapter.py',
    ),
    Phase1MethodSpec(
        'udc',
        'Unified Divide-and-Conquer',
        'NCO_code',
        'udc',
        'udc_adapter.py',
    ),
    Phase1MethodSpec(
        'parco',
        'PARCO',
        'parco',
        'parco',
        'parco_adapter.py',
    ),
    Phase1MethodSpec(
        'rrnco',
        'Real-World Routing Neural Combinatorial Optimization',
        'real-routing-nco',
        'real-routing-nco',
        'rrnco_adapter.py',
    ),
)

METHOD_BY_KEY = {method.key: method for method in PHASE1_METHODS}


@dataclass
class PartitionInstance:
    """
    保存论文方法完成客户划分所需的统一输入。

    输入：实例身份、节点、坐标、有向卡车距离、无人机距离和问题参数。
    输出：可保存为单个 NPZ 文件的进程间数据对象。
    逻辑：节点顺序固定为“全部仓库在前、全部客户在后”，模型输出只对应客户部分。
    """

    instance_id: str
    node_ids: np.ndarray
    coordinates: np.ndarray
    truck_distance: np.ndarray
    drone_distance: np.ndarray
    depot_count: int
    drone_count: int
    drone_limit: float
    drone_speed: float
    theta: tuple[float, float] = (0.5, 0.5)
    road_network: str = 'manhattan_1k'
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def customer_count(self) -> int:
        """返回客户数量，即统一节点总数减去仓库数量。"""

        return int(len(self.node_ids) - self.depot_count)

    def validate(self) -> None:
        """
        检查跨仓库传输时最容易破坏的数组尺寸。

        输入：当前实例对象。
        输出：无；尺寸不一致时抛出 ValueError。
        逻辑：只校验协议必需条件，不限制具体道路距离范围或客户分布。
        """

        node_count = len(self.node_ids)
        if self.coordinates.shape != (node_count, 2):
            raise ValueError('coordinates 必须为 [仓库数+客户数, 2]。')
        if self.truck_distance.shape != (node_count, node_count):
            raise ValueError('truck_distance 必须为完整的有向节点距离矩阵。')
        if self.drone_distance.shape != (node_count, node_count):
            raise ValueError('drone_distance 必须为完整的节点距离矩阵。')
        if not 0 < self.depot_count < node_count:
            raise ValueError('depot_count 必须小于节点总数且大于零。')

    def save(self, path: Path) -> None:
        """
        将实例保存为不依赖 Python pickle 的压缩 NPZ。

        输入：目标文件路径。
        输出：写入一个可由十个独立 Conda 环境读取的 NPZ 文件。
        逻辑：数值数组直接保存，字符串与扩展参数编码为 UTF-8 JSON 标量。
        """

        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptive = {
            'schema_version': 1,
            'instance_id': self.instance_id,
            'road_network': self.road_network,
            'depot_count': int(self.depot_count),
            'drone_count': int(self.drone_count),
            'drone_limit': float(self.drone_limit),
            'drone_speed': float(self.drone_speed),
            'theta': [float(value) for value in self.theta],
            'metadata': self.metadata,
        }
        np.savez_compressed(
            path,
            node_ids=np.asarray(self.node_ids, dtype=np.str_),
            coordinates=np.asarray(self.coordinates, dtype=np.float64),
            truck_distance=np.asarray(self.truck_distance, dtype=np.float64),
            drone_distance=np.asarray(self.drone_distance, dtype=np.float64),
            metadata_json=np.asarray(json.dumps(descriptive, ensure_ascii=False)),
        )

    @classmethod
    def load(cls, path: Path) -> 'PartitionInstance':
        """
        从统一 NPZ 文件恢复划分实例。

        输入：实例文件路径。
        输出：完成基本尺寸检查的 PartitionInstance。
        逻辑：禁用 pickle，保证旧论文环境只能读取显式数值与字符串内容。
        """

        with np.load(Path(path), allow_pickle=False) as archive:
            descriptive = json.loads(str(archive['metadata_json'].item()))
            instance = cls(
                instance_id=descriptive['instance_id'],
                node_ids=archive['node_ids'].copy(),
                coordinates=archive['coordinates'].copy(),
                truck_distance=archive['truck_distance'].copy(),
                drone_distance=archive['drone_distance'].copy(),
                depot_count=int(descriptive['depot_count']),
                drone_count=int(descriptive['drone_count']),
                drone_limit=float(descriptive['drone_limit']),
                drone_speed=float(descriptive['drone_speed']),
                theta=tuple(float(value) for value in descriptive['theta']),
                road_network=descriptive['road_network'],
                metadata=dict(descriptive.get('metadata', {})),
            )
        instance.validate()
        return instance

    @classmethod
    def from_model(
        cls,
        model: Any,
        instance_id: str,
        *,
        road_network: str = 'manhattan_1k',
        metadata: Mapping[str, Any] | None = None,
    ) -> 'PartitionInstance':
        """
        从主论文模型提取十种方法共用的第一阶段输入。

        输入：已初始化的 MultiAgentFlyingSidekickTSP、实例标识和可选说明。
        输出：只含当前仓库与客户子矩阵的 PartitionInstance。
        逻辑：严格保留卡车距离方向，不用欧氏距离替代道路最短路距离。
        """

        nodes = list(model.depots) + list(model.cities)
        coordinates = np.asarray(
            [_extract_node_coordinate(model.graph, node) for node in nodes],
            dtype=np.float64,
        )
        truck_distance = np.asarray(
            [[model.distance['truck'][start][end] for end in nodes] for start in nodes],
            dtype=np.float64,
        )
        drone_distance = np.asarray(
            [[model.distance['drone'][start][end] for end in nodes] for start in nodes],
            dtype=np.float64,
        )
        return cls(
            instance_id=instance_id,
            node_ids=np.asarray([str(node) for node in nodes], dtype=np.str_),
            coordinates=coordinates,
            truck_distance=truck_distance,
            drone_distance=drone_distance,
            depot_count=len(model.depots),
            drone_count=int(model.drone),
            drone_limit=float(model.limit),
            drone_speed=float(model.speed),
            theta=tuple(float(value) for value in model.theta),
            road_network=road_network,
            metadata=dict(metadata or {}),
        )


def _extract_node_coordinate(graph: Any, node: Any) -> tuple[float, float]:
    """
    读取一个道路节点的二维坐标。

    输入：NetworkX 风格图和节点标识。
    输出：按经度/横轴、纬度/纵轴排列的二元组。
    逻辑：优先使用 lon/lat，兼容 GraphML 常见的 x/y 属性。
    """

    attributes = graph.nodes[node]
    if 'lon' in attributes and 'lat' in attributes:
        return float(attributes['lon']), float(attributes['lat'])
    if 'x' in attributes and 'y' in attributes:
        return float(attributes['x']), float(attributes['y'])
    return float(attributes['pos'][0]), float(attributes['pos'][1])


@dataclass
class PartitionPrediction:
    """
    定义外部论文方法必须返回的最小结果。

    输入：方法名、实例名和按客户原顺序排列的仓库下标。
    输出：可保存为 JSON 并交给原始 Phase 2+3 复核的划分结果。
    逻辑：允许某个仓库没有客户，因为原问题没有“每仓至少一人”的约束。
    """

    method: str
    instance_id: str
    assignment: list[int]
    inference_seconds: float | None = None
    predicted_objective: float | None = None
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, instance: PartitionInstance) -> None:
        """
        验证客户没有遗漏、重复或被分给不存在的仓库。

        输入：对应的统一实例。
        输出：无；协议错误时抛出 ValueError。
        逻辑：一维向量天然保证每个客户只有一个归属，空仓库保持合法。
        """

        if self.instance_id != instance.instance_id:
            raise ValueError('预测实例标识与输入实例不一致。')
        if len(self.assignment) != instance.customer_count:
            raise ValueError('assignment 长度必须等于客户数量。')
        assignment = np.asarray(self.assignment, dtype=np.int64)
        if np.any(assignment < 0) or np.any(assignment >= instance.depot_count):
            raise ValueError('assignment 中存在超出仓库下标范围的值。')

    def save(self, path: Path) -> None:
        """将划分预测以稳定的 UTF-8 JSON 格式写入目标路径。"""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'schema_version': 1,
            'method': self.method,
            'instance_id': self.instance_id,
            'assignment': [int(value) for value in self.assignment],
            'inference_seconds': self.inference_seconds,
            'predicted_objective': self.predicted_objective,
            'seed': self.seed,
            'metadata': self.metadata,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path: Path) -> 'PartitionPrediction':
        """从 JSON 文件恢复一个外部方法的客户划分预测。"""

        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(
            method=payload['method'],
            instance_id=payload['instance_id'],
            assignment=[int(value) for value in payload['assignment']],
            inference_seconds=payload.get('inference_seconds'),
            predicted_objective=payload.get('predicted_objective'),
            seed=payload.get('seed'),
            metadata=dict(payload.get('metadata', {})),
        )


def build_mst_assignment(model: Any) -> list[int]:
    """
    生成主论文第一阶段 MST 基线的统一划分向量。

    输入：已初始化、但尚未完整求解的主论文模型。
    输出：长度等于客户数的仓库下标列表。
    逻辑：只执行边界集合与 MST 分组，不触发 Phase 2 和 Phase 3。
    """

    convex_sets = model.get_boundary_convex_sets(model.theta[0])
    model.set_mst(convex_sets)
    customer_index = {city: index for index, city in enumerate(model.cities)}
    assignment = np.full(len(model.cities), -1, dtype=np.int64)
    for depot_index, depot in enumerate(model.depots):
        for city in model.groups[depot]:
            assignment[customer_index[city]] = depot_index
    if np.any(assignment < 0):
        raise RuntimeError('MST 分组没有覆盖全部客户。')
    return [int(value) for value in assignment]


def resolve_conda_python(conda_root: Path, environment: str) -> Path:
    """
    解析某个论文环境自己的 Python 解释器。

    输入：Anaconda/Miniconda 根目录和环境名。
    输出：Windows 或 Linux 上对应的解释器路径。
    逻辑：优先检查 Windows 布局，再检查服务器常见的 POSIX 布局。
    """

    conda_root = Path(conda_root)
    candidates = (
        conda_root / 'envs' / environment / 'python.exe',
        conda_root / 'envs' / environment / 'bin' / 'python',
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'找不到 Conda 环境 {environment!r} 的 Python 解释器。')


def build_adapter_command(
    method: Phase1MethodSpec,
    *,
    dev_root: Path,
    conda_root: Path,
    adapter_root: Path,
    instance_path: Path,
    output_path: Path,
    seed: int,
    checkpoint: Path | None = None,
) -> list[str]:
    """
    构造一个不经过 shell 的外部论文推理命令。

    输入：方法配置、机器路径、统一实例、输出路径、随机种子和可选检查点。
    输出：可直接交给 subprocess.run 的参数列表。
    逻辑：每个方法使用自己的 Conda Python，但共享同一种文件协议。
    """

    # 子进程工作目录会切换到论文仓库，因此跨进程文件路径必须在此处绝对化。
    # absolute() 保留 Windows 临时目录可能使用的 8.3 路径表示，同时消除相对路径。
    absolute_dev_root = Path(dev_root).absolute()
    absolute_conda_root = Path(conda_root).absolute()
    absolute_adapter_root = Path(adapter_root).absolute()
    absolute_instance_path = Path(instance_path).absolute()
    absolute_output_path = Path(output_path).absolute()
    command = [
        str(resolve_conda_python(absolute_conda_root, method.conda_environment)),
        str(absolute_adapter_root / method.adapter_file),
        '--paper-root',
        str(absolute_dev_root / method.repository),
        '--instance',
        str(absolute_instance_path),
        '--output',
        str(absolute_output_path),
        '--seed',
        str(int(seed)),
    ]
    if checkpoint is not None:
        command.extend(['--checkpoint', str(Path(checkpoint).absolute())])
    return command


@dataclass(frozen=True)
class MethodRunResult:
    """记录一次外部方法调用的退出状态、耗时与日志位置。"""

    method: str
    return_code: int
    elapsed_seconds: float
    prediction_path: Path
    stdout_path: Path
    stderr_path: Path


def build_adapter_environment(
    method: Phase1MethodSpec,
    conda_root: Path,
    *,
    platform_name: str | None = None,
) -> dict[str, str]:
    """
    构造论文适配器子进程的运行环境。
    输入：方法注册项、Conda 根目录和可选平台名；输出：继承变量并补充动态库路径的环境字典。
    逻辑：Linux 下加入环境 lib、PyTorch lib 和拆分式 NVIDIA wheel 目录，兼容旧 CUDA 扩展。
    """

    environment = os.environ.copy()
    platform_name = os.name if platform_name is None else platform_name
    if platform_name == 'nt':
        return environment

    environment_prefix = Path(conda_root).absolute() / 'envs' / method.conda_environment
    library_paths = [environment_prefix / 'lib']
    library_paths.extend(environment_prefix.glob('lib/python*/site-packages/torch/lib'))
    library_paths.extend(environment_prefix.glob('lib/python*/site-packages/nvidia/*/lib'))
    existing_paths = [str(path) for path in library_paths if path.is_dir()]
    inherited_path = environment.get('LD_LIBRARY_PATH')
    if inherited_path:
        existing_paths.append(inherited_path)
    environment['LD_LIBRARY_PATH'] = os.pathsep.join(existing_paths)
    return environment


def run_method_adapter(
    method: Phase1MethodSpec,
    *,
    dev_root: Path,
    conda_root: Path,
    adapter_root: Path,
    instance_path: Path,
    result_directory: Path,
    seed: int,
    checkpoint: Path | None = None,
    timeout_seconds: float | None = None,
) -> MethodRunResult:
    """
    在论文自己的 Conda 环境中运行一个第一阶段适配器。

    输入：方法及路径配置、实例、结果目录、种子、检查点和可选超时。
    输出：包含退出码、耗时和产物位置的 MethodRunResult。
    逻辑：标准输出与错误输出分别落盘，便于批量实验中定位单篇论文失败原因。
    """

    result_directory = Path(result_directory).absolute()
    result_directory.mkdir(parents=True, exist_ok=True)
    prediction_path = result_directory / 'prediction.json'
    stdout_path = result_directory / 'stdout.log'
    stderr_path = result_directory / 'stderr.log'
    command = build_adapter_command(
        method,
        dev_root=dev_root,
        conda_root=conda_root,
        adapter_root=adapter_root,
        instance_path=instance_path,
        output_path=prediction_path,
        seed=seed,
        checkpoint=checkpoint,
    )
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=Path(dev_root).absolute() / method.repository,
        env=build_adapter_environment(method, conda_root),
        text=True,
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    elapsed_seconds = time.perf_counter() - started
    stdout_path.write_text(completed.stdout, encoding='utf-8')
    stderr_path.write_text(completed.stderr, encoding='utf-8')
    return MethodRunResult(
        method=method.key,
        return_code=int(completed.returncode),
        elapsed_seconds=float(elapsed_seconds),
        prediction_path=prediction_path,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )


def evaluate_prediction(oracle: Any, instance: PartitionInstance, prediction: PartitionPrediction) -> dict:
    """
    使用固定的原始 Phase 2+3 对外部方法划分进行真实复核。

    输入：共享真实评价器、统一实例和外部划分结果。
    输出：带方法身份、推理耗时及真实路线成本的字典。
    逻辑：先验证划分协议，再调用同一个 oracle，禁止使用论文原生目标充当最终成本。
    """

    prediction.validate(instance)
    exact = oracle.evaluate(prediction.assignment)
    return {
        'method': prediction.method,
        'instance_id': prediction.instance_id,
        'inference_seconds': prediction.inference_seconds,
        'predicted_objective': prediction.predicted_objective,
        **exact,
    }
