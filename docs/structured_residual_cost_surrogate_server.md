# 道路解析锚点残差成本代理服务器实验

## 实验目标

本流水线生成同一客户实例的多种仓库划分，并使用主论文 Phase 2+3 求解器产生真实仓库组成本。成本代理仍以“一个仓库及其客户组”为预测单元，不负责客户划分。

一次正式运行包括：

1. 对 50、100、150 客户实例生成 MST、最近仓库、均衡、局部扰动和随机均衡分区；
2. 并行求解每个分区的 Phase 2+3 真实成本，并按分区原子保存 NPZ；
3. 在新多分区数据上重新训练和评价七种现有方法；
4. 执行 E5 解析锚点选择、E6 多分区与求和一致性消融；
5. 执行 E7 五种子 Proposed 与校准 GANCP 正式比较；
6. 按源客户实例进行配对 bootstrap，并打包全部结果。

## 一次执行

在服务器仓库根目录运行：

```bash
conda activate MA-FSTSP
bash scripts/run_structured_residual_cost_surrogate_linux.sh \
  261202-structured-residual-cost-surrogate
```

脚本默认使用：

- 50、100、150 客户；
- 每种规模50个训练源实例和50个独立测试源实例；
- 每个源实例最多5种分区；
- 16个并行实例进程；
- 每个进程8个 CP-SAT worker，总计最多128个 CPU worker；
- 每个仓库组300秒 Set-TSP 时限；
- 流水线总地址空间上限约1 TB，每个求解进程约62.5 GB。

同一命令可以直接重复执行。标签生成器会跳过已完成 NPZ，七方法和 E5-E7 会跳过已有的完成报告。

## 计算规模

默认配置最多产生：

- 训练：`3 × 50 × 5 = 750` 个完整分区；
- 测试：`3 × 50 × 5 = 750` 个完整分区；
- 每个分区最多5个非空仓库组。

不同分区会复用完全相同的仓库客户组真实成本，因此单个源实例内部启用组级缓存。实际 Phase 2+3 调用次数通常低于理论上限，但正式标签生成仍可能持续较长时间。

## 常用参数

减少并行进程、增加单个 CP-SAT 的线程数：

```bash
PARALLEL_INSTANCES=8 \
SOLVER_WORKERS_PER_JOB=16 \
bash scripts/run_structured_residual_cost_surrogate_linux.sh \
  261202-structured-residual-cost-surrogate
```

只生成三种主要分区以缩短标签时间：

```bash
PARTITION_STRATEGIES="mst nearest perturb" \
bash scripts/run_structured_residual_cost_surrogate_linux.sh \
  261202-structured-residual-cost-surrogate-3p
```

已有完整标签，只重新训练模型：

```bash
GENERATE_TRAINING=0 \
GENERATE_HELDOUT=0 \
bash scripts/run_structured_residual_cost_surrogate_linux.sh \
  261202-structured-residual-cost-surrogate
```

使用 GPU 训练神经模型时：

```bash
DEVICE=cuda \
bash scripts/run_structured_residual_cost_surrogate_linux.sh \
  261202-structured-residual-cost-surrogate
```

如最终决定取消 Set-TSP 时限，训练集和测试集必须同时使用同一设置：

```bash
SOLVER_TIME_LIMIT_SECONDS=0 \
bash scripts/run_structured_residual_cost_surrogate_linux.sh \
  261202-structured-residual-cost-surrogate-no-limit
```

不要在已经包含300秒标签的运行目录中改成无限时续跑；应使用新的运行编号。

## 数据隔离

一个源客户实例的所有分区共享 `source_instance_id`。训练、验证和测试切分首先按源实例聚类，再展开为分区，因此 MST、balanced 等兄弟分区不会跨集合泄漏。

E5 只使用验证集完整分区 WAPE 选择解析锚点。E6 和 E7 读取冻结的选择结果，不使用测试标签决定锚点结构。E7 的 bootstrap 也按源客户实例聚类，避免把同一客户集合的多个分区误当成独立样本。

## 结果结构

```text
results/261202-structured-residual-cost-surrogate/
├── run.log
├── multi_partition_training_data/
│   ├── dataset_manifest.json
│   └── *-p??-策略-manhattan_1k-{50,100,150}.npz
├── multi_partition_heldout_data/
├── seven_method_multi_partition_benchmark/
│   ├── experiment_report.json
│   ├── summary.md
│   └── methods/
└── structured_residual_experiments/
    ├── e5_anchor_metrics.csv
    ├── e5_anchor_selection.json
    ├── e5_summary.md
    ├── e6_data_and_sum_metrics.csv
    ├── e6_summary.md
    ├── e7_aggregate_metrics.csv
    ├── e7_bootstrap.json
    ├── e7_summary.md
    ├── experiment_report.json
    └── formal_runs/
```

完成后下载：

```text
results/261202-structured-residual-cost-surrogate.tar.gz
```

建议解压到本地：

```text
results/服务器运行结果下载/261202-structured-residual-cost-surrogate/
```
