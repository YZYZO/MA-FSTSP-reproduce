# 七种成本代理服务器实验

## 实验内容

该入口只比较七种方法在统一 MA-FSTSP 数据上的**仓库组绝对成本预测能力**。客户划分仍由主论文的 MST、强化学习或其他外部策略完成，不作为成本代理的输出。

一次正式运行包含：

1. 检查主环境和路网、训练历史；
2. 运行本次新增的独立测试；
3. 为 50、100、150 客户分别生成 50 个训练/验证实例和 50 个未见测试实例；
4. 使用每仓库组 300 秒、服务器可见全部 CPU、约 1 TB 内存上限的 Phase 2+3 协议生成真实标签；
5. 在相同训练、验证和外部测试集上训练七种成本代理；
6. 保存组级预测、完整分区求和预测、分层指标、检查点和运行环境；
7. 把整个运行目录打包为 `tar.gz`。

测试实例逐个保存。机器、SSH 或脚本中断后，已完成实例不会丢失；使用相同运行身份重新执行即可继续。

## 服务器准备

正式基准需要固定路网：

- `datasets/nyc_1024.graphml`：固定 Manhattan 1K 路网。

正式脚本默认重新生成训练/验证和测试两批数据，确保二者都使用 300 秒时限、相同 worker 数、相同随机种子和约 1 TB 进程内存上限。脚本通过 `nproc` 读取当前进程可见 CPU；在128核服务器上，每个 CP-SAT 仓库组会使用128个 worker。不同协议的旧 NPZ 不会混入正式结果。

七篇论文原仓库不需要同时放进本实验目录，也不需要逐个激活七个 Conda 环境。正式统一实验只使用 `MA-FSTSP-reproduce` 的主环境；七个原环境只用于核对作者代码。

## 一次执行

先激活主项目环境，再在仓库根目录运行：

```bash
conda activate MA-FSTSP
bash scripts/run_all_cost_surrogate_experiments_linux.sh 261129-seven-cost-surrogate-128c
```

旧的 `261128-seven-cost-surrogate` 使用“单线程、无时限”协议，不能在新协议下继续复用。保留旧目录作为诊断证据，并使用上面的新运行编号重新开始。生成器会核对续跑清单，发现 worker 数、时限或采样身份变化时直接拒绝混合。

脚本不安装依赖。服务器总内存按 2 TB 计算，默认同时设置 Linux 进程地址空间和 OR-Tools 内部上限为 `1,000,000 MB`，给操作系统、文件缓存和其他进程保留接近一半空间。默认使用 CPU；如主环境和服务器 GPU 均已正确配置，可显式指定：

```bash
DEVICE=cuda bash scripts/run_all_cost_surrogate_experiments_linux.sh 261129-seven-cost-surrogate-128c
```

如服务器同时还运行其他大任务，可进一步降低上限：

```bash
PROCESS_MEMORY_LIMIT_MB=750000 \
bash scripts/run_all_cost_surrogate_experiments_linux.sh 261129-seven-cost-surrogate-128c
```

中断后使用完全相同的命令继续。不要更换运行身份，否则会创建另一批结果。

常用覆盖参数：

```bash
HISTORY_DIR=/data/ma-fstsp/train_history \
PYTHON_BIN=/opt/conda/envs/MA-FSTSP/bin/python \
bash scripts/run_all_cost_surrogate_experiments_linux.sh 261129-seven-cost-surrogate-128c
```

已有协议一致的训练集与外部测试集、不希望重新生成时：

```bash
GENERATE_TRAINING=0 \
GENERATE_HELDOUT=0 \
HISTORY_DIR=/data/ma-fstsp/training_data \
bash scripts/run_all_cost_surrogate_experiments_linux.sh 261129-seven-cost-surrogate-128c
```

此时训练 NPZ 必须位于 `HISTORY_DIR`，外部测试 NPZ 必须已位于
`results/261129-seven-cost-surrogate-128c/heldout_data/`。如果两个目录都含有
`dataset_manifest.json`，基准程序会核对 Phase 2+3 标签协议并拒绝混用不同协议。

## 结果结构

```text
results/261129-seven-cost-surrogate-128c/
├── run.log
├── training_data/
│   ├── dataset_manifest.json
│   └── *-manhattan_1k-{50,100,150}.npz
├── heldout_data/
│   ├── dataset_manifest.json
│   └── *-manhattan_1k-{50,100,150}.npz
└── cost_surrogate_benchmark/
    ├── experiment_report.json
    ├── run_state.json
    ├── summary.md
    └── methods/
        └── 方法名/
            ├── method_report.json
            ├── group_predictions.csv
            ├── partition_predictions.csv
            └── surrogate.pt 或 surrogate.joblib
```

同级还会生成：

```text
results/261129-seven-cost-surrogate-128c.tar.gz
```

下载时优先复制该压缩包。解压后可把整个目录放到本地
`results/服务器运行结果下载/261129-seven-cost-surrogate-128c/`，再进行统一分析。

## 结果解释边界

当前每个完整实例只有一个 MST 分区。实验能够可靠比较仓库组成本回归和五个仓库组求和后的完整分区成本误差，但不能据此判断模型在“同一实例多个候选分区”中的排序能力。后续强化学习或搜索阶段产生多个新分区后，还需要单独建立候选分区测试集。
