# Phase 2 Set-TSP 可重复性审计

## 目的

在生成每个规模 50 个新测试实例前，先确定 150 客户大仓库组的真实评价是否稳定。审计只重复求解相同仓库组，不训练或比较成本代理。

## 审计对象

从原扩规模实验的三个 150 客户严格测试实例中，分别选择 MST 基线客户数最多的仓库组：

- `20260825-112859-manhattan_1k-150__0000`
- `20260825-112859-manhattan_1k-150__0003`
- `20260825-112859-manhattan_1k-150__0007`

每项配置独立重建模型并重复三次，禁止使用仓库组缓存。

## 配置矩阵

| 配置 | CP-SAT 线程 | 时限 | 重复次数 |
|---|---:|---:|---:|
| 当前自动并行基准 | 自动 | 120 秒 | 3 |
| 确定性短时限 | 1 | 120 秒 | 3 |
| 确定性中时限 | 1 | 300 秒 | 3 |
| 确定性长时限 | 1 | 600 秒 | 3 |

全部配置固定随机种子 `261123`，相对 gap 目标保持 `1e-4`。总计 36 次大仓库组求解。

## 记录字段

每次求解保存：

- CP-SAT 状态与是否找到可行解；
- Set-TSP 目标值、best objective bound、relative gap；
- 求解器 wall time、冲突数、分支数；
- 配置时限、相对 gap、随机种子和线程数；
- Phase 2/3 用时、最终仓库组配送成本和访问顺序；
- 异常类型与消息。

每个“实例—配置”汇总成功率、成本范围、成本变异系数、平均/最大 gap 和不同访问顺序数量。

## 正式命令

```powershell
& "D:\Anaconda3\envs\MA-FSTSP\python.exe" scripts\run_phase2_determinism_audit.py `
  --output-dir results\phase2_determinism_audit\261125-formal `
  --time-limits 120 300 600 `
  --repeats 3
```

该审计可能运行数小时。完成后再根据成本稳定性、可行率和 gap 选择 50 实例正式实验的统一 Phase 2 协议。

机器中断后从同一目录恢复：

```powershell
& "D:\Anaconda3\envs\MA-FSTSP\python.exe" scripts\run_phase2_determinism_audit.py `
  --output-dir results\phase2_determinism_audit\261125-formal `
  --time-limits 120 300 600 `
  --repeats 3 `
  --resume
```

恢复时会跳过成功或失败但已经完整落盘的试验，只重做死机时尚未写入报告的当前试验。
