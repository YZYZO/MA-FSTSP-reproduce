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

## 隔离诊断与本机停止条件

正式审计运行到 `21/36` 后，多次在实例 `150__0003` 的单线程 600 秒配置发生整机黑屏。为区分代码资源问题与机器级错误，新增以下保护：

- 每个仓库组在全新 Python 子进程中求解；
- CP-SAT 配置 `max_memory_in_mb=2048`；
- 父进程每秒记录工作集和页面文件用量，工作集超过 4096 MB 时终止子进程；
- 即时记录构模、模型导出、搜索开始、搜索完成和 Phase 3 阶段；
- 开启 CP-SAT 搜索日志，并可导出二进制模型供不同 OR-Tools 版本复核。

失败实例的实际模型包含 `254274` 个变量、`13306` 个约束和 `242064` 个目标项。30 秒单线程诊断在 OR-Tools 9.11、9.14 和 9.15 下均正常返回 `UNKNOWN`，没有发生进程崩溃。完整 120 秒 Phase 2+3 诊断也成功得到历史一致成本 `26.789915903046218`。

采用隔离子进程恢复正式审计后，第 `22/36` 项单线程 600 秒求解成功：Phase 2 为约 606 秒，Phase 3 为约 68 秒，峰值工作集约 3159 MB。第 `23/36` 项在搜索约 253 秒时再次整机黑屏；死机前工作集约 2203 MB，低于 4096 MB 警戒线，且求解器已经找到可行解。因此该次黑屏不能解释为 Python 缓存累积或工作集越界。

本次重启后新增 `WHEA-Logger Event ID 1`。原始记录包含与此前错误相同的 UEFI/SoC Firmware Error Record 分区 GUID。审计在本机停止于 `22/36`，不得继续自动恢复；剩余试验应迁移到稳定服务器或完成 BIOS、供电、内存和主板检查后再运行。

隔离恢复命令保留如下，仅用于稳定机器：

```powershell
& "D:\Anaconda3\envs\MA-FSTSP\python.exe" scripts\run_phase2_determinism_audit.py `
  --output-dir results\phase2_determinism_audit\261125-formal `
  --time-limits 120 300 600 `
  --repeats 3 `
  --solver-memory-mb 2048 `
  --watchdog-memory-mb 4096 `
  --isolated-trials `
  --resume
```
