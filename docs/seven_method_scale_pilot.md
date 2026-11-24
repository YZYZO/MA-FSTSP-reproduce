# 七种成本代理的 50/100/150 客户扩规模实验

## 实验目标

在固定 Manhattan 1K 路网上，把七篇论文的核心方法用于 MA-FSTSP 的 Phase 2+3 成本代理与候选搜索，比较它们在客户规模增大后的最终真实配送成本。实验不把训练时间或求解时间纳入优化目标。

## 配对设计

- 客户规模：50、100、150。
- 每个规模：严格测试集中的三个固定实例，共九个实例。
- 方法：Learn to Formulate、NEO-LRP、SABLEA、Districting-Routing、GANCP、Decision-Focused LTR、Learning to Delegate。
- 随机种子：所有方法统一使用 `261123`。
- 搜索预算：统一使用固定搜索参数；每个方法、每个实例最多进行四次真实 Phase 2+3 复核，其中包含 MST 基线。
- 真实缓存：同一实例的七种方法共享已经算出的仓库组成本；不同实例之间不共享。
- 训练：每个初始代理只训练一次。SABLEA 在每个测试实例开始前复制相同初始 Kriging 代理，防止前一个测试实例的主动学习结果泄漏到后一个实例。

完整矩阵为 `7 方法 × 3 规模 × 3 实例 = 63` 个配对任务，最多包含 `63 × 4 = 252` 个候选级真实复核名额。仓库组缓存命中会减少实际重复求解次数，但不会增加任何方法的候选预算。

## 运行与恢复

正式运行：

```powershell
& "D:\Anaconda3\envs\MA-FSTSP\python.exe" scripts\run_seven_method_scale_pilot.py `
  --output-dir results\seven_method_scale_pilot\261124-scale-3x3 `
  --customer-sizes 50 100 150 `
  --instances-per-size 3 `
  --exact-budget 4
```

中断后从同一输出目录恢复：

```powershell
& "D:\Anaconda3\envs\MA-FSTSP\python.exe" scripts\run_seven_method_scale_pilot.py `
  --output-dir results\seven_method_scale_pilot\261124-scale-3x3 `
  --resume
```

运行器会在每种方法完成后原子更新报告。已经完成的方法会被跳过，未完成的方法从当前实例继续。

## 汇总

```powershell
& "D:\Anaconda3\envs\MA-FSTSP\python.exe" scripts\analyze_seven_method_scale_pilot.py `
  results\seven_method_scale_pilot\261124-scale-3x3\experiment_report.json
```

汇总产物包括：

- `scale_instance_table.csv`：每个实例、每种方法的真实成本与诊断；
- `scale_analysis.json`：可供后续绘图和统计分析的结构化结果；
- `scale_analysis.md`：按客户规模汇总平均改进、中位改进、成功率、选择后悔与候选池排序相关性。

三个实例只能用于首轮趋势判断，不足以支持显著性结论。若 150 客户规模出现较多 Phase 2 接近 120 秒时限的仓库组，应先增加真实求解时限或单独报告截断偏差，再扩充重复次数。
