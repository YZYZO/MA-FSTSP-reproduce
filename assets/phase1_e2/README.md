# E2 冻结成本代理资产

`proposed_multi_no_sum_seed_261202.pt` 是 E2 客户划分训练统一使用的冻结成本代理。

- 来源实验：`261202-structured-residual-cost-surrogate`
- 配置：`proposed_multi_no_sum`
- 随机种子：`261202`
- 文件大小：`373178` 字节
- SHA-256：`3B31EE5901C161933A7B987DCA6946BB75640B24ADFF20EE972782007252CB04`
- 独立测试分区 WAPE：`4.599%`
- 独立测试分区 MAE：`2.036`
- 独立测试 Spearman：`0.9831`

该模型仅作为 E2 训练和模型选择时的快速近似奖励。十种方法的最终优劣必须在相同的真实 Phase 2+3 求解协议下复核，不能直接把代理成本当作论文最终结果。
