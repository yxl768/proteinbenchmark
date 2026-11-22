# 评分与诊断入口

旧实验的组合问答 v2、原生扩展、口袋剩余配对及两批严格筛查可从各自的基础实现逐字节重建。新检出在项目根目录运行 `python -m evaluation.frozen_sources --output evaluation`，再通过原模块名运行实验或复算。恢复命令会核对冻结 SHA-256。

| 新命令 | 原实现 | 用途 |
|---|---|---|
| `python -m evaluation.evaluate --help` | `conformation_grounding.paper_evaluate` | 核心接触、蛋白宏平均、分组bootstrap、变化/稳定子集、证据PairAcc与技术失败 |
| `python -m evaluation.pilot_evaluate --help` | `conformation_grounding.evaluate` | 历史先导评分 |
| `python -m evaluation.gating_evaluate --help` | `conformation_grounding.gating_evaluate` | 门控辅助评分 |
| `python -m evaluation.offline_representation --help` | 本模块 | 冻结当前开发特征、离线 ESM3 前向、按保守分组拟合小探针 |
| `python -m evaluation.heldout_representations_20261106 --help` | 本模块 | 在开发集锁定探针后，对全主留出集执行 ESM3/DPLM2 原生编码 |
| `python -m evaluation.score_heldout_representations_20261106 --help` | 本模块 | 固定分母评分、覆盖率、逐种子、分组区间与配对差值 |
| `python -m evaluation.audit_heldout_representations_20261106 --help` | 本模块 | 独立重算保存头、逐题两态预测、原始主链支持与碰撞证据 |

在项目根目录运行；参数与原命令一致。评分真值入口见 [labels_private索引](../labels_private/INDEX.md)，输出入口见 [results](../results/README.md)。未评估、未运行和完成后的零分沿用原评分器的区别。

实现仍位于 `conformation_grounding/`，冻结源码保留原字节；本目录提供分类命令入口。目录名称不构成标签访问控制；本工作目录包含评分器侧答案，不能整体当作模型输入包或公开包。

11月5日新增离线诊断的协议、探针统计和小型包运行方法见[复现说明](../docs/offline_experiments_20261105/REPRODUCE.md)。新模块位于本目录，未改动原冻结评分器。

11月6日的[正式留出复现说明](../docs/heldout_representations_20261106/REPRODUCE.md)另含一次固定 SE(3) 检查。该轨为完整原生主链上的冻结表示与小探针，不能当作 27B 或 Prot2Chat 问答结果。
