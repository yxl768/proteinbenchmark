# 同序列异构象 Benchmark

2026-12-03 冻结交付以 [主稿](conformation_grounding/docs/MANUSCRIPT.md) 和 [补充材料](conformation_grounding/docs/SUPPLEMENT.md) 使用的实验为准。包含接触、固定距离、功能门控、固定及自主工具、表示探针、等 FLOPs 训练、前瞻口袋、BSA、组合推理和 ATLAS 快照。

| 目录 | 内容 |
| --- | --- |
| [data_manifest](conformation_grounding/data_manifest) | 数据集、源版本、精确序列组、准入和排除记录、文件校验和 |
| [splits](conformation_grounding/splits) | 冻结开发／留出划分、训练／验证划分和家族隔离证据 |
| [structures](conformation_grounding/structures) | 原始沉积结构引用、SHA-256、标准化 Cα 坐标 |
| [mapping](conformation_grounding/mapping) | 原始链和查询残基编号的双向映射 |
| [labels_private](conformation_grounding/labels_private) | 评测器真值和独立复算记录 |
| [questions](conformation_grounding/questions) | 单态及双态模型可见请求 |
| [baselines](conformation_grounding/baselines) | 冻结推理与训练入口、探针头和工具流程 |
| [evaluation](conformation_grounding/evaluation) | 冻结评分、组置信区间、失败分类和图表生成 |
| [configs](conformation_grounding/configs) | 版本锁、评分阈值、精度、种子和预算 |
| [results](conformation_grounding/results) | 18,892 条响应、工具轨迹、逐行失败表及汇总 |
| [docs](conformation_grounding/docs) | 研究文稿、数据卡、模型接入说明与复现步骤 |

阅读 [导师汇报](conformation_grounding/docs/PROGRESS_REPORT.md)，或从 [复现说明](conformation_grounding/docs/REPRODUCE.md)、[数据卡](conformation_grounding/docs/DATA_CARD.md) 或 [模型接入说明](conformation_grounding/docs/MODEL_ADAPTERS.md) 开始。仓库含冻结评测真值，模型运行环境只挂载指定题面及所需输入。

[原始结构归档](https://github.com/yxl768/proteinbenchmark/releases/tag/v2026.12.03)保存 438 份 mmCIF。交付树中的标准化坐标、双向映射及评测文件由[校验清单](conformation_grounding/data_manifest/MANIFEST.json)覆盖。
