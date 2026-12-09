# 同序列异构象条件下大语言模型的蛋白质三维结构依据能力评测

项目固定蛋白质序列与问题，改变实际输入构象，评价残基接触与距离变化、口袋开放程度和界面几何。实验按原方案E1核心能力、E2输入消融、E3必要对照、E4工具作用、E5表示瓶颈、E6迁移与改进组织。

[原研究方案](conformation_grounding/docs/reference/同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md) · [研究主稿](conformation_grounding/docs/MANUSCRIPT.md) · [实验进度](conformation_grounding/docs/PROGRESS_REPORT.md)

接触测试集包含223对构象、2,006道配对题，按同源关系和数据复用情况合并为132组。项目保存21,531条模型回答、28个探针及438份接触原始结构的引用与校验和，扩展来源另保存17份mmCIF。

原生多链问答覆盖四个复合物体系、30道几何题和450条回答。实验设置与分体系结果见[补充材料S10](conformation_grounding/docs/SUPPLEMENT.md#s10-原生多链问答)，原生读出与交换对照见[复算结果](conformation_grounding/results/native_results.json)。

12月9日[独立家族扩展](conformation_grounding/docs/INDEPENDENT_FAMILIES.md)完成222条新答卷：功能距离新增两个确认家族，BSA新增一个，角度与计数新增一个；另两个界面体系作为诊断集。家族级样本量设计已完成，严格口袋新增合格家族为零，各端点仍未达到93个确认家族的目标。

12月10日补入55条E3原始答卷，并统一[统计口径](conformation_grounding/docs/STATISTICS.md)、[对照总表](conformation_grounding/docs/E3_CONTROLS.md)、[筛选与输入审核](conformation_grounding/docs/DATA_AUDIT.md)。最新图的距离隔离敏感性子集为57题／43家族。[同检查点单态／双态比较及工具拆解](conformation_grounding/docs/SINGLE_DUAL_AND_TOOLS.md)覆盖13个检查点与357次工具返回。V图像轨道尚未运行。

| 目录 | 原方案中的用途 |
|---|---|
| [data_manifest](conformation_grounding/data_manifest) | 原始来源、版本、精确序列组和排除日志 |
| [splits](conformation_grounding/splits) | 蛋白／家族隔离的训练、开发、冻结测试划分 |
| [structures](conformation_grounding/structures) | 原始结构引用与标准化结构，附校验和 |
| [mapping](conformation_grounding/mapping) | 原始链和残基编号的双向映射 |
| [labels_private](conformation_grounding/labels_private) | 评测器侧几何真值和独立复算记录 |
| [questions](conformation_grounding/questions) | 不含答案的单态及双态问题 |
| [baselines](conformation_grounding/baselines) | 模型适配与固定工具流程 |
| [evaluation](conformation_grounding/evaluation) | 评分、置信区间和失败分类 |
| [configs](conformation_grounding/configs) | 阈值、工具版本、模型版本和预算 |
| [results](conformation_grounding/results) | 原始模型响应、工具日志和汇总表 |
| [docs](conformation_grounding/docs) | 数据卡、模型接入说明、重现实验说明 |

数据来源、划分与数值容差见数据卡，结果表及失败类型见补充材料。重现实验说明提供重新评分、独立几何复算和绘图命令。

[数据卡](conformation_grounding/docs/DATA_CARD.md) · [补充材料](conformation_grounding/docs/SUPPLEMENT.md) · [模型接入说明](conformation_grounding/docs/MODEL_ADAPTERS.md) · [重现实验说明](conformation_grounding/docs/REPRODUCE.md)

438份原始mmCIF通过GitHub Release提供，交付文件由SHA-256清单校验。

[原始结构归档](https://github.com/yxl768/proteinbenchmark/releases/tag/v2026.12.03) · [文件校验和](conformation_grounding/data_manifest/MANIFEST.json)
