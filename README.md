# 同序列异构象条件下大语言模型的蛋白质三维结构依据能力评测

[2026 年 12 月 30 日四任务交付](conformation_grounding/docs/20261230/README.md)覆盖 1,034 题、185 个联合家族与 428 个 PDB 条目，包含冻结题面、结构和映射、家族划分及 T4 新题预算复测。

历史交付版本 [v2026.12.10.1](https://github.com/yxl768/proteinbenchmark/tree/v2026.12.10.1) 的[完整实验索引](conformation_grounding/docs/EXPERIMENT_INDEX.md)对应30个正式问答数据集，并单列表示探针、程序基线与校准记录。

固定蛋白质序列与问题，改变实际输入构象，评价残基接触、距离变化、口袋开放程度和界面几何。2026年12月10日版包含223个接触构象对、2,006道配对题、22,633条正式模型回答和28个探针。

[交付与下载](conformation_grounding/docs/DELIVERY.md) · [实验报告](conformation_grounding/docs/PROGRESS_REPORT.md) · [研究主稿](conformation_grounding/docs/MANUSCRIPT.md) · [补充材料](conformation_grounding/docs/SUPPLEMENT.md)

## 实验与结果

| 原方案实验 | 本版结果 |
|---|---|
| E1 核心能力 | 三个通用配置各2,006道接触题；Prot2Chat覆盖共同146题。另有86道一般距离题及19道功能相关距离题 |
| 非模型基线 | 2,006题标签频率／恒定预测，以及601个题面几何程序请求；原始记录与复算入口随包提供 |
| E2 输入消融 | S/C/E/V/F/T六类访问均有运行；同一完整视觉模型比较64题V/C/F/S，并完成512次单字母补测 |
| E3 必要对照 | 286行条件成绩、198条失败案例；交换、SE(3)、重编号、匿名化、重复构象、缺失证据及32题天然区域外变化 |
| E4 工具作用 | 固定几何工作流与agent比较，357次历史工具返回从坐标复算 |
| E5 表示瓶颈 | 28个冻结探针、结构重建及共同支持比较；按最新家族图另报隔离敏感性 |
| E6 迁移与改进 | 四种监督×三个种子，12次训练；原测试集及32题／16家族隔离子集分别评分 |

接触PairAcc Micro为Qwen3.5-9B BF16 659/2,006、Qwen3.5-27B BF16 741/2,006、GPT-OSS-20B MXFP4 1,449/2,006。Macro、证据正确率和区间见实验报告。派生几何事实改善距离回答，配对监督相对单态监督的准确率差值区间包含零。

功能距离现有19题／11个联合家族，其中E6隔离12题／9家族。BSA统一面板为七构象对／四家族；角度和区域计数各覆盖三个家族。严格口袋保留PPT、PRPP两个独立案例，四批1,081条筛查记录未新增合格家族。原生多链问答另覆盖四个复合物体系、450条回答。

[共同题集比较](conformation_grounding/docs/COMMON_PANELS.md) · [实答、拒答与技术失败](conformation_grounding/docs/ANSWER_DISPOSITION.md) · [统计口径](conformation_grounding/docs/STATISTICS.md) · [连续误差与成本](conformation_grounding/docs/NUMERIC_AND_COST.md)

## 数据与来源

| 目录 | 交付内容 |
|---|---|
| [data_manifest](conformation_grounding/data_manifest) | 来源、版本、精确序列组、排除日志与SHA清单 |
| [splits](conformation_grounding/splits) | 冻结训练、开发、测试索引 |
| [structures](conformation_grounding/structures) | 原始结构引用、标准化坐标与校验和 |
| [mapping](conformation_grounding/mapping) | 链和残基编号的双向映射 |
| [labels_private](conformation_grounding/labels_private) | 评测器真值及独立复算记录 |
| [questions](conformation_grounding/questions) | 无答案的单态与双态问题 |
| [baselines](conformation_grounding/baselines) | 模型适配、固定工具流程及冻结请求包 |
| [evaluation](conformation_grounding/evaluation) | 评分、置信区间、失败分类与打包 |
| [configs](conformation_grounding/configs) | 阈值、工具和模型版本、预算与种子 |
| [results](conformation_grounding/results) | 原始答卷、工具日志、逐题分数与汇总 |
| [docs](conformation_grounding/docs) | 报告、数据卡、模型接入及重现说明 |

原始mmCIF按SHA去重共535份；其中438份接触来源由[既有Release](https://github.com/yxl768/proteinbenchmark/releases/tag/v2026.12.03)提供，扩展来源包随本版保存。历史9B全部4,012条及27B早期128条回答已恢复完整权重预检来源链。分层数据核验按项目修订由AI执行。

[数据卡](conformation_grounding/docs/DATA_CARD.md) · [筛选与泄漏审核](conformation_grounding/docs/DATA_AUDIT.md) · [探针家族复核](conformation_grounding/docs/PROBE_FAMILY_AUDIT.md) · [历史运行来源](conformation_grounding/docs/HISTORICAL_PROVENANCE.md)

## 重现与版本范围

在`conformation_grounding`目录安装`configs/requirements-replay.txt`，运行`python evaluation/reproduce.py --output ../reproduced`。程序核对文件SHA、重新评分原注册表22,579条与新S对照54条，并重建28个探针的预测。完整命令见[重现实验说明](conformation_grounding/docs/REPRODUCE.md)。

同配置S补测共480条计划请求，已收回54条，全部合规拒答；12月10日19:30刷新作业表，其余426条对应的四个作业仍在等待GPU。部分历史资源记录和货币账单仍待补回。[作业状态与原始证据](conformation_grounding/docs/SEQUENCE_CONTROLS_STATUS.md)。

[原方案](conformation_grounding/docs/reference/同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md)以E1–E4为最小完整研究，E5–E6为可选实验。口袋与界面按实际独立体系数报告，[家族与筛选记录](conformation_grounding/docs/INDEPENDENT_FAMILIES.md)保存已完成的补测和排除结果。

[机器可读交付记录](conformation_grounding/data_manifest/delivery_20261210.json) · [逐文件SHA-256](conformation_grounding/data_manifest/MANIFEST.json) · [模型接入说明](conformation_grounding/docs/MODEL_ADAPTERS.md)
