# 重现实验说明

独立家族扩展的样本量可单独复算：`python evaluation/design_joint_family_extension.py --output ../recomputed_joint_sample_size.json`。程序合并完整联合图中的先导记录，再按冻结区间宽度计算规划数量。初版先导评分保留在`design_family_extension.py`与`design_composition_extension.py`。[扩展来源归档](../data_manifest/family_extension_evidence_20261209.zip)保存候选、几何筛查及新输入所需的原始结构。

以下命令从conformation_grounding目录运行，使用Python 3.10及以上版本。本次使用Python 3.13。

## 重新评分

~~~sh
python -m pip install -r configs/requirements-replay.txt
python evaluation/reproduce.py --verify-only
python evaluation/reproduce.py --output ../reproduced
python evaluation/verify_claims.py --results ../reproduced --output ../reproduced/claims_verification.json
~~~

程序按文件SHA-256核对交付内容，再从21,531条原始回答重新解析、评分和汇总，重算28个探针的预测。verify_claims.py核对主稿与补充材料的计数、分母、比例和补充统计，输出到所指定的目录。

接触与距离实验重新按分组bootstrap计算置信区间。探针和训练主表重新计算点估计及逐题预测，置信区间读取原实验保存的统计结果；补充分类、分层和TripletAcc的区间重新计算。结果表中的n记录该项分母，groups记录分组数。

原生多链的450条回答随主入口重新评分。程序复算207条自由问答、216条选择题及27条区域计数，核对存档逐题分数，并从相同题目和选项顺序重建双态交换对照。输出的native_results.json保存各体系的读出与交换结果。

新增归档包括Prot2Chat四种条件的1,168条答卷，以及重原子、异源界面、历史门控和ATCase的744条答卷。程序按request_id和prompt_sha256关联题面、回答和真值，复算原评分；Prot2Chat的876条含结构请求还从实际PDB输入核对查询距离。

四个[原始答卷压缩包](../results/archives)保留这些运行产生的原文件。程序核对压缩包和成员文件SHA-256，并逐字段比较原始答卷与统一格式中的response记录。来源对应关系见[新增归档索引](../data_manifest/public_evidence_20261209.json)。

变化方向提示与背景坐标对照的55条原始记录已接入同一入口，核对原生压缩包及50条预定输入token哈希。`evidence_audit.py`同时复算E3、单态／双态、工具执行与筛选／输入审核。

本轮222条新回答由`family_extension_metrics.py`随主入口复算，逐字段核对原生归档，并输出`family_extension_metrics.json`，其中包含完整联合图分组、同配置合并结果、预定家族主问题、Wilson区间及样本量缺口。

extended_metrics.py随主入口生成以下文件：

| 文件 | 内容 |
|---|---|
| extended_metrics.json | 单态和四类分类、校准、风险覆盖率、分层、TripletAcc、数值误差、控制一致性和容差扫描 |
| extended_metrics.csv | 单态和四类分类的点估计及区间 |
| contact_classification_rows.jsonl | 三模型的逐题四类变化预测 |
| format_diagnostic_rows.jsonl | 去除单个外层代码框前后的逐题评分 |

## 新增审核输出

| 文件 | 内容 |
|---|---|
| e3_controls.json／csv | 266行条件统计、分母、Macro与区间 |
| e3_failure_examples.json | 178条失败的原始全文、预测与真值 |
| screening_input_audit.json | 86→59筛选、最新图57题敏感性、划分与输入哈希 |
| single_dual_comparison.json | 同检查点同题的输入协议差值、区间及token消耗 |
| single_dual_question_scores.json | 13个检查点的逐题配对得分 |
| tool_error_audit.json | 357次调用的选择、执行和最终判断 |
| pocket_intake_verification.json | CA2提名归档、31条目与排除依据核对 |

## 从原始结构独立复算

原始结构归档包含438份mmCIF，raw_index.json记录PDB条目、归档成员名、文件大小与SHA-256。restore_raw.py提取时逐文件核对校验和。

[原始结构归档](https://github.com/yxl768/proteinbenchmark/releases/download/v2026.12.03/proteinbenchmark_contact_mmcif_20261203.zip) · [结构索引](../structures/raw_index.json)

~~~sh
python structures/restore_raw.py ../proteinbenchmark_contact_mmcif_20261203.zip ../raw_contact
python evaluation/reproduce.py --raw-structures ../raw_contact --output ../reproduced_full
~~~

Gemmi与Biopython分别解析原始mmCIF，核对223对完整化学序列及4,012个状态的Cα距离与接触标签。标准化接触坐标保存题面中的Cα位点，双向映射连接原始链、作者残基号、插入码与规范序列位置。

[标准化接触坐标](../structures/contact_normalized_ca.jsonl) · [规范编号到原始编号](../mapping/contact_states.json) · [原始编号到规范编号](../mapping/contact_reverse_lookup.jsonl)

距离变化与组合推理题还从题面坐标复算。界面面积变化的原子输入与口袋开放程度的独立核验记录保存在对应目录。

[界面原子坐标](../structures/bsa_normalized_atoms.jsonl) · [独立复算记录](../labels_private/evidence)

扩展来源的17份mmCIF、三道功能题及22道界面题可单独核验：

~~~sh
python evaluation/verify_family_sources.py --output ../reproduced/family_source_verification.json
~~~

该程序核对89,325个原子在两种解析器下的坐标，按作者残基号重建六个功能状态距离，并应用生物学装配操作重建208个界面查询坐标。

## 重新绘图

~~~sh
python -m pip install -r configs/requirements-figures.txt
python evaluation/make_figures.py --output ../reproduced_figures
~~~

三张图读取接触评分、距离结果、训练结果和风险覆盖率，输出PNG、SVG及数据来源索引。模型重新推理、工具调用和训练入口见模型接入说明。

[模型接入说明](MODEL_ADAPTERS.md)
