# 重现实验说明

[完整实验索引](EXPERIMENT_INDEX.md)对应全部30个正式问答数据集，并单列28个探针、非模型基线及校准记录。统一入口同时生成`experiment_inventory.json`和`reference_baselines.json`，核对答卷数量并重现2,006题频率对照及601个程序请求的原始结果。

[本版交付索引](DELIVERY.md)列出下载文件、十一类目录和结果范围；[交付记录](../data_manifest/delivery_20261210.json)保存版本、原方案SHA及原始结构包SHA。

独立家族扩展的样本量可单独复算：`python evaluation/design_joint_family_extension.py --output ../recomputed_joint_sample_size.json`。程序合并完整联合图中的先导记录，再按冻结区间宽度计算规划数量。初版先导评分保留在`design_family_extension.py`与`design_composition_extension.py`。[扩展来源归档](../data_manifest/family_extension_evidence_20261209.zip)保存候选、几何筛查及新输入所需的原始结构。

以下命令从conformation_grounding目录运行，使用Python 3.10及以上版本。本次使用Python 3.13。

## 重新评分

~~~sh
python -m pip install -r configs/requirements-replay.txt
python evaluation/reproduce.py --verify-only
python evaluation/reproduce.py --output ../reproduced
python evaluation/verify_claims.py --results ../reproduced --output ../reproduced/claims_verification.json
~~~

程序按文件SHA-256核对交付内容，再重新评分原注册表22,579条及新增S对照54条，合计22,633条，重算28个探针的预测。verify_claims.py核对主稿与补充材料的计数、分母、比例和补充统计，输出到所指定的目录。

统一入口生成`sequence_controls_results.json`及逐条表，核对新增S批次的输入锁、来源和严格拒答。当前状态为`partially_completed`：27B CPU的54条通过完整核验，快照中其余426条等待GPU，见[补测状态](SEQUENCE_CONTROLS_STATUS.md)。[导入规则](SEQUENCE_CONTROLS_IMPORT.md)按每个完整配置计入已核验新增数。`verification.json`保留原注册表的`answer_records=22579`，合计数为`combined_answer_records=22633`。

本轮入口另生成`continuous_errors.json/csv`、`success_cost.json/csv`、`ai_review_evidence.json`和`historical_provenance.json`，分别复算连续误差、全部条件成本、分层审核证据及27B历史来源链。AI审核决定保存在`configs/delivery_20261210/ai_review_decisions.json`，人工复核由AI审核替代的协议修订见审核页。

接触与距离实验重新按分组bootstrap计算置信区间。探针和训练主表重新计算点估计及逐题预测，置信区间读取原实验保存的统计结果；补充分类、分层和TripletAcc的区间重新计算。结果表中的n记录该项分母，groups记录分组数。

原生多链的450条回答随主入口重新评分。程序复算207条自由问答、216条选择题及27条区域计数，核对存档逐题分数，并从相同题目和选项顺序重建双态交换对照。输出的native_results.json保存各体系的读出与交换结果。

新增归档包括Prot2Chat四种条件的1,168条答卷，以及重原子、异源界面、历史门控和ATCase的744条答卷。程序按request_id和prompt_sha256关联题面、回答和真值，复算原评分；Prot2Chat的876条含结构请求还从实际PDB输入核对查询距离。

四个[原始答卷压缩包](../results/archives)保留这些运行产生的原文件。程序核对压缩包和成员文件SHA-256，并逐字段比较原始答卷与统一格式中的response记录。来源对应关系见[新增归档索引](../data_manifest/public_evidence_20261209.json)。

变化方向提示与背景坐标对照的55条原始记录已接入同一入口，核对原生压缩包及50条预定输入token哈希。`evidence_audit.py`同时复算E3、单态／双态、工具执行与筛选／输入审核。

12月9日222条新回答由`family_extension_metrics.py`随主入口复算，逐字段核对原生归档，并输出`family_extension_metrics.json`，其中包含完整联合图分组、同配置合并结果、预定家族主问题、Wilson区间及样本量缺口。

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
| e3_controls.json／csv | 286行条件统计、分母、Macro与区间 |
| e3_failure_examples.json | 198条失败的原始全文、预测与真值 |
| screening_input_audit.json | 86→59筛选、最新图54题敏感性、划分与输入哈希 |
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

## 历史9B完整权重与答卷来源

```sh
python evaluation/verify_9b_provenance.py
```

该程序核对2026年10月29日的输入包、13文件权重预检、原始结果归档及4,012条公开答卷，共44项检查；输入哈希、缓存标识、配置与完成回执均参与核验。统一复算同时执行此检查，结果写入`historical_provenance.json`。文件对应关系见[交付索引](../data_manifest/historical_9b_20261210.json)和[来源说明](HISTORICAL_PROVENANCE.md)。

## 重新绘图

~~~sh
python -m pip install -r configs/requirements-figures.txt
python evaluation/make_figures.py --output ../reproduced_figures
~~~

三张图读取接触评分、距离结果、训练结果和风险覆盖率，输出PNG、SVG及数据来源索引。模型重新推理、工具调用和训练入口见模型接入说明。

[模型接入说明](MODEL_ADAPTERS.md)

## 整理交付ZIP

在仓库外选择尚不存在的输出文件：

```sh
python evaluation/package_delivery.py --output ../../proteinbenchmark-v2026.12.10.1.zip
```

程序核对MANIFEST中的每个文件及完整目录清单，打包原字节，逐成员读回验证，并生成同名`.sha256`文件。438份接触原始mmCIF沿用Release单独下载。


## 12月10日视觉、天然对照与新功能家族

`completion_metrics.py`核对1,048条正式原生答卷与18条校准记录，验证图像字节、实际像素输入及视觉编码器调用，从沉积mmCIF重建32个天然构象对和β-cinnamomin四个状态距离。四批严格筛查的1,081条排除记录与逐位点测量同时核验。

| 文件 | 内容 |
|---|---|
| visual_natural_metrics.json | V/C/F/S、视觉控制、天然区域外控制及组配对区间 |
| visual_choice_metrics.json | 单字母自由生成、受限选项概率、选项顺序一致性 |
| completion_metrics.json | 当前联合家族图、功能与界面合并结果、先导重组、确认精度、严格筛查核验 |
| common_panel_metrics.json、common_qa.csv、common_probes.csv | 146题同题模型比较、1,991题共同探针支持集与42项归档点估计核对 |
| answer_disposition.json、answer_disposition.csv、answer_disposition_records.jsonl | 全部22,633条回答的实答／拒答／技术失败分类、覆盖率和条件正确率 |
| confirmation_precision.json | 登记主问题的21项家族配对差值、按类精度及既有候选池筛查闭环 |
| probe_family_audit.json、probe_family_scores.csv | 探针开发／测试最新图映射、28个冻结头核验、1,284题隔离及1,269题隔离共同支持的168行成绩 |
| visual_information_audit_verification.json | 核对128张图的冻结AI审阅记录、64题主分母、16张缺B控制及128次单字母呈现 |

`probe_family_audit.py`从原冻结预测按当前家族重算，`visual_information_audit.py`校验实际图像字节与已保存的AI观察记录，两者均接入主复算入口。[探针复核说明](PROBE_FAMILY_AUDIT.md)与[图像审核说明](VISUAL_INFORMATION_AUDIT.md)记录方法和结果。

[原始输入与结构](../data_manifest/completion_sources_20261210.zip) · [原生答卷](../results/evidence/completion_responses_20261210.zip) · [样本主问题登记](../configs/completion_20261210/confirmation_register.json)
