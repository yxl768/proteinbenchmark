# 完整实验索引

本索引对应已归档正式问答、表示分析、非模型基线和校准记录。主报告按研究问题合并呈现，各问答数据集在下表逐批列出。

## 正式问答

原注册表中29个问答数据集为22,579条，另有27B CPU序列对照54条，合计30个数据集、22,633条正式回答。相同问题可出现在不同模型、状态、条件或种子中。

| 数据集 | 实验 | 题数 | 回答数 | 报告位置 | 答卷 |
|---|---|---:|---:|---|---|
| contact | 残基接触主测试 | 2,006 | 12,036 | [结果](../docs/PROGRESS_REPORT.md#1-残基接触与证据可靠性) | [记录](../results/responses/contact.jsonl) |
| distance | 一般距离与输入／工具对照 | 86 | 2,060 | [结果](../docs/PROGRESS_REPORT.md#2-输入消融与工具作用) | [记录](../results/responses/distance.jsonl) |
| functional | 原功能距离面板 | 14 | 344 | [结果](../docs/PROGRESS_REPORT.md#2-输入消融与工具作用) | [记录](../results/responses/functional.jsonl) |
| gpt_distance_controls | GPT-OSS距离与功能位点对照 | 62 | 248 | [结果](../docs/PROGRESS_REPORT.md#2-输入消融与工具作用) | [记录](../results/responses/gpt_distance_controls.jsonl) |
| fullchain | 局部与完整结构输入 | 64 | 256 | [结果](../docs/PROGRESS_REPORT.md#2-输入消融与工具作用) | [记录](../results/responses/fullchain.jsonl) |
| training | 四种监督及三个训练种子 | 64 | 2,912 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/training.jsonl) |
| bsa_six_groups | 原六对界面面积面板 | 6 | 36 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/bsa_six_groups.jsonl) |
| contact_tools | 接触固定工具与agent | 64 | 384 | [结果](../docs/PROGRESS_REPORT.md#4-对照证据与输入协议) | [记录](../results/responses/contact_tools.jsonl) |
| pocket_ppt | PPT口袋六条件及采样 | 1 | 84 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/pocket_ppt.jsonl) |
| pocket_prpp | PRPP口袋六条件及采样 | 1 | 84 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/pocket_prpp.jsonl) |
| composition | 原组合推理面板 | 50 | 298 | [结果](../docs/PROGRESS_REPORT.md#2-输入消融与工具作用) | [记录](../results/responses/composition.jsonl) |
| atlas | ATLAS模拟压力测试 | 50 | 150 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/atlas.jsonl) |
| native_interface_json | 原生多链自由问答 | 27 | 207 | [结果](../docs/PROGRESS_REPORT.md#原生多链问答) | [记录](../results/responses/native_interface_json.jsonl) |
| native_interface_choice | 原生多链选择题与选项交换 | 27 | 216 | [结果](../docs/PROGRESS_REPORT.md#原生多链问答) | [记录](../results/responses/native_interface_choice.jsonl) |
| native_regional_count | 原生多链区域计数 | 3 | 27 | [结果](../docs/PROGRESS_REPORT.md#原生多链问答) | [记录](../results/responses/native_regional_count.jsonl) |
| prot2chat | Prot2Chat原生单链四条件 | 146 | 1,168 | [结果](../docs/PROGRESS_REPORT.md#1-残基接触与证据可靠性) | [记录](../results/responses/prot2chat.jsonl) |
| legacy_gate | 历史门控距离 | 3 | 24 | [结果](../docs/PROGRESS_REPORT.md#2-输入消融与工具作用) | [记录](../results/responses/legacy_gate.jsonl) |
| legacy_heavyatom | 历史重原子接触 | 64 | 512 | [结果](../docs/PROGRESS_REPORT.md#二已运行实验) | [记录](../results/responses/legacy_heavyatom.jsonl) |
| legacy_heterointerface | 历史异源界面接触 | 16 | 128 | [结果](../docs/PROGRESS_REPORT.md#二已运行实验) | [记录](../results/responses/legacy_heterointerface.jsonl) |
| legacy_atcase | ATCase跨链接触 | 10 | 80 | [结果](../docs/PROGRESS_REPORT.md#二已运行实验) | [记录](../results/responses/legacy_atcase.jsonl) |
| functional_extension | 核糖激酶与T4功能距离 | 3 | 84 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/functional_extension.jsonl) |
| composition_extension | 界面角度／计数诊断体系 | 14 | 84 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/composition_extension.jsonl) |
| composition_confirmation | barnase–barstar确认体系 | 8 | 48 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/composition_confirmation.jsonl) |
| bsa_extension | BSA独立家族补测 | 1 | 6 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/bsa_extension.jsonl) |
| guide_gate_controls | 方向提示与合成背景对照 | 5 | 55 | [结果](../docs/PROGRESS_REPORT.md#4-对照证据与输入协议) | [记录](../results/responses/guide_gate_controls.jsonl) |
| functional_cinnamomin | β-cinnamomin功能距离 | 2 | 56 | [结果](../docs/PROGRESS_REPORT.md#3-表示瓶颈与迁移和改进) | [记录](../results/responses/functional_cinnamomin.jsonl) |
| visual_contact | V/C/F/S及视觉必要对照 | 64 | 320 | [结果](../docs/PROGRESS_REPORT.md#视觉输入) | [记录](../results/responses/visual_contact.jsonl) |
| natural_outside | 天然区域外变化 | 32 | 160 | [结果](../docs/PROGRESS_REPORT.md#天然区域外变化) | [记录](../results/responses/natural_outside.jsonl) |
| visual_choice | 视觉单字母自由生成与受限读出 | 64 | 512 | [结果](../docs/PROGRESS_REPORT.md#视觉输入) | [记录](../results/responses/visual_choice.jsonl) |
| sequence_27b_cpu_20261210 | 27B CPU同配置序列阴性对照 | 54 | 54 | [结果](../docs/PROGRESS_REPORT.md#6-序列对照与待完成项) | [记录](../results/sequence_controls_records.jsonl) |

逐批模型、输入条件、文件SHA及全部结果文件见[机器可读索引](../results/experiment_inventory.json)。新增S记录通过[原生快照与输入索引](../data_manifest/sequence_controls_20261210.json)关联原始答卷。

## 表示、几何与程序分析

| 项目 | 已完成范围 | 结果与原始记录 |
|---|---|---|
| 表示探针 | 28个头，每头4,012个单态预测；含线性、固定容量MLP及序列对照 | [逐头结果](../results/probe_results.csv)、[家族隔离复核](PROBE_FAMILY_AUDIT.md) |
| ESM3结构重建 | 146道清晰题及430道近阈值题 | [重建记录](../labels_private/evidence/local_completion_20261108) |
| 接触标签频率／恒定预测 | 2,006题，223构象对、132个原组；分布由92个训练构象对的942题估计 | [复算结果](../results/reference_baselines.json)、[来源](../data_manifest/reference_baselines_20261210.json) |
| 题面几何程序 | 原距离515请求、原功能86请求，合计601个；全部完整正确 | [逐条预测与评分](../results/evidence/reference_baselines_20261210/visible_program)、[来源](../data_manifest/reference_baselines_20261210.json) |
| 严格口袋物理筛查 | 四批1,081条位点记录，1,080个去重位点；8个完成全网格计算，新增合格家族0 | [逐批记录](INDEPENDENT_FAMILIES.md)、[复算结果](../results/completion_metrics.json) |
| 共同题集与隔离敏感性 | 146题共同问答、1,991题共同探针支持；隔离探针1,284题、共同支持1,269题 | [共同面板](COMMON_PANELS.md)、[探针复核](PROBE_FAMILY_AUDIT.md) |
| 配对协议、工具及统计 | 13个检查点单态／双态比较、357次工具返回、21项家族配对差值、连续误差与成本 | [协议与工具](SINGLE_DUAL_AND_TOOLS.md)、[配对区间](CONFIRMATION_PRECISION.md)、[误差与成本](NUMERIC_AND_COST.md) |

程序输出与探针预测分别计数，不加入正式模型答卷总数。标签频率／恒定对照为2026年11月21日已有的事后诊断。两类非模型基线由统一复算入口重新生成并与原始结果逐条比较。

## 校准记录与重复采样

视觉校准记录另有18条原生记录，保存在[原生答卷归档](../results/evidence/completion_responses_20261210.zip)，成员路径见[来源索引](../data_manifest/completion_results_20261210.json)。这18条不进入22,633条正式答卷。

PPT、PRPP每例的84条包含13配置×6条件及事实／序列两条件×三个采样种子的6条回答；重复采样已包含在对应口袋数据集中。

## 待收回批次

同配置S补测共480条计划请求，已核验54条，426条等待GPU的请求不计为已完成。逐作业记录见[补测状态](SEQUENCE_CONTROLS_STATUS.md)。
