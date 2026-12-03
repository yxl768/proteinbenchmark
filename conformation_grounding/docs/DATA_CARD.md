# 数据与模型配置

本版本整合截至2026年12月3日的接触、距离、功能门控、表示诊断、训练消融及完整原子补充结果。主稿与表格采用各实验冻结分母，正文选择可组成同一论证的比较，历史阶段报告保存在证据目录。

## 数据单位与来源

主接触集包含223个完整序列组、223对构象、132个保守组和2,006道题。438份不重复的原始mmCIF以内容SHA-256登记，可从冻结归档按校验和提取；[结构索引](../mapping/contact_states.json)连接构象对、来源、两态文件、链、实体和查询残基映射。来源包括PDB直接筛选、ProMiSE与CryptoBench候选。化学序列按完整`entity_poly_seq`核对，坐标与序列编号分别保存。

主接触同源组与数据依赖组在开发／留出之间无交集。见[接触开发／留出划分](../splits/contact_members.json)及[E6 训练／验证／冻结测试划分](../splits/e6_train_dev_test.jsonl)。功能14题中的9题／8组作为与本地E6训练分离的外部诊断，其余5题／2组保留独立分层。家族标识代表冻结的操作性分组。

接触面板的[准入与排除日志](../data_manifest/selection/paper_core_v2_20261026/admission_index.jsonl)按问题 ID 关联[几何判定](../labels_private/admission_geometry.jsonl)。[入选题号](../data_manifest/contact/selected_question_ids.jsonl)标记主接触集的 2,006 道题。

## 输入和评分

| 任务 | 原子与测量 | 评分容差 | 主要统计单位 |
|---|---|---|---|
| 接触 | 同链Cα，d＜8 Å；两态清晰余量7/9 Å | 距离0.5 Å | 两态配对题；构象对后按组平均 |
| 固定距离／功能门控 | 两组Cα的无权质心距离；变化阈值±0.5 Å | 两态距离与差值各0.5 Å | 配对题；组平均 |
| 原子界面BSA | 单链SASA之和减复合体SASA | 已知面积及差值各50 Å² | 构象对／保守组 |
| 严格口袋 | 固定入口距离、区域空间及通达终点 | 入口0.1 Å；空间max(1 Å³, 2%)；终点计数精确 | 前瞻家族案例 |

模型运行时只读取对应条件的[冻结题面](../questions)。评分器将[逐次原始响应](../results/responses)与[评测真值](../labels_private)关联。原始答案保留原文，可解析性与几何正确性分别计分。

## 模型路线

| 面板 | 模型与精度 | 生成预算 |
|---|---|---|
| 接触主集 | Qwen3.5-9B BF16；Qwen3.5-27B BF16；GPT-OSS-20B MXFP4 | 512输出token |
| 距离四路线 | Qwen9B BF16；Fold2Reason BF16；Llama3-8B FP16；Qwen27B CPU FP32 | 1,024输出token |
| 功能四路线 | 同上四模型，全部CPU FP32 | 1,024输出token |
| GPT-OSS距离对照 | GPT-OSS-20B MXFP4，SYCL b12757 | 1,024输出token |
| 局部／全链接触 | Qwen3.5-9B FP16 | 随包冻结运行配置 |
| E6训练 | Qwen3.5-9B FP32，四目标、种子7/17/27 | 每次64更新；原评测128输出token |
| BSA六组 | GPT-OSS-20B MXFP4 | 随包冻结BSA协议 |

模型版本、运行参数和已保存的权重指纹保留在原始配置中。9B接触基线与27B的128条早期锚点响应没有当次完整权重SHA-256，复现实验以其归档修订版本、配置与原始回答定位；其余已记录的权重指纹按原样提供。

## 复现层次

提交包支持从原始回答重新解析、评分、聚合，支持从保存的特征与权重重新运行28个探针头，并支持用Gemmi和Biopython独立读取全部438份主集mmCIF、重算4,012个状态标签。距离与功能任务同时从可见坐标复算标签；BSA和口袋保存冻结测量值、原子数据或独立几何核验记录，按原评分器重算回答。

模型重新推理和编码器重新前向需要另外取得相应权重。训练运行的原始配置、种子、预算与答卷随包保存，权重下载入口及运行步骤见[复现说明](REPRODUCE.md)。

## 来源署名

PDB结构保留条目身份和内容指纹；CryptoBench 提供 [数据 MIT 通知](reference/publication_candidate_20261025/release_audit/CryptoBench_DATA_LICENSE_MIT.txt)和[代码 MIT 通知](reference/publication_candidate_20261025/release_audit/CryptoBench_CODE_LICENSE_MIT.txt)。原始来源文献见主稿参考文献。提交包不捆绑基础模型权重或Python运行环境。
