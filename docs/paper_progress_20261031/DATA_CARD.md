# 当前分析数据卡 2026年10月31日

本数据卡描述本轮冻结评测与已有结果分析，供内部论文准备使用。它不替代旧版本数据卡或最终公开许可文件。

## 用途与统计单位

主要用途为给定实际构象后的同序列Cα接触判断与两态证据核验。当前主留出223个构象对、2006题、4012条单态输入，保守统计块132个。蛋白质、多状态关系与数据来源依赖使问题相关，不能按2006个独立样本报告置信度。

| 集合 | 任务层 | 构象对数 | 题数 | 同源分组数 |
|---|---|---|---|---|
| auxiliary_development | basic_symmetric_CA_interface | 8 | 436 | 2 |
| auxiliary_development | basic_symmetric_heavy_interface | 1 | 160 | 1 |
| auxiliary_development | literature_conformation_marker_CA | 1 | 1 | 1 |
| auxiliary_development | literature_domain_closure | 1 | 3 | 1 |
| auxiliary_development | literature_gate_CA_proxy | 10 | 56 | 1 |
| auxiliary_development | literature_gate_geometry_CA | 3 | 3 | 1 |
| auxiliary_development | predeclared_within_domain_control | 1 | 1 | 1 |
| auxiliary_heldout | basic_symmetric_CA_interface | 2 | 19 | 2 |
| main_development | intrachain_CA_contact | 57 | 606 | 15 |
| main_heldout | intrachain_CA_contact | 223 | 2006 | 132 |
| quarantine | basic_symmetric_CA_interface | 18 | 131 | 3 |
| quarantine | intrachain_CA_contact | 381 | 3510 | 34 |

## 输入与标签

文本轨使用序列、查询原子和局部Cα坐标，窗口为查询残基周围序列半径2的并集，两态一致。标签阈值严格为8 Å，数值证据容差0.5 Å。标签仅描述所选沉积坐标。精确序列与原子映射、质量及排除来源以冻结输入清单为准；本轮复算不重新放行隔离项目。

当前冻结主开发池57对606题与实际已跑12对24题不同。原生准备包另有1个开发构象对的20条请求及10个真实结构审计输入；后者不增加问答样本数。不同任务层可能复用构象对，表中对数不作简单求和。

## 划分与偏差

本轮确认主开发与主留出在构象对、序列组、同源组、依赖组ID上无交叉。该核查不等于预训练无污染，也不保证所有远程同源或生物学依赖已排除。留出四类题数为325、347、665、669，变化与稳定合计分别672和1334；分层结果必须与总分一起阅读。

## 审查和可用性

审查沿用程序与AI辅助证据链，人类签署仍为0。本轮没有补造人工批准。门控与界面只保留已有明确定义的辅助几何；当前不足以支持广泛跨家族能力结论。口袋开放标签不可用，status=not_evaluated、accuracy=null；不能写成模型得分0。

## 来源、许可与安全边界

候选来源和第三方条款沿用项目 [来源权利清单](../publication_candidate/source_rights.md) 与 `review/release_completion_20261025` 的后续记录；旧清单的历史未决状态不在本卡中自动宣告闭合。用户已同意自有代码MIT与新增标注CC BY 4.0，实际版权署名仍待补充。当前文档和分析含正式留出真值及派生信息，只用于内部统计与论文准备，不上传给待评测模型、不改变其提示或选题。

## 版本与复现

冻结计划SHA256：`ca729881c512eca848cffad239cd9c0e0f491d6f25246c182bcf342ee6f83822`。本轮检查 332 项冻结计划工件和65项文本验收文件；4012条输入距离复算与原始JSON核对通过。数值汇总见 [summary.json](../../review/cpu_paper_progress_20261031/summary.json)，运行入口见 [复算说明](REPRODUCE.md)。本卡不是最终公开发布声明。
