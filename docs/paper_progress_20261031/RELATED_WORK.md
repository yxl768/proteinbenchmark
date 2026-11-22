# 相关工作与评测边界核对

核对日期：2026年10月31日。此次更新围绕6项直接相关工作核对书目、官方摘要、任务定义和必要方法片段；不将资源可访问写成性能复现，也不将所有记录写成全文精读。

| 工作 | 发表状态 | 已有目标 | 本项目定位与边界 | 核对来源 |
|---|---|---|---|---|
| Prot2Chat | Bioinformatics 2025, 41(8):btaf396 | 序列、结构和问题融合后生成蛋白质问答。 | 原生问答比较对象；需实测输入结构替换是否改变答案。当前不能填写复现分数。 | [来源](https://arxiv.org/abs/2502.06846) |
| ProteinGPT | arXiv 2024; ICLR 2025 MLGenX workshop spotlight, not main conference | 序列与结构编码器连接语言模型，进行属性问答。 | 相关模型接口；语言答案质量不能直接证明同序列两态几何识别。 | [来源](https://arxiv.org/abs/2408.11363) |
| ProMiSE | ICML 2026; PMLR 306:61215–61235 | 生物学装配背景下的多状态结构预测与采样评测。 | 多构象资源与相关评测；本项目输入既有构象，判断可由坐标验证的几何关系。 | [来源](https://proceedings.mlr.press/v306/ku26a.html) |
| CryptoBench | Bioinformatics 41(1):btae745; online 2024-12-26 | apo/holo 配对资源上的隐蔽结合位点残基预测。 | 候选来源；原文1107指结构数，不是本项目合格配对数；apo/holo不能直接作为开闭真值。 | [来源](https://pubmed.ncbi.nlm.nih.gov/39693053/) |
| Fold2Reason | arXiv:2609.38879v1, 2026-09-30; preprint | 蛋白结构监督后训练，以及向外部推理任务的迁移。 | 几何监督与诊断思路相关；本项目目前评估冻结检查点的构象输入依据能力，不声称新的训练迁移结果。具体输入view须逐实验区分。 | [来源](https://arxiv.org/html/2609.38879v1) |
| VenusX | ICLR 2026; author project page links conference paper | 残基、片段和功能相似性评测，包含跨家族划分。 | 借鉴分层任务和家族隔离；本项目控制同序列并改变输入构象，目标不同。 | [来源](https://ai4protein.github.io/venusx/) |

ProteinGPT的MLGenX workshop与ICLR主会明确区分；Fold2Reason仍按预印本记录。CryptoBench的在线发表日期与卷期标识分别记录，1107为原文结构数。ProMiSE的多状态采样、VenusX的功能理解，以及本项目给定构象后的几何判断不能混用评分目标。上述区别支持研究定位，不构成“首次提出”声明。

与现有工作的差异应落实为同序列A/B配对、实际输入替换、数值证据核验和独立样本统计。当前正式结果只有一个检查点；文献中的其他模型不是已完成实验行。需要新证据后再补相应比较表。
