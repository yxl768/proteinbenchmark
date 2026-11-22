# 第 1 周文献核对与研究定位（2026-10-23）

本文件核对原方案的 20 项核心/相邻工作和数据资源文献。核对范围为书目、发表类型、输入输出及与本课题的关系；不把网页可访问、摘要核对或代码仓库可见称为全文精读、权重可用或性能复现。来源以作者论文、会议论文集、出版商、原论文摘要的 PubMed/PMC 索引及作者仓库为准。对应结构化记录见 [literature_register.json](literature_register.json)。

## 核对结果

| 标识 | 论文／资源 | 本次核对的发表信息 | 输入与输出 | 本项目用途 | 不能混淆的边界 |
|---|---|---|---|---|---|
| ProteinGPT | [ProteinGPT: Multimodal LLM for Protein Property Prediction and Structure Understanding](https://arxiv.org/abs/2408.11363) | arXiv 2024；ICLR 2025 MLGenX workshop（非主会） | 序列/结构与问题 → 自由文本 | 结构编码器与LLM问答基线 | 属性问答和语言质量不能代替同序列两态几何评测 |
| ProtChatGPT | [ProtChatGPT: Towards Understanding Proteins with Large Language Models](https://arxiv.org/abs/2402.09649) | arXiv 2024；v2 2025-01-23；未据本次证据补写正式会议 | 蛋白表示与问题 → 自由文本 | 理解PLP-former及对齐接口 | 摘要中的将开源不等于已验证权重可运行 |
| Prot2Chat | [Prot2Chat: protein large language model with early fusion of text, sequence, and structure](https://academic.oup.com/bioinformatics/article/41/8/btaf396/8215464) | Bioinformatics 2025, 41(8):btaf396 | N/CA/C/O骨架、序列、问题 → 自由文本 | 优先原生蛋白问答基线；第一周只核接口及覆盖 | 完整骨架与局部Cα不是同可见信息；下载权重不等于复现 |
| ProtTeX | [ProtTeX: Structure-In-Context Reasoning and Editing of Proteins with Large Language Models](https://arxiv.org/abs/2503.08179) | arXiv 2025, 2503.08179v3 | 序列/结构/文本token → 推理、生成、编辑 | 说明离散结构文本输入路线 | 功能或生成结果不直接证明指定局部构象判断能力 |
| ESM3 | [Simulating 500 million years of evolution with a language model](https://github.com/Biohub/esm) | Science 2025；doi:10.1126/science.ads0018（作者仓库引文核实） | 序列/结构/功能条件 → 联合建模与生成 | 结构编码与解码组件诊断 | 组件探针不等同完整多模态模型或自然语言QA；旧仓库重定向Biohub/esm |
| DPLM2 | [DPLM-2: A Multimodal Diffusion Protein Language Model](https://proceedings.iclr.cc/paper_files/paper/2025/hash/57c30b677add9aa78e1745f0643104d0-Abstract-Conference.html) | ICLR 2025主会 | 序列/离散结构 → 条件或联合生成 | 结构token及表示基线 | 不以自然语言JSON输出能力评价没有QA接口的蛋白模型 |
| DPLM21 | [Elucidating the Design Space of Multimodal Protein Language Models](https://proceedings.mlr.press/v267/hsieh25a.html) | ICML 2025, PMLR 267:24156–24175 | 结构token、多模态模型 → 结构建模与生成 | 拆分token化损失与下游读出问题 | 论文报告的压缩瓶颈不能直接当作本项目的实测结论 |
| ProTrek | [A trimodal protein language model enables advanced protein searches](https://www.nature.com/articles/s41587-025-02836-0) | Nature Biotechnology：2025-10-02在线；2026卷44:1310–1316 | 序列/结构/文本 → 跨模态检索 | 全局语义表示对照 | 同类检索不等于同序列局部状态辨识 |
| LLM_GDM | [Aligning large language models and geometric deep models for protein representation](https://pubmed.ncbi.nlm.nih.gov/40486971/) | Patterns 2025, 6(5):101227 | 语言/几何模型表示 → 对齐及下游表示 | 对齐与读出分析背景 | 全局对齐指标不能代替逐构象证据验证 |
| Fold2Reason | [Does Learning Protein Folding Generalize to Broader Reasoning?](https://arxiv.org/html/2609.38879v1) | arXiv 2026-09-30, 2609.38879v1 | 序列及几何问题 → 结构答案；坐标作监督 | 几何题型与结构监督迁移对照 | 本项目提供实际待判断构象；不声称首次蛋白几何QA |
| ProMiSE | [ProMiSE: Protein Multi-State Evaluation Benchmark in Biological Contexts](https://proceedings.mlr.press/v306/ku26a.html) | ICML 2026, PMLR 306:61215–61235 | 生物学上下文 → 多状态预测/生成评价 | 候选池及最重要的研究边界对照 | 来源分类不保证完整构建体一致，也不保证界面伙伴一致 |
| VenusX | [VenusX: Unlocking Fine-Grained Functional Understanding of Proteins](https://ai4protein.github.io/venusx/) | ICLR 2026（作者项目页及会议链接） | 蛋白表示 → 残基/片段/蛋白对功能任务 | 分层任务和家族隔离参考 | 功能细粒度不等于同序列异构象几何配对 |
| 3D_Fit | [Do Language Models Dream of Binding Molecules? Benchmarking LLMs under Spatial Constraints](https://arxiv.org/abs/2607.18144) | arXiv 2026-07-20, 2607.18144 | 蛋白口袋和空间约束 → 三维配体生成 | 空间约束评测的相关工作边界 | 本项目输出几何判断与证据，不生成配体 |
| PocketMiner | [Predicting locations of cryptic pockets from single protein structures using the PocketMiner graph neural network](https://www.nature.com/articles/s41467-023-36699-3) | Nature Communications 2023, 14:1177 | 单结构 → 可能形成隐蔽口袋的位置 | 口袋专业方法与概念边界 | 预测可能打开不等于测量给定两态当前开放程度 |
| CryptoBench | [CryptoBench: cryptic protein–ligand binding sites dataset and benchmark](https://pubmed.ncbi.nlm.nih.gov/39693053/) | Bioinformatics 2025, 41(1):btae745 | apo/holo及位点注释 → 隐蔽结合位点预测评测 | 位点及构象候选池 | 1107是结构数，不是满足本研究严格条件的构象对数；apo/holo不是几何真值 |
| PocketLiterature | [Leveraging large language models for literature-driven prioritization of protein binding pockets](https://academic.oup.com/bioinformatics/article/41/8/btaf449/8225722) | Bioinformatics 2025, 41(8):btaf449 | 几何口袋检测+文献 → 口袋识别与优先级 | 区分文献依据与输入结构依据 | 文献优先级判断不是坐标几何变化判断 |
| APObind | [APObind: A Dataset of Ligand Unbound Protein Conformations for Machine Learning Applications in De Novo Drug Design](https://arxiv.org/abs/2108.09926) | ICML 2021 Computational Biology workshop；arXiv 2108.09926 | PDBbind相关apo/holo → 下游任务验证 | 候选不足时补充来源 | 仍须精确序列、化学实体、可见原子复核 |
| CoDNaS2 | [CoDNaS 2.0: a comprehensive database of protein conformational diversity in the native state](https://pmc.ncbi.nlm.nih.gov/articles/PMC4809262/) | Database 2016:baw038 | PDB多结构 → 构象多样性数据库 | 多构象候选备用来源 | 95%阈值不能直接用于本项目严格同序列集合 |
| CoDNaSQ | [CoDNaS-Q: a database of conformational diversity of the native state of proteins with quaternary structure](https://academic.oup.com/bioinformatics/article/38/21/4959/6701961) | Bioinformatics 2022, 38(21):4959起 | 寡聚体装配 → 四级结构多样性 | 界面候选备用来源 | 额外核对全部相关伙伴序列、化学计量及对称等价链 |
| ATLAS | [ATLAS: protein flexibility description from atomistic molecular dynamics simulations](https://academic.oup.com/nar/article/52/D1/D384/7438909) | Nucleic Acids Research 2024, 52(D1):D384–D392 | 公开MD → 柔性和构象描述 | 后续模拟压力测试来源 | 论文版本1390条不等于当前下载数量；帧不视为独立蛋白，不混入实验主集 |

## 第一周应读懂的七项工作

| 顺序 | 工作 | 本次核对位置 | 学习后应能回答 | 对实验的具体约束 |
|---|---|---|---|---|
| 1 | Prot2Chat | 摘要、3.1–3.3、作者仓库PDB说明 | 原生输入需要哪些原子，问题如何进入结构适配器？ | 完整骨架与局部Cα分轨；单结构系统先独立回答两态 |
| 2 | ProteinGPT | 摘要、模型接口、workshop标识 | 其问答分数与局部状态判断有什么区别？ | 不把语言流畅或属性正确当作构象依据证据 |
| 3 | Fold2Reason | 3.1 Training targets、Appendix F.4 | 坐标是输入还是监督？ | 目标坐标不在其模型输入；本研究显式给实际构象，任务不同 |
| 4 | ProMiSE | 会议摘要、作者dataset目录 | 三种变化来源是否自动满足严格同序列和同伙伴？ | 必须重新核对构建体、装配和伙伴 |
| 5 | CryptoBench | 摘要、原生数据清单和代码说明 | 结构数、apo/holo对、严格合格对分别是多少？ | 逐对映射固定目标位点，不能把apo/holo当开闭真值 |
| 6 | DPLM-2.1 | 会议摘要和设计问题 | 表示压缩和语言读出为何需要分开诊断？ | 不从原始坐标答错直接推断表示信息丢失 |
| 7 | VenusX | Tasks与家族划分描述 | 功能细粒度评测与构象配对有何不同？ | 第一周保存蛋白身份，后续按家族隔离，避免问答级随机划分 |

这是一份阅读路线和已核对的研究定位，不代表用户已完成上述阅读，也不代表逐篇所有实验已经复现。

## 与最接近工作的差异

| 工作类型 | 已覆盖的内容 | 本项目需要额外检验 |
|---|---|---|
| Prot2Chat / ProteinGPT | 结构参与的语言问答 | 控制序列、题目和元数据，答案是否随实际几何正确改变 |
| Fold2Reason | 坐标生成可验证监督，考察训练迁移 | 测试时读入实际构象；两态联合正确和证据正确 |
| ProMiSE | 多状态预测/生成及上下文敏感性 | 给定结构后的判断，不以生成状态覆盖率为主指标 |
| VenusX | 残基、片段和蛋白对功能理解 | 同序列状态差异与SE(3)/局部稳定性对照 |
| 3D-Fit | 空间约束下三维配体生成 | 对现有蛋白坐标的几何判定，不生成配体 |
| CryptoBench / PocketMiner | 隐蔽口袋位置或形成倾向 | 固定位点当前几何变化，不把形成倾向当当前开闭标签 |

本项目可以主张的拟议贡献是“严格同序列配对、实际结构输入、正确变化与不变性联合检验、坐标证据验证”。是否足以构成创新仍需正式结果和投稿前检索支持；这里不作“首次蛋白质几何QA”或“已证明世界模型”的声明。

## 本次纠正和限定

- ProteinGPT 和 APObind 的 workshop 身份保留，不提升为主会。
- ProTrek 的在线发表年份与卷期年份分别记录。
- ESM3 原作者仓库目前重定向至 Biohub/esm；作者仓库的引用段确认 Science 2025 和 DOI。期刊 DOI 本次返回403，未将其写成已读期刊全文；不据此修改本地冻结权重或依赖。
- ProtChatGPT / ProtTeX 只记录本次能确认的预印本信息，不凭推测补写录用状态。
- ProMiSE 的 protein-induced 候选不等于可用界面；CoDNaS 系列原生95%聚类必须重新严格匹配。
- 未要求第一周下载所有备用数据库。当前主来源 ProMiSE/CryptoBench 的固定版本清单已在本地重算校验；备用源先完成用途及筛选条件登记。
- 生物学门控位点的支持文献见下表。文献确定测量位置；几何真值从本地两态原子坐标独立复算。旧缓存中的挑战页不视为论文证据。


## 门控位点的文献依据

| 来源 | 本次确认的定位依据 | 可以支持的本项目指标 | 不能据此推出 |
|---|---|---|---|
| [The Impact of Chromate on Pseudomonas aeruginosa Molybdenum Homeostasis](https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2022.903146/full)（2022） | Structural Analyses：Gly61与Thr138涉及入口关闭；Supplementary Figure S1 | 指定残基Cα间距；ModA来自扩展开发集，不在原30对内 | Cα距离不能充当氢键距离；不能由一个距离推出真实溶剂或配体可达性 |
| [Fine-tuning spermidine binding modes in the putrescine binding protein PotF](https://pmc.ncbi.nlm.nih.gov/articles/PMC8666671/)（JBC 2021, doi:10.1016/j.jbc.2021.101419） | Introduction及“Approaching polyamine specificity from the conformational perspective of the proteins”节；口袋两侧D39–R254、R91–E184盐桥 | 指定残基Cα间距。原先导pair_0026的proximal定义可用；其余失败定义保留原排除日志 | 不能把论文节标题当论文标题，也不能把Cα接近等同于盐桥形成 |
| [Microscopic Insights into a Ligand Escape Pathway and Energetics in Leucine–Isoleucine–Valine Binding Protein](https://pubs.acs.org/doi/10.1021/acsomega.5c12025)（ACS Omega 2026, 11(15):22787–22795） | Introduction指明Ser79、Thr102位于一侧，Tyr202、Glu226位于另一侧；[PMC原文镜像](https://pmc.ncbi.nlm.nih.gov/articles/PMC13103812/) | 原先导pair_0030的跨域裂隙宽度及同域控制 | DOI含5c不意味着2025出版；裂隙宽度不是已验证入口通达性 |
| [Visualizing conformational dynamics of proteins in solution and at the cell membrane](https://elifesciences.org/articles/37248/figures)（eLife 2018, 7:e37248） | Figure 1明确标出295/237与322/309；当前图表页含更正提示 | 扩展开发集MBP辅助构象距离标记 | 不是直接入口定义；Cα距离不等于FRET距离或Cβ距离；必须使用本地坐标，不照抄文献状态名 |

位点支持不等于入口通达性的真值。Cα距离不等于氢键、盐桥或FRET距离，也不能单独推出溶剂或配体可达性。文献缓存中的挑战页和失败下载不视为已归档全文。
