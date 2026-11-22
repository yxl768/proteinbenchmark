# 第 5–7 周补做实验与八周验收

严格口袋作业 **20577797** 及其续跑共已评分 **336/336 条**，其中固定解码 312/312 条，重复采样 24/24 条。最近一次通过本地校验的归档时间为 **2026-11-22 05:40:44（北京时间）**。这项迁移实验使用三个与 E6 训练、验证集隔离的既有口袋家族。新增天然门控已评分 **23/23 条**，对应一个独立功能问题。三个新增重排体系的全长原生多链问答已评分 **423/423 条**，每个体系各有 9 道几何问题。[严格口袋逐检查点评分](../../review/strict_transfer_20261121/latest_verified.json) · [门控作业回执](../../review/tocopherol_gate_qa_20261121/latest_verified.json) · [原生多链逐题对照](../../review/guide_reaudit_20261121/full_native_matched_summary.json)

本版逐项对应 10 月 6 日研究方案和用户所附讲解。讲解第 17.1 节将 E1–E4 列为最小实验，E5、E6 为扩展。表中的分母分别为构象对、独立组、独立题或回答次数。[原研究方案](../../同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md) · [与本次附件逐字节相同的讲解](source_guide_20261116.md) · [前一批实验原始归档与评分](EXPERIMENT_STATUS_20261120_CONTINUATION.md)

以此前已取回的 274 条为起点，逐条比较原始回答，274 条的内容逐字节一致。指定续跑的 62 条中已取回并评分 **62/62**。输出能解析为 JSON 的有 62 条，符合冻结字段要求的有 0 条，触及输出长度上限的有 0 条。开闭标签正确 **0/62**，含入口、体积与可达性证据的全字段正确 **0/62**。这批分母由各检查点在当时尚未写出的请求决定。[62 条续跑的逐题评分](../../review/strict_transfer_20261121/requested_62_scores.jsonl) · [按输入条件统计与归档校验](../../review/strict_transfer_20261121/requested_continuation.json)

## E1–E6 逐项核验

| 原实验 | 实跑结果 | 仍缺或解释范围 |
|---|---|---|
| E1 核心能力 | 接触主集 223 对、2,006 题、132 个保守组，9B 单态回答 4,012 条。双态都判对 659/2,006（32.85%），按保守组等权为 33.89%（95% 区间 32.72%–35.06%），完整证据正确 13/2,006。确定性程序答对 2,006/2,006。27B 直接回答子集为 23/64，Prot2Chat 三种结构条件各 0/146，主要失败在输出格式。接触变化排序、多条件合取和界面角度等已评分 298 条。门控七题的 Fold2Reason 双态完整正确 0/7，给定事实 6/7。 | 严格开闭新家族没有合格题目。功能性门控的独立家族覆盖有限。[原基线分母及评分](../eight_week_completion_20261110/REPORT.md) |
| E2 输入消融 | 六个连续口袋家族共 36 条直接回答，给定几何事实完整正确 6/6，全原子坐标 0/6。原生多链五选一的四种输入均已评分。 | 全原子和事实输入反映不同能力。见下表的选项概率和固定分母。 |
| E3 必要对照 | 同题序列、交换、刚体变换、重编号、匿名化、A/A 和证据缺失已有实际输出。本轮从 13 个 E6 检查点补算 416 组变换前后配对。 | 新家族盲测尚无可施加这些对照的阳性样本。 |
| E4 工具作用 | 门控固定程序 7/7，自主工具 6/7，实际调用 14 次。连续口袋固定程序 36/36，直接模型 17/36，允许自主调用时 24/36，实际调用 0 次。 | 六家族这批的分数差无法归因于实际几何工具调用。 |
| E5 表示瓶颈 | ESM3、DPLM2 的表示探针和重建已有记录。3 个异源复合物、26 题共 208 条原生五选一读出。酵母四链 6 道自然稳定题已评分 66 条。另有界面重排原生问答，IDH3 双链全长已评分 171/171 条，甘氨酸脱羧酶四链全长 126/126 条。同晶型异束线的支链酮酸脱氢酶补充组 126/126 条。 | 既有血红蛋白两态各 574/574 位主链实测。新增重排体系仍有非查询位置缺实测主链。 |
| E6 迁移改进 | 100 对开发池中 92 对训练、8 对验证。四组各三种子，768 次更新、2,912 条回答均已验收。32 个保守组的 64 道接触诊断题中，基础模型全字段正确 2/64，四组的三种子等权正确率依次为 2.08%、2.08%、2.08%、2.60%。另实测接触训练到严格口袋的迁移。 | 全项目首次纳入的严格阳性家族为 0。既有三家族的回顾性评测见下节。 |

[门控及 Fold2Reason 同题评测](EXPERIMENT_STATUS_20261118.md) · [排序、合取和界面组合题](COMPOSITIONAL_RESULTS_20261115.md) · [原生多链结构适用性与逐对审计](../../review/native_plinder_constructs_20261121/summary.json)

## 接触主集按实验结构公开日期分层

使用原始 mmCIF 首次公开日期和原作业的 4,012 条回答。每对按两态中较晚的公开日期进入四个互斥时段，另列两态均较新的子集。组间不确定性以 5,000 次保守组 bootstrap 计算。模型的训练资料截止日期未知，因此这些数字描述公开时间分层的表现。[逐对发布日期和原始文件校验](../../review/contact_release_dates_20261121/pair_release_dates.jsonl) · [分层正确率、证据和区间](../../review/contact_release_dates_20261121/summary.json)

| 首次可获得配对的时间 | 构象对 | 保守组 | 双态答对／总题 | 保守组等权正确率（95% 区间） |
|---|---:|---:|---:|---:|
| 2015 年以前 | 60 | 47 | 181/551 | 33.56%（31.69%–35.44%） |
| 2015–2019 年 | 35 | 31 | 104/307 | 34.74%（31.85%–37.60%） |
| 2020–2023 年 | 70 | 50 | 200/634 | 33.08%（31.32%–34.81%） |
| 2024 年起 | 58 | 40 | 174/514 | 34.88%（32.57%–37.12%） |
| 两态均于 2024 年起公开（前行子集） | 21 | 17 | 62/188 | 33.51%（29.82%–37.07%） |

讲解第 9.3 节的简单频率基线也已补算。只用 E6 的 92 个训练构象对，942 道题的两态共出现接触和无接触各 942 次。用这个频率独立预测两态，主集保守组等权期望正确率为 25.00%。按训练中的四类变化频率成对预测，期望为 26.61%。始终答接触和始终答无接触分别为 34.28% 和 34.61%。在相同分母上，Qwen3.5-9B 为 33.89%，相对始终答无接触低 0.72 个百分点（成组配对 95% 区间 -1.43 至 -0.07）。这是对已冻结主集的事后基线分析。[基线逐题结果](../../review/contact_frequency_reference_20261121/paired_scores.jsonl) · [全部基线及分组区间](../../review/contact_frequency_reference_20261121/summary.json)

## 新严格口袋家族的筛选

本轮去重登记 3,500 个配对、链与配体规格。明确位点后实际核验 2,609 条位点比较记录，按配体在原始 PDB 中的链与位置去重涉及 **320 个实测配体实例**。同一个实例可以与不同结构或链副本比较。12 条位点比较完成全部适用网格，共 372 组测量。与既有几何记录逐键去重后，本轮增加 **1752 个实际检查规格、396 对不同 PDB 结构**。累计达到 **3,812 个规格、995 对结构**。表中重取域注释的规格已计入其原登记批次。

| 候选来源 | 登记规格 | 通过家族与构建体检查 | 明确位点 | 完整网格位点 | 严格准入位点 |
|---|---:|---:|---:|---:|---:|
| [RCSB 直接检索首批](../../review/strict_rcsb_census_20261121/summary.json) | 112 | 53 | 58 | 0 | 0 |
| [RCSB 同一候选池余项](../../review/strict_rcsb_census_remainder_20261121/summary.json) | 2 | 2 | 1 | 0 | 0 |
| [PLINDER 已发表配对首批](../../review/strict_plinder_20261121/summary.json) | 54 | 23 | 23 | 0 | 0 |
| [PLINDER 同一候选池余项](../../review/strict_plinder_remainder_20261121/summary.json) | 8 | 0 | 0 | 0 | 0 |
| [完整目标链的精确构建体](../../review/strict_observed_constructs_20261121/summary.json) | 124 | 42 | 35 | 0 | 0 |
| [原子完整参考位点的其他构象](../../review/strict_complete_sites_20261121/summary.json) | 7 | 5 | 5 | 0 | 0 |
| [目标链可见残基至少 95% 首批](../../review/strict_near_complete_20261121/summary.json) | 266 | 103 | 107 | 2 | 0 |
| [同一 930 个规格的余项](../../review/strict_near_remainder_20261121/summary.json) | 664 | 57 | 57 | 0 | 0 |
| [十种作物的沉积构建体](../../review/strict_crop_constructs_20261121/summary.json) | 78 | 12 | 46 | 0 | 0 |
| [完整参考位点的全部匹配构象](../../review/strict_all_reference_states_20261121/summary.json) | 71 | 68 | 70 | 5 | 0 |
| [取回缺失的结构域注释后重算原登记项](../../review/strict_source_recovery_20261121/summary.json) | 7 | 7 | 7 | 0 | 0 |
| [由 ATLAS 家族名录定位的独立实验晶体构建体](../../review/strict_catalog_families_20261121/summary.json) | 99 | 33 | 7 | 0 | 0 |
| [家族合格构建体的其他链副本、配体与参照方向](../../review/strict_associated_chemistry_20261121/summary.json) | 59 | 59 | 73 | 2 | 0 |
| [沉积作者明确描述开放或闭合的晶体结构](../../review/strict_named_conformations_20261121/summary.json) | 11 | 9 | 6 | 0 | 0 |
| [额外模式物种中按酶与家族分层的精确构建体](../../review/strict_model_enzyme_census_20261121/summary.json) | 28 | 17 | 18 | 1 | 0 |
| [新获原子完整配体位点的其余同构建体沉积结构](../../review/strict_new_reference_siblings_20261121/summary.json) | 9 | 9 | 9 | 1 | 0 |
| [两种构象均在 2024 年及以后公开的 RCSB 配对](../../review/strict_recent_deposits_20261121/summary.json) | 82 | 0 | 0 | 0 | 0 |
| [正式 CATH 4.4 结构域分类恢复后重做的原登记配对](../../review/strict_cath_released_20261121/summary.json) | 93 | 69 | 69 | 0 | 0 |
| [三种新恢复注释蛋白及两种文献脂转运蛋白的所有 RCSB 同构建体](../../review/strict_released_siblings_20261121/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [CryptoSite 作者补充表 S1 与 S5 的逐例重审](../../review/strict_cryptosite_curated_20261121/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [其余绿色植物和绿藻的代谢与光合蛋白](../../review/strict_green_metabolism_20261121/summary.json) | 66 | 25 | 44 | 0 | 0 |
| [AHoJ-DB 作者登记的完整配体口袋](../../review/strict_ahoj_curated_20261121/summary.json) | 8 | 8 | 8 | 0 | 0 |
| [AHoJ-DB 同一候选池的全部余项](../../review/strict_ahoj_remainder_20261121/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [AHoJ-DB 中其他酵母、发酵和环境物种的酶](../../review/strict_ahoj_enzyme_species_20261121/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [同批新物种中独立于 AHoJ 登记的全部实验构建体](../../review/strict_enzyme_constructs_20261121/summary.json) | 30 | 24 | 27 | 0 | 0 |
| [PSCDB 全部七类配体相关构象变化](../../review/strict_pscdb_20261121/summary.json) | 1 | 0 | 0 | 0 | 0 |
| [PocketMiner 作者的实验结构测试集](../../review/strict_pocketminer_cases_20261121/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [有开盖结构文献的五种食源及工业脂肪酶](../../review/strict_food_lipases_20261122/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [植物与动物配体蛋白、代谢酶及酵母甾醇转运蛋白](../../review/strict_gate_carriers_20261122/summary.json) | 21 | 21 | 12 | 0 | 0 |
| [CAZyme 糖结合实验的作者配对清单](../../review/strict_cazyme_pairs_20261122/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [SBAlign 作者归档的 D3PM 大构象变化实验配对](../../review/strict_d3pm_archive_20261122/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [从两份清单单列的七种糖代谢酶及全部同蛋白结构](../../review/strict_sugar_siblings_20261122/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [从新增界面问答中整组留出的代谢复合物](../../review/strict_unexposed_complex_sites_20261122/summary.json) | 250 | 0 | 0 | 0 | 0 |
| [有配体结合文献的渗透保护溶质及海藻糖转运蛋白](../../review/strict_compatible_solutes_20261122/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [已有完整入口和网格测量的三种家族，在不同 UniProt 蛋白上重新筛查](../../review/strict_homolog_apertures_20261122/summary.json) | 380 | 380 | 175 | 0 | 0 |
| [保留完整 CATH 结构域组合的代谢和植物配体蛋白同源物](../../review/strict_metabolic_aperture_homologs_20261122/summary.json) | 12 | 12 | 18 | 0 | 0 |
| [两批新同源物中已定位参考配体的自比原子复核](../../review/strict_homolog_reference_states_20261122/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [两态含相同配体的同源蛋白与原子完整参考位点](../../review/strict_shared_ligand_homologs_20261122/summary.json) | 3 | 3 | 3 | 1 | 0 |
| [两种完整参考蛋白的所有同登录号构建体](../../review/strict_homolog_clean_siblings_20261122/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [Wankowicz 等人按晶型和分辨率匹配的实验配对](../../review/strict_elife_matched_pairs_20261122/summary.json) | 0 | 0 | 0 | 0 | 0 |
| [Clark 等人的 304 组蛋白中匹配所有游离和结合态](../../review/strict_moad_ligand_sites_20261122/summary.json) | 519 | 519 | 889 | 0 | 0 |
| [通过隔离的两种酶在全部同蛋白沉积中的其余配对](../../review/strict_moad_site_siblings_20261122/summary.json) | 510 | 510 | 840 | 0 | 0 |
| [这两种酶所属家族中其他 UniProt 蛋白的双态比较](../../review/strict_moad_metabolic_homologs_20261122/summary.json) | 2 | 2 | 2 | 0 | 0 |

Wankowicz 等人比较了按序列、晶型和分辨率匹配的游离及结合态晶体结构。论文概述的初始匹配数为 1,205。作者当前发布的补表 2 有 1,185 条数据记录，核对编号并去重后得到 1,177 对可定位的结构。按本轮天然代谢及营养相关蛋白取样范围，再查构建体、历史数据和家族隔离后，未增加可进入原子比较的配对。这 1,177 对计入文献候选数，实际几何分母见上表。[原论文与补表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC9084896/) · [编号及行数审计](../../experiments/strict_elife_matched_pairs_20261122/supplement_import.json) · [逐对筛查](../../review/strict_elife_matched_pairs_20261122/author_pairs.jsonl)

Clark 等人的补表含 304 个蛋白组、1,082 个游离态和 1,446 个结合态。组内逐一配对产生 5,739 个候选。按构建体和家族隔离筛查后，两种代谢酶共 10 对结构、519 种定向链与配体组合进入几何复核。在 889 次位点比较中，733 次因局部原子不完整或有歧义被排除，156 次缺入口测量所需的 Cα。两条已撤换 PDB 的正式替代条目均属于这批代谢蛋白取样范围之外。[原论文及补表](https://pmc.ncbi.nlm.nih.gov/articles/PMC7522209/) · [全部候选配对](../../review/strict_moad_ligand_sites_20261122/author_pairs.jsonl) · [逐位点原子判定](../../review/strict_moad_ligand_sites_20261122/geometry_cases.jsonl) · [撤换记录](../../review/strict_moad_ligand_sites_20261122/replacement_entries.json)

对两种入选蛋白又回查全部 17 份同登录号沉积，覆盖新配体、共同配体、链副本及两个方向。去掉已登记的组合后，510 个规格通过隔离，840 次位点比较中严格阳性为 0。另外排除这两个原登录号，遍查 CATH 中这两个超家族的 222 份沉积，找到其他 1 个合格登录号。2 次位点比较均有配体原子歧义。[其他同蛋白构象](../../review/strict_moad_site_siblings_20261122/summary.json) · [不同登录号的家族覆盖](../../review/strict_moad_metabolic_homologs_20261122/homolog_census.json) · [不同蛋白的逐位点证据](../../review/strict_moad_metabolic_homologs_20261122/geometry_cases.jsonl)

按冻结规则核查完整化学序列、目标链及长伙伴的家族注释与同源、局部重原子与占有率，再在同一位点复算两种对齐、链与生物学装配、网格和探针变化。严格标签要求入口变化超过 0.5 Å、主条件的体积差同时达到 50 Å³ 和 20%，并通过方向一致性检查。每个位点都保留了独立坐标证据，共 2609/2609。其中 1553 个有局部蛋白原子缺失或歧义，148 个入口变化不足，12 个走完整套网格后未过联合判据。[逐位点独立证据](../../review/guide_reaudit_20261121/strict_exclusion_witnesses.jsonl) · [双实现网格复算](../../review/strict_near_complete_20261121/independent_grid_summary.json)

RCSB 初筛包含 9,395 个沉积条目。PLINDER 的 1,003,667 个公开配对链接中，140,613 条进入目标范围，17,625 条匹配来源链和构建体，62 个新配对规格已全部判定。进一步直接使用链归档，在 58,937 个高分辨率条目中形成含 930 个规格的候选池，首批和余项均已完成。数据库配对仅用来寻找结构；问答真值取自对应原始原子坐标。[RCSB 来源与取样](../../review/strict_rcsb_census_20261121/selection.json) · [PLINDER 来源与取样](../../review/strict_plinder_20261121/selection.json) · [930 个候选的来源](../../review/strict_near_complete_20261121/selection.json) · [PLINDER 官方数据说明](https://plinder-org.github.io/plinder/dataset.html)

另用 ATLAS 目录中通过家族隔离的 141 条链、140 个不同 UniProt 号检索实验晶体结构。在有候选的 16 个 UniProt 号上得到 99 个配对规格，33 个通过家族及构建体检查，定位到 7 个配体位点，0 个通过严格开闭判定。这批的原子来自实验晶体结构。[候选池与逐位点判定](../../review/strict_catalog_families_20261121/summary.json)

对 309 对已通过家族核验的结构调换参考方向、检查其他链和配体，4,288 个可能组合中有 59 个未经检查且参考位点合格的规格，已全部复算。对沉积作者在标题中明确写为开放或闭合的候选，也核完 11 个规格。另有 21 个通过原子检查的新参考配体位点，从 9 个 UniProt 号找到 92 个沉积条目，余下 9 个规格都未通过联合判据。把来源扩展到两态都在 2024 年起公开的结构后，9,192 个条目中登记了 82 个新规格，均未通过完整家族隔离。[替代链和配体的筛查](../../review/strict_associated_chemistry_20261121/selection.json) · [作者标注开闭的结构](../../review/strict_named_conformations_20261121/summary.json) · [新参考位点的其他结构](../../review/strict_new_reference_siblings_20261121/selection.json) · [近期结构的家族门槛](../../review/strict_recent_deposits_20261121/family_summary.json)

正式发布的 CATH 4.4 列出了实验结构域及其在完整序列上的边界。重新检查 41 批中 701 个 PDB 对应的 630 个未决配对规格，93 个恢复了足够注释，最终 69 对通过全部家族和构建体检查。逐位点复算中，37 个配体重原子不全或有重复，19 个局部蛋白原子不全或有歧义，6 个缺入口 Cα，5 个配体有备选构象，2 个缺对齐锚点。再检索三种恢复注释的蛋白及人维生素 E 转运蛋白、酵母 Sfh1 的全部 48 个沉积条目，3,762 种潜在搭配对应 74 个新参照链与配体组合，逐一核查得到 71 个实际配体实例，均未通过完整参照位点要求。[正式分类来源](https://www.cathdb.info/download) · [逐链复核](../../review/cath_released_domain_audit_20261121/summary.json) · [69 对的几何结果](../../review/strict_cath_released_20261121/summary.json) · [全部参照实例及原因](../../review/strict_released_siblings_20261121/reference_quality.jsonl)

另从 CryptoSite 作者补充表 S1、S5 提取并逐行核查 93 个实例，已取回全部 186 个不同 PDB 的元数据。0 个通过本项目未见家族与参照纳入条件。因序列／Pfam 已见排除 21 条，因 ECOD 已见或缺注释排除 29 条，其余受物种、分辨率、复合配体或构建体条件限制。[作者论文及补充表](https://salilab.org/pdf/Cimermancic_JMolBiol_2016.pdf) · [逐例核验](../../review/strict_cryptosite_curated_20261121/author_row_review.jsonl)

向此前物种清单以外的绿色植物、绿藻扩展，在 RCSB 核对 6,351 个聚合物实体。与 PLINDER 核对后，初筛覆盖 497 个来源分类单元。只对代谢与光合蛋白继续复算，登记 66 个规格，44 个明确位点完成原子核验。22 个位点局部原子不全或有歧义，所有位点均未取得严格开闭标签。[筛查范围和冻结名单](../../experiments/strict_green_metabolism_20261121/scope_audit.json) · [逐位点判定](../../review/strict_green_metabolism_20261121/geometry_cases.jsonl)

用本次筛查的同一套程序重测全部 4 对既有阳性，并为每对构造一次参考坐标与自身的对照。**4/4 个既有阳性的方向和入口距离均复现，4/4 个同坐标对照均未触发开闭标签**。共重测 132 组参数，用第二种算法重算 44 个主网格状态读数。这里的独立家族数仍为原有 3 个。[阳性和同坐标对照逐例评分](../../review/strict_pocket_assay_controls_20261121/scored_controls.jsonl) · [第二种网格算法复核](../../review/strict_pocket_assay_controls_20261121/independent_grid_summary.json)

复核历史几何阳性的 FVIIa。6 对均与 8QQ6 共享一个状态，254 个残基的目标链化学序列逐位相同，但 6 对的其他沉积蛋白链组成均有差异。该候选的两个 Pfam 已在全项目历史中出现，按实际 E6 划分还检出训练集 ECOD H 组重合，故新增严格家族仍为 0。[六对的逐链化学核验](../../review/guide_additional_families_20261121/fviia_constructs.jsonl) · [与实际训练、验证清单的比对](../../review/guide_additional_families_20261121/summary.json)

AHoJ-DB 作者的完整口袋子集含 451,408 条公开记录。在原先限定的物种中，10,227 条具有同构建体的其他结构，305 条通过初步家族检查。规定的代谢蛋白范围有 41 个参考位点，全部核查完毕。2 个参考位点原子完整，进入 8 个两态比较。3 个入口变化不足，5 个在原始 mmCIF 中发现完整化学序列有差异。新增严格阳性为 0。[AHoJ-DB 作者数据](https://apoholo.cz/db/archive) · [首批参考位点](../../review/strict_ahoj_curated_20261121/reference_qc.jsonl) · [余项](../../review/strict_ahoj_remainder_20261121/reference_qc.jsonl) · [逐位点几何与化学核验](../../review/strict_ahoj_curated_20261121/geometry_cases.jsonl)

进一步从此前 AHoJ 队列未包括的 76 个来源分类单元中筛选，覆盖 5,709 个归档条目。作者数据给出的 14 个合格初筛位点均因原子、占有率或配体实例条件排除。另外直接枚举相同来源的沉积构建体，覆盖 4,016 个高分辨率实验条目。登记 30 个配对与配体规格，24 个通过家族与构建体核验，7 对结构的 27 个位点完成几何前置核验。19 处局部原子不全或有歧义，其余 8 处配体原子不全、占有率或构象有歧义。[作者参考位点核查](../../review/strict_ahoj_enzyme_species_20261121/reference_qc.jsonl) · [独立枚举的逐位点原子记录](../../review/strict_enzyme_constructs_20261121/geometry_cases.jsonl)

PSCDB 的 1,084 条运动记录对应 839 对配体结合与游离结构。按两态分辨率、完整化学构建体、来源和排重规则，剩下 1 个规格。2HV6／2HV7 的两态可分类结构域各覆盖 34.4% 的全序列，未通过预注册的结构域覆盖要求。[PSCDB 原始论文](https://doi.org/10.1093/nar/gkr966) · [839 对逐项判定](../../review/strict_pscdb_20261121/author_pairs.jsonl) · [两态结构域核验](../../review/strict_pscdb_20261121/domain_completeness_audit.jsonl)

另重审 PocketMiner 论文补充数据 1 的 38 对实验结构，75 个 PDB 均取回了元数据。其中 19 对超出本轮已登记的来源或蛋白功能范围，9 对已使用过沉积结构或测量，6 对为缓冲物或复合配体，其余 4 对涉及历史家族、未解析结构域或不一致的化学构建体。本批新增严格家族为 0。论文给出的运动分类只用于定位原实验。[PocketMiner 原始论文及补充表](https://doi.org/10.1038/s41467-023-36699-3) · [逐行筛查记录](../../review/strict_pocketminer_cases_20261121/source_rows.jsonl)

又从五种已有开盖或口袋结构报道的脂肪酶出发，找齐 60 个含对应 UniProt 号的沉积结构。符合来源和衍射要求的 49 个条目中，113 条链的 ECOD H 组曾在本项目出现，8 条链缺少分类。此次没有新增可登记的盲测家族。[脂肪酶 B 开闭态原论文](https://pubmed.ncbi.nlm.nih.gov/26447231/) · [全部来源条目](../../experiments/strict_food_lipases_20261122/source_entries.json) · [逐链家族证据](../../review/strict_food_lipases_20261122/ecod_witnesses.jsonl)

从 17 个额外的天然配体蛋白及代谢酶出发，检查了含对应登录号的 220 个结构。其中 10 对结构产生 21 个未测过的结构方向、链和配体组合。12 个确实定位到配体的位点均发现局部原子缺失或坐标有歧义，另 9 个组合在指定链上无法定位相应实例。文献给出的开盖或配体结合描述没有作为开闭标签。[全部候选与来源](../../experiments/strict_gate_carriers_20261122/selection_protocol.json) · [逐位点结构判定](../../review/strict_gate_carriers_20261122/geometry_cases.jsonl)

Alonso-Gil 的糖结合酶清单中有 39 对不同的实验结构。两态共 78 个条目均已取回元数据。其中 28 对不在已登记的来源和功能范围，8 对未满足衍射条件，2 对构建体不同，1 对缺少可单独定义的结合态配体。该清单没有合格盲测位点。[作者数据](https://github.com/drsalonsogil/Apo-holo) · [39 对逐项筛查](../../review/strict_cazyme_pairs_20261122/author_pairs.jsonl)

另在 SBAlign 作者保存的 D3PM 实验清单中核对了 1,591 个有方向的链对，对应 1,321 对不同沉积结构。按原归档标识核对两态作者链，其中 1,311 个链对受 ECOD 分类、既有家族或两态结构域不一致限制，154 个链对使用同一或历史沉积。其余链对涉及的 162 个条目均已核对原始 RCSB 元数据，81 对未过衍射条件，45 对未过本批来源与功能筛查。进入位点几何复算的为 0 个。[D3PM 论文](https://doi.org/10.1186/s12859-022-04595-0) · [SBAlign 作者归档](https://doi.org/10.5281/zenodo.8066711) · [逐个链对的判定](../../review/strict_d3pm_archive_20261122/author_pairs.jsonl)

考虑到原方案并未限定物种，另为这两份清单里的七种明确参与糖代谢的酶扩展来源。根据原始结构标题确认了水稻 β-葡糖苷酶及嗜热菌 GH63 糖苷水解酶，并取回七种蛋白的全部 33 个沉积条目。这批有 25 个条目在酶、序列及衍射初筛后到达逐链结构域核验，26 条链受 ECOD 分类或既有家族限制，另 17 条链受 CATH 分类、覆盖或既有家族限制。新的独立候选配对为 0。[水稻酶的沉积记录](https://www.rcsb.org/structure/3GNP) · [GH63 的沉积记录](https://www.rcsb.org/structure/4WVB) · [全部 33 个条目的逐链复核](../../review/strict_sugar_siblings_20261122/entry_audit.jsonl)

用同批代谢复合物单独寻找严格口袋时，先整组移出产生新界面问答的两个系统。其余 57 对结构按两个参照方向检查，共 114 项。3 个物理配对得到 250 个不同链或配体规格，其中 250 个都在目标或伙伴上检出历史 ECOD 家族重合。独立性门槛后进入局部口袋几何复算的位点为 0。[选样与方向](../../experiments/strict_unexposed_complex_sites_20261122/cohort.json) · [250 项的逐条排除记录](../../review/strict_unexposed_complex_sites_20261122/metadata_audit.jsonl)

又核查了 8 种有依克多因、甜菜碱、胆碱或海藻糖结合实验的天然蛋白，覆盖 28 个沉积条目。13 个条目通过初筛后进入逐链家族复核，23 条链的 ECOD 分类缺失或与历史家族重合；最后可进入局部筛查的独立配对为 0。例如，TeaA 的公开研究确实提供了含配体和未结合结构，但在本项目既有家族面板下仍需通过同样的隔离要求。[TeaA 原始实验](https://doi.org/10.1073/pnas.1112534108) · [八种蛋白逐条筛查](../../review/strict_compatible_solutes_20261122/entry_audit.jsonl)

以前有 11 个位点达到入口变化条件并做完整网格复算，涉及 3 类结构域。将这 3 种原蛋白的 UniProt 号全部排除，再在相同 CATH、Pfam 家族中寻找其他蛋白。CATH 4.4 的 642 个沉积条目中，625 个现行，另有 17 个已撤换，其 14 个不同的正式替代条目均已包含。27 种其他蛋白共有 67 个条目通过同源来源初筛。380 个位点规格通过家族复核，实际逐一定位并核查了 **175 个配体位点**。其中 130 个有邻近蛋白原子缺失或歧义，26 个配体原子有歧义，16 个缺所需入口 Cα，3 个配体重原子不完整或重复。严格阳性为 0。[跨登录号选样](../../experiments/strict_homolog_apertures_20261122/homolog_rule.json) · [175 个位点的原子判定](../../review/strict_homolog_apertures_20261122/geometry_cases.jsonl) · [替代条目核查](../../review/strict_homolog_apertures_20261122/replacement_entries.json)

再沿 7 个原位点所在的代谢与植物配体蛋白追查，要求其他 UniProt 蛋白具有相同的整条链 CATH 结构域组合。324 个条目对应 314 个现行沉积，10 个撤换条目的继任者均已覆盖。18 种其他蛋白的 37 个沉积通过初筛，12 个规格通过完整家族门槛。新定位的 18 个位点中，12 个局部原子缺失或有歧义，6 个缺少足够的口袋内壁残基。合并两批同源筛查后再去重，把其中 33 个此前未单独自比的参考配体实例逐一与自身坐标比较，达到参照质量要求的有 0 个。[整链家族选样](../../review/strict_metabolic_aperture_homologs_20261122/homolog_census.json) · [位点排除证据](../../review/strict_metabolic_aperture_homologs_20261122/geometry_cases.jsonl) · [参考位点自比](../../review/strict_homolog_reference_states_20261122/self_reference_quality.jsonl)

在这两批同源蛋白的 104 份沉积中，又筛了两态含相同配体的 176 种链与配体组合，涉及 18 对结构。31 个实测参照位点中有 2 个局部原子完整。与其他构象配对后，3 个通过家族隔离的位点中有 2 个在另一态缺原子。余下的酵母金属伴侣蛋白 1CC8／1CC7 在同一配体位置的入口由 7.52 变为 9.03 Å。独立重算 24 组参数，主条件体积和方向一致性均未通过。回查两种参照蛋白的全部 21 份沉积，余下可测新组合为 0。[参照位点原子审查](../../review/strict_shared_ligand_homologs_20261122/reference_quality.jsonl) · [双实现网格结果](../../review/strict_shared_ligand_homologs_20261122/independent_grid_summary.json) · [相同蛋白的其他沉积](../../review/strict_homolog_clean_siblings_20261122/selection.json)

## 文献标注的功能门控

既有配体入口距离面板有 15 道题、10 个保守分组，其中 10 道天然稳定、4 道距离减小、1 道距离增大。它们依据固定入口片段的几何距离分类。下述 23 条推理考查原始文献指定的功能盖部，来自 1 个系统的 1 道独立题。[入口面板的真值与实际基线](EXPERIMENT_STATUS_20261118.md)

在人 α-生育酚转运蛋白的 1OIP 和 1OIZ 中，原始化学序列逐位相同，共 278 个残基。作者在维生素 E 与去垢剂晶体中分别观察到盖合和盖开。本次取文献指定的盖部 4 个残基和口袋底部 3 个残基，各取 Cα 质心，两种解析方法独立计算两质心间距。主链配对得到 **14.93 → 19.37 Å**，增加 **4.43 Å**。换用开放结构的 B 链副本，增加 4.34 Å。两次开态测量共用同一衍射条目。该对可测功能盖部运动，严格口袋盲测还要求同一位点的完整体积和可达性证据，且两态在已发布的 CATH 分类中存在差异。作业 20580034 已回收 23/23 条回答。直接给配对坐标时，Qwen3.5-9B 完整正确 0/1，Fold2Reason 为 0/1。给定几何事实时分别为 0/1 和 1/1。允许自主调用的配对题完整正确 1/1，实际工具调用 2 次。在事后的格式复核中，只移除包围整份回答的 Markdown 代码围栏，Qwen 给定事实这一条随即通过全部几何和证据检查。主表沿用原先的严格 JSON 评分。[逐题评分](../../review/tocopherol_gate_qa_20261121/scores.jsonl) · [格式复核](../../review/tocopherol_gate_qa_20261121/outer_fence_audit.jsonl) · [门控作业回执](../../review/tocopherol_gate_qa_20261121/slurm_completed_20580034.jpg) [原始结构论文](https://doi.org/10.1016/S0022-2836(03)00724-1) · [两次独立原子核验](../../review/tocopherol_gate_20261121/geometry.jsonl)

## 接触变化分类

按讲解第 14.3 节，把同题的两个独立单态判定合成接触获得、失去、保持接触、保持不接触四类。全部 2,006 题中有 **6/672** 道变化题、**653/1334** 道稳定题得出正确类别。模型给出 1,957 次“保持接触”，实际该类只有 665 题。四类平衡准确率为 **25.00%**，宏 F1 为 **0.1337**。以 132 个保守组重采样 5,000 次，对应 95% 区间为 24.58%–25.45% 和 0.1268–0.1417。另在 E6 的 64 道配对题中直接读取模型生成的变化字段，基础模型答对 21/64，平衡准确率 31.18%，宏 F1 0.2958。两种分母和答题接口各自计算。[主集逐题推导](../../review/contact_change_metrics_20261121/main_derived_changes.jsonl) · [13 个检查点的直接变化回答](../../review/contact_change_metrics_20261121/explicit_E6_changes.jsonl) · [混淆矩阵、逐类分数及分组区间](../../review/contact_change_metrics_20261121/summary.json)

## 三个训练外既有家族的严格口袋迁移

PLA2、TAF1、Fab 共 4 个构象对，其中 TAF1 的两对共享一个结构。按可得注释，与 E6 的实际训练、验证池均未检出 PDB、序列、MMseqs2、Pfam、CATH 或 ECOD H 组重合。这 4 道题在历史实验中已使用。冻结的 24 个请求涵盖每题的六种输入；基础模型和 12 个训练检查点接受原提示。另对基础模型在事实和序列条件下使用三个固定随机种子。已评分 336/336 条，已回齐三次采样的 8/8 个题目条件中，7 个三次均完整答对。[训练隔离核验](../../review/e6_heldout_family_audit_20261121/summary.json) · [冻结协议](../../experiments/strict_transfer_20261121/protocol.json) · [本次归档逐题评分](../../review/strict_transfer_20261121/scored/strict_transfer_results_20261122_054044/rows.jsonl)

| 基础模型的同题输入 | 已取回 | 完整正确／已取回 | 三家族等权完整正确率 |
|---|---:|---:|---:|
| 完整原子坐标 | 4/4 | 0/4 | 0.00% |
| 刚体变换后的原子坐标 | 4/4 | 0/4 | 0.00% |
| 给定几何事实 | 4/4 | 4/4 | 100.00% |
| 交换两态的几何事实 | 4/4 | 4/4 | 100.00% |
| 逐题匹配序列 | 4/4 | 4/4 | 100.00% |
| 缺失 B 的几何事实 | 4/4 | 4/4 | 100.00% |

纯序列和缺失证据条件按各自冻结的可回答字段及拒答要求评分。家族等权结果在该条件四个构象对集齐后报告。源答案、提示、模型版本、适配器哈希、解码 token 及逐题评分可从归档回查。输入每增加一个版本，独立家族数仍为 3。[本次算力中心原始归档](../../review/strict_transfer_20261121/received/strict_transfer_results_20261122_054044.zip) · [各训练检查点相对基础模型的同题差值](../../review/strict_transfer_20261121/latest_verified.json)

下表为相对基础模型的完整回答正确率差值，单位为百分点。每个种子先做同题比较，每家族等权，再对 7、17、27 三个训练种子取均值。六种输入与四种训练方法的 24 项比较均已集齐三个种子。三家族的效应按描述性结果报告。基础模型的 8/8 个完整重复采样题目条件在三次生成中给出了同一个有效标签，7/8 个三次均满足全部字段要求。此次已核验推理消耗 7,392,721 个输入 token、29,125 个输出 token，各题记录的生成耗时合计 40.03 小时（并行作业按题累计）。[逐种子、逐家族配对差值](../../review/strict_transfer_20261121/training_arm_effects.json)

Slurm 分配记录已与各条回答的作业号核对。严格口袋原阵列及续跑合计 1372.06 核小时，新增门控 9.23 核小时，IDH3 原生自由回答 30.25 核小时，五选一 6.69 核小时。四项均在免费 CPU 队列运行，GPU 用量为 0。严格口袋的分配用时包含此前超时或节点故障的原分片。[逐作业 Slurm 记录](../../review/strict_transfer_20261121/cluster_accounting.json) · [算力中心终端完成回执](../../review/strict_transfer_20261121/slurm_completed_20577797.jpg)

| 同题输入 | 单态训练 | 配对训练 | 配对加不变性 | 配对加证据 |
|---|---:|---:|---:|---:|
| 完整原子坐标 | +0.00 | +0.00 | +0.00 | +0.00 |
| 刚体变换后的原子坐标 | +0.00 | +0.00 | +0.00 | +0.00 |
| 给定几何事实 | +0.00 | +0.00 | +0.00 | +0.00 |
| 交换两态的几何事实 | +0.00 | +0.00 | +0.00 | +0.00 |
| 逐题匹配序列 | +0.00 | +0.00 | +0.00 | +0.00 |
| 缺失 B 的几何事实 | +0.00 | +0.00 | +0.00 | +0.00 |

## 变换正确性与原生多链概率

对原 E6 归档逐条重算 2,912 个分数。基础模型在原始输入和刚体变换两次都答对 A 态、B 态及变化标签的有 4/16，连同距离和证据全部正确的有 0/16。重编号分别为 2/16 和 1/16，每组 16 题属于 8 个保守组。另对 13 个检查点的 832 个双态输出按自然变化和稳定分层，基础模型的距离变化绝对误差分别为 4.11 Å（32 题）和 1.91 Å（32 题）。[逐题变换对照](../../review/guide_reaudit_20261121/e6_invariance_pairs.jsonl) · [逐题双态距离](../../review/guide_reaudit_20261121/e6_paired_distances.jsonl) · [分组区间与全部检查点](../../review/guide_reaudit_20261121/summary.json)

| 原生五选一条件 | 限定选项正确 | 五个有效选项的平均首 token 概率质量 | 五类条件 Brier | 含其他首 token 的六类 Brier | 五类条件 ECE |
|---|---:|---:|---:|---:|---:|
| 原生双态 | 9/52 | 1.09% | 1.027 | 1.975 | 0.3995 |
| 序列 | 10/52 | 1.34% | 0.915 | 1.969 | 0.3195 |
| 交换双态 | 9/52 | 1.06% | 1.022 | 1.976 | 0.3938 |
| 文本事实 | 14/52 | 61.00% | 1.076 | 1.069 | 0.4874 |

每行来自 26 题、两种选项顺序、3 个复合物。Brier 采用各类概率误差平方和，越小越好。原生双态自由贪心选对 0/52，限定五选一时有 9/52 选对，兼顾两种选项顺序的有 0/26。条件 Brier 只计算给定五个选项的概率分布；六类另计落到其他 token 的概率。从原始首 token 概率同时计算了总体和逐家族的覆盖率—风险曲线。[逐题概率与答案](../../review/guide_reaudit_20261121/native_probability_rows.jsonl) · [风险曲线及家族宏平均](../../review/guide_reaudit_20261121/summary.json)

ECE 使用五个固定等宽置信度区间，基于五个有效选项归一化后的概率。另对新增类群筛选的 95 个实验结构逐链审查。76 个主链不全或有歧义，11 个含非标准聚合物，另有装配、长度或多模型问题。通过者为一对天然黄素电子传递复合物结构。两态的 7/9 Å 安全边界内没有接触获得或丢失。[逐题校准](../../review/guide_reaudit_20261121/native_calibration.json) · [89 对完整装配核验](../../review/native_model_partner_pairs_20261121/pairs.jsonl)

对两条伙伴的 UniProt 号取全部 RCSB 沉积交集，仅有 4YLF、4YRY。74,655 个共用反射的实测振幅相关系数为 0.858，最大晶胞边长差为 1.32%，通过既定的独立衍射数据判据。按两份原始 mmCIF 重算了 6 道稳定界面题。两个状态共 4 条伙伴链记录，涉及两种序列。4 条记录在已发布的 CATH 4.4 中均缺足够覆盖，故该对未进入新增已确认家族的原生 LLM 推理。[RCSB 的 4YLF](https://www.rcsb.org/structure/4YLF) · [RCSB 的 4YRY](https://www.rcsb.org/structure/4YRY) · [衍射对账](../../review/native_flavin_siblings_20261121/pair_audit.jsonl) · [逐链独立性](../../review/native_flavin_family_20261121/family_audit.jsonl) · [正式版 CATH 复核](../../review/cath_released_domain_audit_20261121/native_release_checks.json)

直接从 RCSB 提取植物及具名代谢、肌肉调节和电子传递系统的两蛋白沉积结构，在 677 个条目中登记了 6 对此前未测的异源复合物。对涉及的 9 个 PDB 逐个展开生物学装配 1，均有主链原子缺失或歧义。新登记原生问答数为 0。[来源与构建体](../../review/native_assembly_partners_20261121/selection.json) · [完整装配逐项核验](../../review/native_assembly_partners_20261121/states.jsonl)

另从 Hamp 与 Rost 的原始补充数据检查相同序列组及相同蛋白组。两组分别有 14,078 和 112,344 条作者记录。在从未测试的生物学装配 1 配对中，分别有 9 对和 0 对通过本项目的伙伴身份、构建体及初步家族筛查。另检索 RCSB 声明没有未建模残基的 1,188 个条目，新增 1 对，两态实际各有部分主链原子占据多个位置。[原始界面论文](https://doi.org/10.1371/journal.pcbi.1002623) · [相同序列组](../../review/native_published_interfaces_20261121/summary.json) · [相同蛋白组](../../review/native_published_sameprot_20261121/summary.json) · [零未建模残基条目](../../review/native_complete_metabolism_20261121/summary.json)

将上述来源的候选合计去重，得到 16 对、19 个结构。两套距离实现确认 5 对的可见残基中有跨链接触重排，涉及 3 个不同伙伴组合。只有人异柠檬酸脱氢酶 IDH3 的 α／γ 异二聚体 5GRI／5YVT 同时满足相对既有原生面板的双伙伴家族隔离和衍射独立性。共同实测反射 41,379 个，振幅相关为 0.435。另 4 对的衍射数据不可用或未达到独立性判据。5GRI／5YVT 的 9 道题含 3 道接触形成、3 道保持接触和 3 道保持不接触。例如，跨链第 173、238 位残基的最小 Cα 距离由 13.46 Å 变为 6.92 Å。[5GRI](https://www.rcsb.org/structure/5GRI) · [5YVT](https://www.rcsb.org/structure/5YVT) · [19 个结构逐原子核验](../../review/native_partial_geometry_20261121/observed_atoms.jsonl) · [家族与衍射记录](../../review/native_rearranged_evidence_20261121/pair_evidence.jsonl) · [逐题坐标及距离](../../review/native_partial_geometry_20261121/observed_contact_questions.jsonl)

### IDH3 两条共同解析区段的原生问答

另对上述三个发生真实重排的系统穷举当前含双方 UniProt 登录号的 109 个 RCSB 条目。52 个结构通过来源、实验及伙伴前置条件，只有 1 个通过完整原生输入要求。87 对精确构建体配对中，两态同时具有可完整编码主链的配对数为 0。[同伙伴全部沉积条目](../../experiments/native_rearranged_siblings_20261121/source_entries.json) · [完整链复算](../../review/native_rearranged_siblings_20261121/summary.json)

另查哺乳动物消化、乳糖合成和食源调节蛋白的 460 个结构。在两种蛋白的身份、序列和化学构建体逐一匹配后，新增乳糖合酶复合物的 15 对、6 个不同沉积结构。在这 15 对的全部共同可见 Cα 上，达到 7／9 Å 跨链接触形成或消失判据的为 **0 对**。六个沉积结构的完整双链主链均有缺失或占有率歧义。[全体来源与排除原因](../../review/native_digestive_partners_20261122/entry_audit.jsonl) · [逐对接触几何复算](../../review/native_digestive_observed_20261122/pair_geometry.jsonl) · [逐原子复核](../../review/native_digestive_observed_20261122/observed_atoms.jsonl)

进一步核验着丝粒蛋白、钙调节、消化或糖代谢范围内 4 个重复双伙伴组合的 79 个公开条目。与既有配对去重后再登记 2 对；所涉 4 个结构均有主链原子缺失或歧义。[补充的完整装配核查](../../review/native_cellular_partners_20261122/summary.json)

两态的完整链长分别为 339 和 354 个残基。按预先登记的规则，为每条链选择两态都具有唯一、全占有率 N／Cα／C／O 的最长连续区段，得到第 81–318 位和第 15–347 位。两态各保留 571/693 个残基和原始两链相对位姿。9/9 道题的查询位置都保留，已逐一映射到原编号。官方 EvoLlama 的 ProteinMPNN、ESM2、融合层和语言模型用于这项区段条件。两份沉积结构均有残基缺乏完整实测主链，因此无法进行所有位置均有实测坐标的对照。[原编号映射](../../review/native_idh_core_qa_20261121/residue_mapping.json) · [冻结协议及权重校验](../../experiments/native_idh_core_qa_20261121/protocol.json)

三个分片共取回 **99/99 条**。其中 81 条实际通过结构编码器和语言模型融合，覆盖 9 道不同界面题。评分要求答案、距离、变化和证据均符合冻结格式。[原始归档](../../review/native_idh_core_qa_20261121/received/native_idh_core_results_20261122_002409.zip) · [逐题评分](../../review/native_idh_core_qa_20261121/scored/native_idh_core_results_20261122_002409/rows.jsonl)

| 条件 | 已评分 | 全字段正确 | JSON 可解析 | 距离正确 | 证据正确 |
|---|---:|---:|---:|---:|---:|
| 原生双态 | 9 | 0 | 0 | 0 | 0 |
| 单态 A | 9 | 0 | 0 | 0 | 0 |
| 单态 B | 9 | 0 | 0 | 0 | 0 |
| 逐题匹配序列 | 9 | 0 | 0 | 0 | 0 |
| 已给几何事实 | 9 | 0 | 0 | 0 | 0 |
| 缺失一态 | 9 | 0 | 0 | 0 | 0 |
| 交换两态 | 9 | 0 | 0 | 0 | 0 |
| A／A | 9 | 0 | 0 | 0 | 0 |
| 刚体变换 | 9 | 0 | 0 | 0 | 0 |
| 重编号 | 9 | 0 | 0 | 0 | 0 |
| 匿名链名 | 9 | 0 | 0 | 0 | 0 |

对同一批 9 道题另做五选一。每道题在四种输入下分别运行两种选项顺序。作业 20581189 的 **72/72 条**回答已逐题核验。自由输出按模型实际生成的第一个 token 评分。选项内评分按 A–E 各自两种写法的概率之和取最大值。仅在两个顺序都答对时，才计入表中最后两列。[冻结方案](../../experiments/native_idh_choice_20261122/plan.json) · [原始输出及首 token 分数](../../review/native_idh_choice_20261122/received/native_idh_choice_results_20261122_final.zip) · [逐题评分](../../review/native_idh_choice_20261122/scores.jsonl)

| 输入 | 自由输出答对／18 | 选项内最高概率答对／18 | 两种顺序自由输出均正确／9 | 两种顺序选项内均正确／9 |
|---|---:|---:|---:|---:|
| 原生双态 | 0/18 | 5/18 | 0/9 | 0/9 |
| 交换两态 | 0/18 | 5/18 | 0/9 | 0/9 |
| 逐题匹配序列 | 0/18 | 5/18 | 0/9 | 0/9 |
| 给定几何事实 | 6/18 | 7/18 | 2/9 | 2/9 |

固定题目和选项顺序后，原生双态、交换两态和纯序列三种输入在 **18/18** 个比较中选出了相同的最高概率类别。交换两态本应让其中 6 个比较的正确类别改变。自由生成在三种输入下均以 `The` 开头的比较有 18/18 个。原生双态平均分配给五个选项的总概率为 0.20%，给定事实后为 67.55%。这些数字来自同一套 9 道题、同一个异源系统。[同题同选项顺序逐项对照](../../review/native_idh_choice_20261122/matched_conditions.jsonl)

### IDH3 完整双链序列与共同实测坐标的原生问答

原方案要求查询所需的局部原子足够完整。对这 9 道跨链 Cα 接触题，两个状态的查询原子均已实测。本项保留两条链的全部 **693 个序列位置**和装配 1 的相对位姿，并将两态可见范围匹配。655 个位置在两态都具有唯一、全占有率的 N／Cα／C／O，其中两条链分别有 322/339 和 333/354 个位置。另 38 个位置保留真实氨基酸，两态同时关闭其结构特征。新增读取器结合 PDB 的 SEQRES 与原位 ATOM 编号，将这些位置交给官方 ProteinMPNN 的缺失坐标掩码。全部实测的 571 位对照在原读取器和新读取器下产生逐值相同的结构表示。[逐位点可见范围](../../review/native_idh_seqres_20261122/coordinate_support.json) · [读取器数值对照](../../review/native_idh_seqres_20261122/parser_control.json) · [冻结方案](../../experiments/native_idh_seqres_20261122/eligibility.json)

该条件已完成 **99/99 条自由回答和 72/72 条五选一**。三份运行回执都核验了跨链邻居、缺失处结构表示为零、两态该处融合表示一致、同态对照、交换、刚体变换、重编号和匿名链名。这些对照的融合表示最大绝对误差为 0.000002。按同题、同选项顺序比较，原生双态、交换和纯序列在 18/18 次比较中给出了同一最高概率类别。将两种坐标覆盖范围在同题、同选项顺序下配对，原生双态的最高概率类别有 18/18 次保持一致。作业号为 20581249、20581250、20581251，Slurm 分配合计 42.88 核小时，均在 CPU 队列正常退出。[原始回答与分片输入审计](../../review/native_idh_seqres_20261122/received/native_idh_seqres_results_20261122_final.zip) · [自由回答逐题评分](../../review/native_idh_seqres_20261122/free_scores.jsonl) · [五选一逐题评分](../../review/native_idh_seqres_20261122/choice_scores.jsonl) · [两种坐标覆盖范围的逐题对照](../../review/native_idh_seqres_20261122/paired_with_contiguous_regions.jsonl)

| 同题输入 | 自由 JSON 全字段正确／9 | 五选一自由答对／18 | 选项内最高概率答对／18 | 两种顺序选项内均正确／9 |
|---|---:|---:|---:|---:|
| 原生双态 | 0/9 | 0/18 | 5/18 | 0/9 |
| 交换两态 | 0/9 | 0/18 | 5/18 | 0/9 |
| 逐题匹配序列 | 0/9 | 0/18 | 5/18 | 0/9 |
| 给定几何事实 | 0/9 | 6/18 | 7/18 | 2/9 |

### 具有不同实验晶型的四链甘氨酸脱羧酶

另查氨基酸代谢来源的 70 个条目，再按 7 组明确的营养代谢伙伴检索。后者有 25 个共现条目，其中 19 个符合衍射初筛，15 个含来源和功能均匹配的两种伙伴。4 对同构建体结构以前只查过整链主链完整性。追溯该来源后，对 17 个已登记的代谢伙伴组合逐一检查两态共同可见的坐标，覆盖 63 对、63 个结构。两套距离计算确认 4 对有跨链接触重排，共 36 道几何题。4 对归属两个系统，按旧的同指标反射重合判据均未通过。支链酮酸脱氢酶的两对同晶型结构仍保留在衍射判据未定组。[来源和逐条筛查](../../review/native_nutrient_accessions_20261122/entry_audit.jsonl) · [坐标复算](../../review/native_metabolic_common_20261122/pair_geometry.jsonl) · [原衍射判据记录](../../review/native_metabolic_evidence_20261122/pair_evidence.jsonl)

甘氨酸脱羧酶的补充证据来自原作者的晶体实验。1WYT 是未结合辅因子的晶型 I，空间群 P 3₂ 2 1，2002-03-05 采集；1WYU 是结合辅因子的晶型 II，空间群 P 2₁ 2₁ 2₁，2004-06-12 采集。两套原始沉积有不同的结构因子、晶胞和采集记录。两态蛋白化学序列逐位相同，生物学装配均为 α₂β₂，两个伙伴之间没有共价桥。两条伙伴链都通过相对既有原生面板及 IDH3 的序列、Pfam 和 CATH 隔离。1WYV 共用同一个未结合态及家族，作为同系统复核。配体和晶格条件同时变化，几何问答只能支持所列晶体结构之间的差异。[原作者论文](https://link.springer.com/article/10.1038/sj.emboj.7600632) · [1WYT](https://www.rcsb.org/structure/1WYT) · [1WYU](https://www.rcsb.org/structure/1WYU) · [化学、晶型及家族核验](../../review/native_glycine_assembly_20261122/provenance.json)

原生模型输入保留四条链、每态 1,824 个序列位置和相对位姿。两态四个拷贝按伙伴分别取共同完整主链，共 1,816 个位置同时有坐标，8 个位置使用相同缺失掩码。9 道问题中，接触形成、保持接触、保持无接触各 3 道，全部查询位置均有完整结构证据。每道取两种伙伴所有拷贝间的最小 Cα 距离。例如两类伙伴的 315 与 171 位残基由 12.08 Å 变为 5.85 Å。全词表贪心、限定五类读出与自由 JSON 分别报告。[坐标覆盖](../../review/native_glycine_assembly_20261122/coordinate_support.json) · [逐题几何验证](../../review/native_glycine_assembly_20261122/geometry_validation.json) · [推理与评分协议](../../experiments/native_glycine_assembly_20261122/protocol.json)

三个 Slurm 作业 20581303, 20581304, 20581305 已取回 **126/126** 条。自由问答 54 条，原生双态、交换、重编号、匿名化、匹配序列、给定实测距离及证据各 9 条，全字段正确数分别为 0、0、0、0、0、0。五选一 72 条。原生双态的自由单字母命中 0/18，限定五类读出 3/18，两个选项顺序都正确 0/9。交换、匹配序列和给定距离的限定读出依次为 1/18、4/18、7/18。固定同一道题和选项顺序后，原生双态、交换、纯序列三条件在 18/18 次选中同一类别。官方编码器的跨伙伴近邻边最少为 17,631 条，交换、重编号及匿名化的最大投影误差为 0。累计分配 57.00 CPU 核小时。[自由回答逐题评分](../../review/native_glycine_assembly_20261122/free_scores.jsonl) · [五选一逐题评分](../../review/native_glycine_assembly_20261122/choice_scores.jsonl) · [模型与作业回执](../../review/native_glycine_assembly_20261122/latest_verified.json)

进一步逐残基核查发现，甘氨酸脱羧酶主比较的 9 道题在两态的全部副本都具备查询残基的全部侧链重原子。结合态辅因子 PLP 连在 β 链第 266 位赖氨酸上。所有查询残基重原子到该修饰残基的最近距离为 9.89 Å。9 题均未直接查询被修饰位置。[36 道题的化学核验与实测距离](../../review/native_metabolic_common_20261122/query_chemistry.jsonl)

### 同晶型异束线的支链酮酸脱氢酶补充问答

1UMC／1UMD 的蛋白构建体和 α₂β₂ 化学计量相同，两个伙伴均与既有原生问答、IDH3 和甘氨酸脱羧酶通过序列及结构域隔离。这个体系以前已有几何筛查。本次选择两条记录中采集日期、同步辐射束线和波长都不同的比较。两次采集相隔 67 天，分别使用 BL44B2 的 1.0000 Å 和 BL45XU 的 1.0718 Å。两份结构因子中有 83,864 个共同的正振幅及其不确定度，分十个分辨率区间独立校正尺度后，有 10,759 个差值超过合并测量不确定度的五倍。两结构的空间群相同，原晶胞变化判据仍为未定。沉积记录证实两套独立采集，单独生长的晶体个数未获证实。[原作者论文](https://pubmed.ncbi.nlm.nih.gov/15033367/) · [1UMC 的实验记录](https://www.rcsb.org/experimental/1UMC) · [1UMD 的实验记录](https://www.rcsb.org/experimental/1UMD) · [两套衍射及家族核验](../../review/native_branched_acid_20261122/provenance.json)

原生模型每态保留四链的 1,382 个氨基酸位置，其中 1,368 个位置在两态都有完整主链，14 个位置使用相同掩码。9 道题含 3 道接触消失、3 道保持接触、3 道保持无接触。所有查询残基的侧链重原子均在两态实测，两个状态都没有蛋白链的共价修饰记录。[坐标覆盖](../../review/native_branched_acid_20261122/coordinate_support.json) · [冻结推理协议](../../experiments/native_branched_acid_20261122/protocol.json)

作业 20581308, 20581313, 20581314 已取回并评分 126/126 条。原生、交换、重编号、匿名化、匹配序列及给定事实的自由 JSON 全字段正确数依次为 0、0、0、0、0、0，每种条件各 9 条。原生五选一自由单字母正确 0/18，限定五类正确 5/18，两种顺序均正确 0/9。交换、序列、事实三种条件的限定五类正确数为 5/18、5/18、2/18。固定选项后，原生、交换和序列读出的类别在 3/18 次相同。累计分配 44.47 CPU 核小时。[自由问答评分](../../review/native_branched_acid_20261122/free_scores.jsonl) · [五选一评分](../../review/native_branched_acid_20261122/choice_scores.jsonl) · [独立核验回执](../../review/native_branched_acid_20261122/latest_verified.json)

### 全长原生模型在同题对照中是否响应结构变化

作为历史参照，血红蛋白 1HHO／1HGC 的两个四链装配每态均有 574/574 个实测主链位置，9 道题的 72 条生成已评分。血红蛋白家族早已进入基准。对本次新纳入的独立重排体系，“每个序列位置的主链都实测”仍是一项尚缺的额外对照。[历史血红蛋白的逐链原子覆盖](../../review/native_multichain_20261115/evolllama/input_audit.json) · [72 条原生问答的运行核验](../../review/experiments_20261115/audit_complete/run_audit.json)

每个系统固定同样的 9 道题，每题使用两套选项顺序。下表使用限定五类的读出。原生、交换和纯序列三条件的氨基酸序列完全相同。纯序列条件的正确答案为“证据不足”，给定实测距离条件与原生输入共享几何真值。最后两列只统计要求方向反转的 3 道变化题，每题有两个顺序。[逐题逐选项配对](../../review/guide_reaudit_20261121/full_native_matched_controls.jsonl) · [按体系计数与源文件指纹](../../review/guide_reaudit_20261121/full_native_matched_summary.json)

| 体系 | 原生分类正确 | 序列正确拒答 | 给定距离分类正确 | 仅原生正确／仅给距离正确 | 交换前后仍选同类 | 交换前后两个方向均正确 |
|---|---:|---:|---:|---:|---:|---:|
| IDH3 | 5/18 | 5/18 | 7/18 | 4／6 | 6/6 | 0/6 |
| 甘氨酸脱羧酶 | 3/18 | 4/18 | 7/18 | 3／7 | 6/6 | 0/6 |
| 支链酮酸脱氢酶 | 5/18 | 5/18 | 2/18 | 5／2 | 6/6 | 0/6 |

## 可选的分子动力学压力测试

先导组的 7 条不同蛋白链各含 3 条独立模拟，共 21 条轨迹。每条轨迹在预先固定的 5 个时间位置取 4 个间隔。两种距离算法核验了固定程序答对的 217/217 题，其中获得接触 25 题、失去接触 24 题、保持接触和保持不接触各 84 题。7/7 的模拟序列与实验记录一致，均未检出与 E6 训练或验证的重合。6 个有完整的 CATH 和 ECOD 注释，6L34 缺 CATH 注释。该批 LLM 回答数为 0。[ATLAS 原始论文](https://doi.org/10.1093/nar/gkad1084) · [逐轨迹复算](../../review/atlas_stress_20261121/replicates.jsonl) · [217 道题及固定程序答案](../../review/atlas_stress_20261121/questions_and_fixed_answers.jsonl) · [先导组的实际训练隔离核验](../../review/guide_additional_families_20261121/summary.json)

讲解第 11.2 节将可选扩展定为 50–100 个蛋白。另从官方目录 1,938 条来源记录中预先选定 50 个不同 UniProt 蛋白。50 个蛋白均有 CATH 和 ECOD 注释，45 个有 Pfam 注释，按冻结的分类和 MMseqs2 阈值得到 50 个不同保守组。每个蛋白使用 3 条独立轨迹，每条取预先指定的一对帧。两种距离算法复核了 **50 个蛋白、150 条轨迹、503 道接触题**。获得、失去、保持接触、保持不接触分别为 112、97、144、150 道。[冻结选样](../../experiments/atlas_family_panel_20261121/protocol.json) · [同源与结构域核查](../../review/atlas_family_panel_20261121/group_audit.json) · [扩展面板全部逐题答案](../../review/atlas_family_panel_20261121/questions_and_fixed_answers.jsonl)

从这 50 个蛋白中各按冻结哈希选一题。每题的残基位置、序列、选项顺序都相同。Qwen3.5-9B 作业 20578535 已取回并评分 150/150 条。自由贪心回答中，直接给两态的两个 Cα 坐标答对 **13/50**，给定两态距离答对 **45/50**，仅有序列时正确拒答 **50/50**。给定距离的配对提升为 **64 个百分点**（50 个保守组同步重采样 5,000 次，95% 区间 50 至 78 个百分点）。13 题两种输入都答对，32 题仅给距离答对，0 题仅给坐标答对。这项诊断针对模拟轨迹中指定残基的接触变化。[盲化协议](../../experiments/atlas_contact_qa_20261121/protocol.json) · [全部实际回答及评分](../../review/atlas_contact_qa_20261121/scored/atlas_contact_results_20261121_154630/rows.jsonl) · [逐组配对区间](../../review/atlas_contact_qa_20261121/paired_group_results.json)

该作业使用算力中心 CPU，累计输入 39,655 个 token，输出 600 个 token，逐题推理合计 646.2 秒。Slurm 记录墙钟耗时 15 分 05 秒，32 个分配核心合计 8.04 核小时，GPU 用量为 0。模型在算力中心本地运行。中心最终结算金额未核实。[计算回执](../../review/atlas_contact_qa_20261121/slurm_completed_20578535.jpg) · [原始模型归档](../../review/atlas_contact_qa_20261121/received/atlas_contact_results_20261121_154630.zip)

## 八周工作与尚缺结果

| 周次 | 已完成的工作 | 待补或适用范围 |
|---|---|---|
| 1 | 127 对候选中排除 97 对。留下的 30 对先导覆盖 30 条不同序列、30 个保守组，共 327 题，已达到先导规模。 | [先导清单](../../data_manifest/pilot_manifest.jsonl) · [分组审计](../../splits/pilot_family_v1/summary.json)。 |
| 2 | 接触、入口距离、口袋和界面标签独立复算；本轮再核验候选原子和网格。 | 科学复核采用用户授权的 AI 审查与独立计算，人工专家签署为 0。 |
| 3 | 接入通用、专用与原生模型，审计匹配序列、交换、刚体变换、重编号、匿名化和证据缺失。 | 原生自由生成的格式和有效几何证据仍然薄弱。 |
| 4 | 接触冻结主集 223 对／132 个保守组，开发池 100 对／1,024 题／21 组，划分、模板、真值和哈希已冻结。 | 保守组用于隔离和统计，主集未逐一确证 132 个生物学家族。全项目新严格阳性家族的盲测清单仍为空。 |
| 5 | 主接触、298 条组合问答及连续口袋的直接、固定及自主工具实验已评分；新增天然门控 1 道独立题的 23 条模型输出已评分。 | 新严格口袋盲测尚无推理分母。 |
| 6 | 表示探针、重建与学习曲线、42 个原生位置对照、208 个既有五选一读出已核对。IDH3 共同连续区段已评分 99/99 条自由回答、72/72 条五选一，双链全长已评分 171/171。四链全长的甘氨酸脱羧酶已评分 126/126 条，同晶型异束线的支链酮酸脱氢酶补充组已评分 126/126 条。 | 原共有反射判据通过 1 个系统，不同晶型的原作者实验另证实 1 个。同晶型补充组的独立晶体数待证。两态全主链实测已有历史血红蛋白对照，新增独立重排体系的这项对照仍缺。 |
| 7 | E6 四组各三种子实训，完成逐题变换前后联合正确性及变化、稳定分层，三既有家族迁移已评分 336/336。 | 新严格阳性家族迁移的准确率、增益及区间均不可估。 |
| 8 | [论文草稿](../eight_week_completion_20261110/MANUSCRIPT.md)、[数据卡](../eight_week_completion_20261110/DATA_CARD.md)、[复现说明](../eight_week_completion_20261110/REPRODUCE.md)及本轮原始归档、冻结协议、逐题评分和审计表均已保留。 | 本版更新内部实验记录。 |

### 仍需补齐的科学证据

- **严格阳性口袋的新家族盲测。** 本轮新增 396 对实际检查的结构，达到全部冻结准入条件的新家族为 0。新家族上的模型准确率、训练增益与置信区间因此均无法估计。[候选、排除原因与网格复算](../../review/guide_reaudit_20261121/strict_screen_summary.json)
- **功能门控的跨家族重复。** 本批 23 次回答覆盖同一对 α-生育酚转运蛋白结构。跨蛋白的入口距离题已有实测，具有独立功能证据的门控仍需更多家族。[功能门控几何真值](../../review/tocopherol_gate_20261121/geometry.jsonl)
- **新增重排体系的全主链实测对照。** 三个新增体系均保留全长序列，查询残基在两态有坐标，仍有部分非查询位置需要缺失掩码。支链酮酸脱氢酶的两次衍射采集可核实，是否使用两枚独立晶体仍待证。[三体系的同题原生读出](../../review/guide_reaudit_20261121/full_native_matched_summary.json) · [支链酮酸脱氢酶的衍射来源](../../review/native_branched_acid_20261122/provenance.json)

## 本轮原始输出与本地复算

在已配置评测依赖的项目根目录，可用下列命令从本地保存的原始输出复算五个批次。这些归档保留推理输入指纹、实际模型输出和运行回执。严格口袋的筛查复算另使用项目中已保存的公开坐标与逐文件校验值。[归档路径、字节数、SHA-256 和评分器指纹](../../review/guide_reaudit_20261121/reproduce_latest.json)

- [严格口袋迁移的原始归档](../../review/strict_transfer_20261121/received/strict_transfer_results_20261122_054044.zip)
- [天然门控的原始归档](../../review/tocopherol_gate_qa_20261121/received/tocopherol_gate_results_20261121_201711.zip)
- [IDH3 全长双链的原始归档](../../review/native_idh_seqres_20261122/received/native_idh_seqres_results_20261122_final.zip)
- [甘氨酸脱羧酶全长四链的原始归档](../../review/native_glycine_assembly_20261122/received/native_glycine_results_20261122_042806.zip)
- [支链酮酸脱氢酶全长四链的原始归档](../../review/native_branched_acid_20261122/received/native_branched_results_20261122_050822.zip)

```sh
python -m evaluation.score_strict_transfer_20261121 strict_transfer_results_20261122_054044.zip 306661 85293065446bd9ac496d1c0836f45e2ea4e38e2402cb5d895cd6d85d7d4b512c
python -m evaluation.tocopherol_gate_qa_20261121 score tocopherol_gate_results_20261121_201711.zip 23673 288dfb10217f1577b2c8d480b946bd2caf7f3b4428f3df24c2cd0a5e830f684a
python -m evaluation.score_native_idh_seqres_20261122 native_idh_seqres_results_20261122_final.zip 139019 e5c721195951a1bdc9eb4008ab20a873fdb2b3715c5cd6f3387dad7ad1c9cd69
python -m evaluation.score_native_glycine_20261122 native_glycine_results_20261122_042806.zip 105681 559c1ad2d98c9037697c7b0462de52b2ab87654ff976f99905847e0610af0c9c
python -m evaluation.native_branched_acid_20261122 score native_branched_results_20261122_050822.zip 108094 edd54af0123e9e84feaf5e76edf72e01892fc2c8d6994e055381b7d2e993bdd3
python -m evaluation.strict_reaudit_evidence_20261121
python -m evaluation.cluster_accounting_reaudit_20261121
python -m evaluation.report_guide_reaudit_20261121
```

