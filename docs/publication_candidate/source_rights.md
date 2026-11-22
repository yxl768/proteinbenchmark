# 数据发布来源与权利审查

核对日期：2026-10-25。本文件检查论文候选包的来源、可复现范围和声明边界；它不是远程发布操作，也没有为课题组选定许可证。机器记录见 [release_gate.json](../../review/publication_candidate_20261025/release_audit/release_gate.json)，来源证据见 [source_rights_register.json](../../review/publication_candidate_20261025/release_audit/source_rights_register.json)。

**本地完整复现包可以继续完成。将同一个包作为“全部已开放授权的最终数据集”发布，目前仍缺 ProMiSE 编排来源的明确再分发依据、项目自有代码/标注的许可选择，以及混合结构域注释中部分来源的权利确认。** 技术复算和数据准入由并行审查单独完成，不能用许可审查代替。此处的阻断项按发布行为区分，不阻断本地数据清理、独立复算或正常科研使用。

## 已核实的来源

| 来源 | 实际版本及证据 | 打包结论 |
|---|---|---|
| PDB原始结构 | 冻结CIF逐文件SHA256；wwPDB明确PDB archive data为CC0 1.0 | 可随复现包提供原始CIF及本项目坐标处理结果；保留PDB ID、原始论文和下载时间。[wwPDB政策](https://www.wwpdb.org/about/usage-policies) |
| CryptoBench数据 | OSF节点`pz4a9`关联MIT，持有人Vít Škrhák、2024；`dataset.json`版本1，SHA256 `79519369a1d32b63efd86b907013cacb5e02a68e4d711cdde20a23cdfe16ba7c`与本地一致 | 保留MIT通知及数据集引用；不能把自己的新几何标签写成作者官方标签。[OSF项目元数据](https://api.osf.io/v2/nodes/pz4a9/)、[项目许可证](https://api.osf.io/v2/licenses/563c1cf88c5e4a3877f9e972/) |
| CryptoBench代码 | GitHub MIT；本次观察代码提交`9a3432f479325ca3c9fdc3b8612715ab5b6edecc`，LICENSE blob `9c82a636423f26f7f013351838ac4ef3c6f3e18c` | 实际捆绑代码时保留原MIT通知；无需为了数据复现附带全部上游训练代码。[作者仓库](https://github.com/skrhakv/CryptoBench) |
| ProMiSE清单与代码 | 使用提交`bfcaac9f63aa58975f9a55b5502d9ffcf4669a2e`；完整递归tree无LICENSE/COPYING/NOTICE，repo.license=null，README与pyproject无显式授权 | 未找到适用许可证，不等于已经禁止，也不等于开放授权。公开包先不夹原CSV/上游代码；继承其配对编排的派生集合仍须保留未决状态，不能通过删除文件名或来源名视为消除问题。[固定提交](https://github.com/seoklab/promise-bench/tree/bfcaac9f63aa58975f9a55b5502d9ffcf4669a2e) |
| CATH注释 | 本地用`v4_3_0`，官方文档声明CC-BY-4.0 | 可保留来源、版本、许可链接并说明提取/变换；不能移除署名。[CATH](https://www.cathdb.info/wiki/doku/?id=start) |
| Pfam/InterPro数据 | 作者团队公告下载数据CC0；软件InterProScan另有Apache许可 | 对数据保留版本和来源；不把数据许可套到软件。[官方团队许可公告](https://proteinswebteam.github.io/interpro-blog/2023/03/15/InterPro-93.0-new-features-and-updates/) |
| SCOPe/SCOP2/ECOD注释 | 本地观察SCOPe2.08-stable、SCOP2B2022-06-29、ECODv295.2；本轮未取得明确覆盖这些缓存的再分发许可 | 内部复现可以保存；公共包不要把完整混合缓存一律标为CC0。以来源URL、版本、SHA256提供恢复线索，分来源补齐权利判断。[RCSB政策](https://www.rcsb.org/pages/policies) |

RCSB明确：API的外部集成数据需遵循原提供方限制。PDB结构文件的CC0不自动覆盖CATH/SCOP/ECOD数据库编排、网页文章和插图。这里采用保守的包范围判断，没有声称仅凭某种文件格式就能解决数据库编排权利问题。GitHub也明确，仓库可公开浏览与存在再分发许可证是两件事。[RCSB API条款](https://www.rcsb.org/pages/policies)、[GitHub许可说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

许可证原文已保存：

- [CryptoBench数据MIT通知](../../review/publication_candidate_20261025/release_audit/CryptoBench_DATA_LICENSE_MIT.txt)：根据OSF许可证模板及项目明确的持有人/年份生成，不增加新权利。
- [CryptoBench代码MIT通知](../../review/publication_candidate_20261025/release_audit/CryptoBench_CODE_LICENSE_MIT.txt)：GitHub LICENSE原文。
- [获取记录及哈希](../../review/publication_candidate_20261025/release_audit/source_fetch_manifest.json)：每个成功源有URL、抓取时间、SHA256；失败记录保留。wwPDB直接Python抓取证书校验失败，但其页面通过web工具读取并由成功缓存的RCSB官方政策交叉确认，未绕过TLS校验。

## 公共包与内部包应分别包含什么

| 文件类别 | 内部独立复现包 | 准备公开时的处理 |
|---|---|---|
| 冻结原始CIF、可逆映射、独立几何真值、隔离原因 | 包含 | PDB数据可发；派生标注须标出作者批准的许可证及上游来源 |
| 自有代码、测试、参数、完整依赖列表 | 包含 | 课题权利持有人选择许可证后再承诺开放复用；软件依赖不需全部捆绑二进制 |
| CryptoBench源清单 | 可包含 | 保留数据MIT通知和原论文引用 |
| ProMiSE原表、来源代码、继承配对编排 | 为本地复算保留 | 权利未闭合前不把它们作为已授权开放资产分发；可先准备引用、哈希和恢复脚本 |
| CATH/Pfam及混合结构域缓存 | 为核对划分保留 | 分来源声明许可；不将整份RCSB响应重新标CC0 |
| 论文全文 | 不必包含 | 仅保留引用/事实依据即可；4篇已有JATS均注明CC-BY，确需再分发时逐篇保留署名与许可。没有开放许可的全文不可因“可下载”直接加入包 |
| 模型权重、已安装runtime、下载大缓存 | 标签复现不需要 | 不加入本次标签发布包；后续每个模型单独核对许可和基础模型条款 |
| API凭据、主机登录信息、非公开身份信息 | 排除 | 排除；实际测试答案与模型可见输入分目录，防止评测时泄露 |
| 历史正式测试标签 | 内部包保留冻结与权限标记 | 先确定论文评测及长期排行榜策略；不因打包自动解除评分限制 |

ProMiSE引用为Ku等，*ProMiSE: Protein Multi-State Evaluation Benchmark in Biological Contexts*，ICML2026/PMLR306:61215–61235。CryptoBench引用为Škrhák等，*CryptoBench: cryptic protein–ligand binding sites dataset and benchmark*，Bioinformatics41(1):btae745，2025；其2024在线日期不应误写成另一篇论文。[ProMiSE会议记录](https://proceedings.mlr.press/v306/ku26a.html)、[CryptoBench作者引用](https://github.com/skrhakv/CryptoBench)

## 科学声明与数据卡

本轮只读盘点的历史主体共有**246对、246个精确序列组、2,540题**：原先导30对/327题，扩展216对/2,213题；其中ProMiSE来源53对、CryptoBench来源193对。精确序列组不是生物学独立家族。旧划分的208个序列/Pfam连通组被分成development68对、train23对、test_candidate155对；后续结构域审查对155个测试候选中147个提出跨集合传递连接风险，1个注释不足，余7个仅表示未检出该风险，不能自动写成已批准正式测试。以上是历史盘点，新候选版最终准入数应引用新审查输出。[机器统计与数据卡字段](../../review/publication_candidate_20261025/release_audit/dataset_card_evidence.json)

第2周已有独立几何验证覆盖30对接触、7道PotF门控及1个界面对，不能将其完成度套给所有216对扩展记录。门控单家族、界面单构象对、综合口袋合格标签0，是限制论文主张的条件；它们不使一个明确限定于接触与位点距离的研究天然不可发表。原方案本身允许在样本不足时将界面放入小规模验证。口袋隔离完成也不能改写为口袋开闭评测完成。

用户明确要求由AI进行专家式审查，因此方法应写“AI辅助逐对审查 + 确定性与独立实现核验”，目前人类签署数为0；不能写“经人类结构生物学专家批准”。没有统一规则要求每个几何benchmark必须有人类逐题签名。但原计划中未实现的人审抽查应在方案偏离与限制中说明，证据不够的位点/生物学解释继续隔离。

数据卡至少保存：版本/哈希、来源与权利、序列及化学一致性、原子对应与缺失处理、各任务定义/阈值、清晰与隔离集合、每个蛋白/家族的有效样本量、独立实现和软件版本、AI审查来源、模型可见字段与真值边界、数据暴露历史、划分关系图、可复算命令、维护/修订方式。论文写作应让声明与证据覆盖一致，给出准确重现路径和适当统计误差；这些可参考会议官方检查表，但检查表不是论文录用保证。[NeurIPS官方检查表](https://neurips.cc/public/guides/PaperChecklist)

## 作者需要作出的具体许可决定

1. 确认课题自有代码与新标注/编排的权利持有人，不能从本机用户名或聊天对象推定作者名单。
2. 为自有代码选择具体许可证；若选MIT或Apache-2.0，逐项确认其适用范围，不能一份根许可证覆盖所有上游资产。
3. 为新标注及数据编排选择具体数据许可证，并在第三方通知中保留CryptoBench/CATH等来源。许可证选择由有权者决定，本轮没有代选。
4. 确认ProMiSE已有其他公开许可或获得书面许可。请求应明确原三张清单、派生配对及重新计算标签的使用方式，不笼统问“能否使用数据”。
5. 若要公开完整SCOPe/SCOP2/ECOD缓存，确认对应版本条款；否则准备不含这些缓存的公共包及可追溯恢复说明。
6. 指定最终发布版本、维护者、引用作者和公开目的地。不得为满足“最终发布”而生成虚假的DOI、作者、已获许可或人类签名。

可供作者自行修改并发送的权限核实稿见 [permission_request_drafts.md](../../review/publication_candidate_20261025/release_audit/permission_request_drafts.md)。本轮没有发送邮件、GitHub issue或任何外部消息。
