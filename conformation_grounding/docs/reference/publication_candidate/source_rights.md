# 数据来源与许可记录

本记录对应2026年10月25日候选数据的许可审查。ProMiSE清单、部分结构域注释的再分发依据和项目自有代码／标注的许可证尚需确认。

[审查结果](../../../data_manifest/release_gate.json) · [来源登记](../../../data_manifest/source_rights_register.json)

## 已核实的来源

| 来源 | 实际版本及证据 | 打包结论 |
|---|---|---|
| PDB原始结构 | 冻结CIF逐文件SHA256。wwPDB明确PDB archive data为CC0 1.0 | 可随复现包提供原始CIF及本项目坐标处理结果。保留PDB ID、原始论文和下载时间。[wwPDB政策](https://www.wwpdb.org/about/usage-policies) |
| CryptoBench数据 | OSF节点`pz4a9`关联MIT，持有人Vít Škrhák、2024。`dataset.json`版本1，SHA256 `79519369a1d32b63efd86b907013cacb5e02a68e4d711cdde20a23cdfe16ba7c`与本地一致 | 保留MIT通知和数据集引用，并注明本项目重新计算的几何标签。[OSF项目元数据](https://api.osf.io/v2/nodes/pz4a9/)、[项目许可证](https://api.osf.io/v2/licenses/563c1cf88c5e4a3877f9e972/) |
| CryptoBench代码 | GitHub MIT。本次观察代码提交`9a3432f479325ca3c9fdc3b8612715ab5b6edecc`，LICENSE blob `9c82a636423f26f7f013351838ac4ef3c6f3e18c` | 捆绑来源代码时保留MIT通知。[作者仓库](https://github.com/skrhakv/CryptoBench) |
| ProMiSE清单与代码 | 使用提交`bfcaac9f63aa58975f9a55b5502d9ffcf4669a2e`。完整递归tree无LICENSE/COPYING/NOTICE，repo.license=null，README与pyproject无显式授权 | 公开分发原清单、来源代码及派生配对前，补齐适用的许可依据。[固定提交](https://github.com/seoklab/promise-bench/tree/bfcaac9f63aa58975f9a55b5502d9ffcf4669a2e) |
| CATH注释 | 本地用`v4_3_0`，官方文档声明CC-BY-4.0 | 保留署名、来源、版本、许可链接和提取／变换说明。[CATH](https://www.cathdb.info/wiki/doku/?id=start) |
| Pfam/InterPro数据 | 作者团队公告下载数据CC0。软件InterProScan另有Apache许可 | 数据和软件分别记录版本与许可。[官方团队许可公告](https://proteinswebteam.github.io/interpro-blog/2023/03/15/InterPro-93.0-new-features-and-updates/) |
| SCOPe/SCOP2/ECOD注释 | 本地观察SCOPe2.08-stable、SCOP2B2022-06-29、ECODv295.2。本轮未取得明确覆盖这些缓存的再分发许可 | 按来源URL、版本与SHA-256记录缓存，在公开分发前确认各来源条款。[RCSB政策](https://www.rcsb.org/pages/policies) |


## 来源通知与获取记录

CryptoBench数据和代码的MIT通知随项目保存。来源获取记录保存URL、时间与SHA-256。

[CryptoBench数据MIT通知](../publication_candidate_20261025/release_audit/CryptoBench_DATA_LICENSE_MIT.txt) · [CryptoBench代码MIT通知](../publication_candidate_20261025/release_audit/CryptoBench_CODE_LICENSE_MIT.txt) · [来源获取记录](../../../data_manifest/source_fetch_manifest.json)

## 发布准备

公开分发前，由权利持有人选定自有代码与标注的许可证，确认ProMiSE配对清单及结构域注释的使用条款，并保留各来源通知。原始结构引用、版本、校验和及派生标注来源按文件记录。

2026年10月25日候选数据的序列、划分及数量保存在当次审查记录。当前接触测试集与任务数量见数据卡。

[候选数据审查记录](../../../data_manifest/dataset_card_evidence.json) · [当前数据卡](../../DATA_CARD.md)
