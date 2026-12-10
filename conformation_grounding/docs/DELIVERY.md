# 2026年12月10日交付索引

本版按[2026年10月6日原方案](reference/同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md)整理。原方案SHA-256为`e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d`，与本次提供的文件一致。人工数据核验按项目修订改为AI审核。

阅读结果从[实验报告](PROGRESS_REPORT.md)开始，逐项完成情况见[原方案对照](PLAN_COMPLETION.md)。主分析包含223个接触构象对、2,006道配对题；归档22,633条已核验模型回答和28个探针。口袋和界面按实际独立家族数单列。

## 下载与目录

[GitHub版本目录](https://github.com/yxl768/proteinbenchmark/tree/v2026.12.10) · [代码、答卷与派生数据ZIP](https://github.com/yxl768/proteinbenchmark/archive/refs/tags/v2026.12.10.zip) · [438份接触原始mmCIF](https://github.com/yxl768/proteinbenchmark/releases/download/v2026.12.03/proteinbenchmark_contact_mmcif_20261203.zip)

版本ZIP包含下列十一类目录。438份接触原始结构另从上述Release下载；其余扩展来源压缩包随版本ZIP提供。机器可读入口、原始结构包大小与SHA见[交付记录](../data_manifest/delivery_20261210.json)，逐文件大小与SHA见[MANIFEST](../data_manifest/MANIFEST.json)。

| 原方案目录 | 本版入口与交付内容 |
|---|---|
| data_manifest | [来源、版本与排除日志](../data_manifest/source_inventory.json)、[精确序列组](../data_manifest/exact_sequence_groups.jsonl)、[准入索引](../data_manifest/selection/paper_core_v2_20261026/admission_index.jsonl)、[实验注册表](../data_manifest/dataset_registry.json) |
| splits | [接触开发／测试](../splits/contact_members.json)、[E6训练／验证／测试](../splits/e6_train_dev_test.jsonl)；[最新联合家族复核](DATA_AUDIT.md)、[探针隔离结果](PROBE_FAMILY_AUDIT.md) |
| structures | [原始文件索引](../structures/raw_index.json)、[接触标准化坐标](../structures/contact_normalized_ca.jsonl)、[界面原子坐标](../structures/bsa_normalized_atoms.jsonl)、[扩展原始结构](../data_manifest/completion_sources_20261210.zip) |
| mapping | [规范编号至原始编号](../mapping/contact_states.json)、[原始编号至规范编号](../mapping/contact_reverse_lookup.jsonl) |
| labels_private | [评测器真值](../labels_private)、[独立几何复算记录](../labels_private/evidence) |
| questions | [无答案问题](../questions)，与标签按请求标识及输入哈希关联 |
| baselines | [模型适配和推理入口](../baselines)、[冻结请求包](../baselines/packets)；用法见[模型接入说明](MODEL_ADAPTERS.md) |
| evaluation | [全量复算](../evaluation/reproduce.py)、[公开结论核验](../evaluation/verify_claims.py)、[交付打包](../evaluation/package_delivery.py) |
| configs | [阈值、模型版本、精度、预算与种子](../configs)、[复算依赖](../configs/requirements-replay.txt) |
| results | [原始回答](../results/responses)、[原生归档](../results/archives)、[来源证据包](../results/evidence)、[评分主表](../results/results.csv)、[新增S答卷](../results/sequence_controls_records.jsonl) |
| docs | [数据卡](DATA_CARD.md)、[模型接入](MODEL_ADAPTERS.md)、[重现说明](REPRODUCE.md)、[主稿](MANUSCRIPT.md)、[补充材料](SUPPLEMENT.md) |

`labels_private`沿用评测器侧目录名。本次论文评测公开归档真值和评分程序；之后的训练与测试版本需重新划分。

## 结果查询与复算

原注册表及`results.csv`覆盖22,579条回答；新增27B CPU序列对照54条由[独立来源索引](../data_manifest/sequence_controls_20261210.json)及[结果](../results/sequence_controls_results.json)登记。两部分合计22,633条，[回答状态表](ANSWER_DISPOSITION.md)覆盖全部30个数据集。接触主表按132个原分组汇总，最新联合家族图的隔离敏感性结果另列于数据审核和探针复核页。

在`conformation_grounding`目录运行：

```sh
python -m pip install -r configs/requirements-replay.txt
python evaluation/reproduce.py --verify-only
python evaluation/reproduce.py --output ../reproduced
python evaluation/verify_claims.py --results ../reproduced --output ../reproduced/claims_verification.json
python -m unittest discover -s evaluation -p 'test_*.py'
```

从438份原始结构复算及重新推理的命令见[重现实验说明](REPRODUCE.md)。打包程序验证文件清单、保留目录结构，并在仓库外生成ZIP与SHA-256文件：

```sh
python evaluation/package_delivery.py --output ../../proteinbenchmark-v2026.12.10.zip
```

本版核对747个文件SHA；40项程序测试及601项公开结论核验通过。ZIP的751个成员逐字节读回通过，干净解压后完成全量答卷与探针复算。438份接触原始mmCIF的Gemmi／Biopython坐标一致，223对序列和4,012个单态标签全部通过。[复算记录](../results/verification.json) · [结论核验](../results/claims_verification.json)。

## 已完成范围与待收尾项

E1–E4已形成接触与位点几何主结果、输入消融、必要对照及工具比较；E5–E6提供表示与训练扩展。V轨、天然区域外变化、E3量化成绩、共同题集、拒答覆盖、连续误差和历史权重来源已入包。

同配置S补测计划480条，已收回并核验54条；截至12月10日18:00的调度记录，其余426条仍在等待GPU。后续按[导入规则](SEQUENCE_CONTROLS_IMPORT.md)收回完整配置后更新结果。部分历史作业的资源记录和货币账单仍缺失，成本表保留已取得的token、耗时和覆盖数。

严格口袋累计两个独立案例，本轮四批筛查未新增合格家族；界面作为小规模外部验证。93／39／171家族属于追加精度规划，详见[独立家族与区间设计](INDEPENDENT_FAMILIES.md)。
