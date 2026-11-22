# 补缺批次复现说明

以下命令在项目根目录执行。本机解释器为 `.encoder_venv/Scripts/python.exe`，已安装 Gemmi、Biopython、Biotite、NumPy、SciPy、PyTorch、tokenizers。集群语言模型环境、版本及修订以归档 `runtime.json` 和模型 `base.lock.json` 为准。固定模型权重无需重新训练获取。

## 几何与原生表示

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.atcase_literature_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.atcase_native_probe_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.native_qa_applicability_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.atcase_neighbor_audit_20261113
```

ATCase 原生表示始终读取旧开发集固定头。复现时若重新执行编码，属于新的运行成本；已有失败尝试记录仍保留。SE(3) 表示差异超过容差须报告，不通过修改官方模型、放宽容差或删除样本消除失败。

口袋批次按冻结候选范围分批，顺序执行。新检出先运行 `python -m evaluation.frozen_sources --output evaluation` 恢复历史源码。已有缓存须与来源哈希一致。

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.pocket_extension_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.multiligand_pockets_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.pocket_atom_audit_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.cryptobench_pocket_extension_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.cryptobench_remaining_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.cryptobench_alternates_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.pocket_sequence_matched_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.pocket_sequence_next48_20261114
.\.encoder_venv\Scripts\python.exe -B -m evaluation.pocket_sequence_remainder_20261114
.\.encoder_venv\Scripts\python.exe -B -m evaluation.strict_pocket_audit_20261114
.\.encoder_venv\Scripts\python.exe -B -m evaluation.pocket_qa_packet_20261114
.\.encoder_venv\Scripts\python.exe -B -m evaluation.pocket_qa_input_audit_20261114
.\.encoder_venv\Scripts\python.exe -B -m evaluation.test_pocket_qa_scoring_20261114
```

`cryptobench_remaining_20261113` 包括 307 个剩余候选及 7 个原长度排除项，不把复查计为新独立样本。候选程序可从完整写出的候选行之后继续，次序必须与冻结清单相同。新增的替代配对、精确序列配对首批、后续批、最后剩余配对分别冻结为 1,951、827、838、10,909 对；新增采样键数仍为零。最后一批严格重现前两批的哈希顺序，选择每键第 65 对起的全部剩余候选；是否执行完成以该批 `summary.json` 为准。独立口袋审计使用 Bio.PDB 解析、KD-tree 距离网格和从所有外表面传播的连通性；输入审计再从实际模型提示重建全部原子和装配。

剩余配对顺序运行停止前最终写出 3,560 对，保存快照后由 `evaluation.pocket_remainder_parallel_20261114` 用四个 CPU 进程接续余下 7,349 对。该入口直接提取原冻结程序逐对判定的 AST，保留原哈希顺序、几何函数和每对相同的 Monte Carlo 点，仅将共享 CCD 缓存访问加锁，并原子写出检查点。运行前冻结独立执行修订，20 对重复验证与原结果完全相同；验证重复不增加候选数。完成状态及该执行修订哈希写入最终 `summary.json`，原顺序入口和既有快照不删除。

另外三条公开模型输入路径与 Evolla 审计：

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.native_llm_input_audit_20261113
.\.encoder_venv\Scripts\python.exe -B -m evaluation.evolla_input_audit_20261114
.\.encoder_venv\Scripts\python.exe -B -m evaluation.proteingpt_space_audit_20261114
.\.encoder_venv\Scripts\python.exe -B -m evaluation.stella_other_paths_audit_20261114
```

这些命令仅测试或核验指定预处理路径，不生成原生 LLM 回答。已固定的公开源代码与依赖版本证据见 [NATIVE_LLM_AUDIT](NATIVE_LLM_AUDIT.md)。

## 评分器和执行检查

```powershell
.\.encoder_venv\Scripts\python.exe -B -m unittest tests.test_e6_continuation_20261113 tests.test_supplementary_scoring_20261113 tests.test_control_consistency_20261113 -v
.\.encoder_venv\Scripts\python.exe -B -m unittest tests.test_e6_queue_guard_20261114 -v
```

测试字符串是评分真值样例，不是模型生成。E6 检查确认续跑与原训练循环 AST 相同、权重恢复内容一致、篡改文件被拒绝。

## 集群输入包

| 包 | 请求／训练范围 | SHA-256 |
|---|---|---|
| `deliverables/e6_four_arms_20261111.zip` | 四组新训练及固定评测 | `0f7e2f5d7c64bcfccc0ec4cea8803dc69c9054fad428f5e3b9dbb4932b5cab3a` |
| `deliverables/remaining_qa_20261111.zip` | 664 个补充问答请求 | `830db1628a9cca371ba2ddcb9ff242f6675f2e820ae4aadc51e99269184446f8` |
| `deliverables/atcase_qa_20261113.zip` | 新 ATCase 的 80 个请求 | `b5e91a47cfb174da371d03e9899e4196c25128042b8773114f5de87bfdead848` |
| `deliverables/continue_and_atcase_20261113.zip` | ATCase 包及备用续跑程序 | `ccd9cfb248f75d64c4756dc58e90e7f5c8da102a0e4e6a99f6c7b7baf0c91521` |
| `deliverables/pocket_qa_20261114.zip` | 3 对／2 家族 × 6 条件，18 个请求 | `30b2f9d6c4c73abd32c921d61ba6ea3116ea3d5c145d29d25e128b70282fd5ff` |
| `deliverables/pocket_qa_chunked_20261114.zip` | 同一 18 请求的分块预填充重跑，无答案 | `e3d7dffd1e246e4291f9d29ab47d8c8ade67e666c59e1be756f899691b4b17e8` |
| `deliverables/pocket_qa_chunked_v2_20261114.zip` | 允许处理器已有的全零文本模态标记，其余不变 | `2db6fae6150e69d6431cbf59997c8bde5fa14513004369fad85e77267149d056` |

评测真值只在本地 `experiments/*/targets_private.jsonl` 或 `evaluation_targets_private.jsonl`；不在提交的推理包中。勿因文件已上传就记为已提交。以 `submission.json`、调度器状态、运行环境和输出归档共同确认。

原作业仍运行时不得重复提交或并发改写结果。备用续跑入口核验原数组已退出，已完成组直接退出；已有最终权重先核验并加载，未完成训练种子保留旧目录并从原种子重新训练，另记废弃更新成本。当前账号提交数受限时保留原作业，待名额释放后提交。

## 结果取回与评分

远端 `monitor_remaining_20261113.py --bundle` 从各作业的原子归档读取结果，产生外层 ZIP 及独立 SHA-256。取回后先比较字节数与远端校验和，再核验内部各归档的回执。仅可解压白名单成员。

E6 `e6_receipts.json` 是四项列表，每项含 `arm`、本地 `archive` 路径及 `sha256`。运行：

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.score_e6_20261113 <e6_receipts.json> --output <新输出目录>
.\.encoder_venv\Scripts\python.exe -B -m evaluation.score_remaining_qa_20261113 <问答结果.zip> --sha256 <远端回执哈希> --output <新输出目录>
```

ATCase 结果使用同一问答评分器，额外指定 `--experiment experiments/atcase_qa_20261113`。只有分析中途快照才加 `--allow-partial`；该标志不使实验变为完成，缺失输出仍保留分母，不能把临时比较写入最终主结论。

次要 E3 分析读取评分器的完整逐题文件：

```powershell
.\.encoder_venv\Scripts\python.exe -B -m evaluation.control_consistency_20261113 <per_request.jsonl> --output <新一致性输出目录>
.\.encoder_venv\Scripts\python.exe -B -m evaluation.e6_final_tables_20261113 <E6评分目录> --output <新三种子汇总目录>
```

不得把对照一致率替代正确率，或把原生编码器读出、文本坐标问答与原生结构语言模型合并成一种方法。原 11 月 10 日复现包及论文快照保留，不以新文件覆盖其历史结果。

E6 最终汇总入口拒绝不完整运行。它保留每个种子的成绩，并给出三个预定种子的均值、描述性标准差及按原保守组重采样的配对差值区间；该区间条件于这三个固定种子，不把它解释为覆盖全部可能训练随机性的区间。优化步数、真实前向数、监督 token 和实测训练时间分别列出。

新增 `cluster/monitor_remaining_20261114.py --bundle` 同时归档 E6、原 664 问答、ATCase 80 问答和口袋三分片。经浏览器接收后，运行 `evaluation.receive_extended_snapshot_20261114 <ZIP> --sha256 <远端哈希> --output <新目录>`，逐个核验内部字节数及哈希再评分。口袋独立评分入口为 `evaluation.score_pocket_qa_20261114`；回执列表每项含 `shard`、`archive`、`sha256`。无完成记录时即使已有回答也仍为 partial。

`cluster/submit_e6_single_20261114.py` 只是调度范围缩小的入口：必须确认另三组已完成才允许排队单态组，仍执行原哈希锁定的续跑程序、原科学协议，并依赖原数组全部退出。它不修改模型、损失或训练种子；已完成则不重复运行。

口袋首跑三片均在生成第一条答案前因内存不足退出。重跑协议单独位于 `experiments/pocket_qa_chunked_20261114/amendment.json`；原 `packet.lock.json` 不改写。构建入口 `evaluation.build_pocket_chunked_20261114` 复制已锁定请求，并生成新的运行程序及独立包；禁止更新几何真值或提示来配合输出。每片只有通过整段／分块前缀计算一致性检查后才允许进入正式请求。正式生成始终输入完整提示。

`cluster/monitor_pocket_chunked_20261114.py --bundle` 归档三个重跑分片、运行校验和调度状态。用 `evaluation.receive_pocket_chunked_20261114 <ZIP> --sha256 <远端SHA> --output <新目录>` 核验外层、分片、原请求哈希、新运行程序及一致性检查回执，再评分。评分逻辑与原包一致；`--allow-partial` 仅用于中途审计，不能让缺失答案从分母消失。

第一版分块重跑在输入字段检查处停止，因此另用 `evaluation.build_pocket_chunked_v2_20261114` 生成第二版，并保留旧包。第二版运行目录、调度回执和结果均独立；新增字段仅允许已返回的全零 `mm_token_type_ids`，正式输入字段不删除。其监控入口为 `cluster/monitor_pocket_chunked_v2_20261114.py`。新检出可先用 `python -m cluster.frozen_cpu_runners --output cluster` 按原哈希恢复该入口。

统一归档入口 `cluster/monitor_all_20261114.py --bundle` 调用三个只读监控器，分别封装 E6／补充问答／原口袋失败、分块第一版、分块第二版，避免混合不同尝试的答案。使用 `evaluation.receive_all_snapshot_20261114 <ZIP> --sha256 <远端SHA> --output <新目录>` 对各层白名单及哈希逐一检查后评分。程序的 `allow_partial` 仅容许保留中途／失败证据，最终完成仍由各评分器的 `complete` 字段确定。

2026-11-14 的 CPU 节点迁移不改科学运行程序。口袋预先指定采用新目录的整个第 0 分片，保留原第 1、2 分片；原慢节点的第 0 分片单独归档，不能挑选其中更好的回答。`monitor_pocket_migrated_20261114.py` 保存选择规则、旧尝试和两次分配成本。E6 保留全部已核验回答，加载原最终适配器继续缺项；历史提交回执不覆盖，失败启动同样记账。

调度器会从实时队列清除已结束作业。`e6_queue_guard_20261114.py` 仅处理指定旧作业查询的 `Invalid job id`：同时确认用户当前队列无该数组、历史账本中四个原分片均已终止，才返回空队列。其他连接故障或账本缺项一律报错。它执行原 SHA-256 锁定的续跑程序，运行回执记录包装器哈希和调度证据；5 项拒绝／放行测试及原训练循环、权重恢复检查通过。

## 最终接收、汇总与打包

已完成的远端归档为 `review/cluster_execution_20261113/received_all_0313.zip`，2,691,421 字节，SHA-256 为 `08afd750deb352ccf309de15180a8ac9649c22feab461bee316468b972106411`。示例使用新接收目录，以免覆盖既有证据：

```powershell
.\.encoder_venv\Scripts\python.exe -m evaluation.receive_all_snapshot_20261114 review/cluster_execution_20261113/received_all_0313.zip --sha256 08afd750deb352ccf309de15180a8ac9649c22feab461bee316468b972106411 --output review/reproduction_new_snapshot
.\.encoder_venv\Scripts\python.exe -m evaluation.finalize_remaining_20261114 review/reproduction_new_snapshot
```

最终汇总入口要求 E6 768 更新／2,912 回答以及口袋 18 回答均完整，输出全种子统计、E3 一致性、原始格式分类、调度账本及旧新节点重复回答比较。它不使原生多链 LLM 缺项变成完成。3 条被排除的旧节点回答有独立归档和回执，不混入选定的 18 条口袋评测。

绘图脚本 `evaluation/plot_e6_final_20261114.py <e6_final/summary.json> --output <图目录>` 输出 PNG／PDF／SVG 和对应数值；需安装 Matplotlib。本机使用现有系统 Python 的 Matplotlib，不修改编码器环境。

补充包入口为 `evaluation.package_remaining_20261114 <完整快照目录> <取回的原始ZIP> --output <新补充ZIP>`。它逐项验证源归档与包内文件哈希，包含原始回答、失败尝试、代码、冻结请求、独立审计、图和原 MD；模型权重、大批排除结构及部分更早历史文件需使用原工作区／11 月 10 日包或按来源重新获取。`STATUS.json` 明确保留原生多链 LLM 未完成。
