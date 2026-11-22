# 原生多链 LLM：接口适用性审计

**2026-11-16 更新：EvoLlama 新增 36/36 匹配对照和 68/68 两家族问答，均已生成、取回、校验和评分。** 原生面板由血红蛋白一家族增至血红蛋白、CRABP、Fab 三家族。逐题序列、原生重编号／匿名化对照已补跑；血红蛋白和 CRABP 四条件完整正确各 0/9，Fab 各 0/8，全部新增输出未通过严格 JSON。新实验输入资格与执行完成，能力要求仍未通过。[最新分项结果](../md_reaudit_20261114/NATIVE_CONTROLS_BLIND_POCKET_RESULTS_20261116.md) · [新输入／几何审计](../../review/native_supplement_20261115/audit/summary.json)

**旧批保留：** 11 月 15 日首批血红蛋白 72/72 已执行评分，17/17 固定权重校验通过；四链／574 残基、两态差异、SE(3)、无截断审计通过。八条件完整正确均 0/9，45 条达输出上限；旧序列控制的九次输入重复且缺逐题查询，仍保留为设计缺陷。新批各题提示和实际输入嵌入不同，单独报告，不替换旧回答。[旧批结果与证据](../md_reaudit_20261114/POCKET_NATIVE_RESULTS_20261115.md) · [旧输入重复审计](../../review/experiments_20261115/audit_complete/input_diversity_audit.json)

下文为 11 月 14 日其他候选接口的历史检查，零输出计数仅描述相应候选及当时状态。

**截至 2026-11-14，未取得满足完整复合物输入契约的原生多链 LLM 回答。** 下表是已执行的接口检查和已核实的源码限制，不是问答准确率，也不证明不存在其他可用模型。

原方案第 274、276 行要求：没有可靠多链表示的单体编码器不强行参加界面轨；先用官方接口测试，新增适配器或任务训练必须单列。这里要求完整装配在共享三维坐标系中编码、链边界和查询对应关系保留、公开权重与官方生成路径可追溯。将逐链答案拼接、把链连接成一条序列，或只取链 A，均不完成这项实验。

| 模型／路径 | 实际核查 | 观察到的限制 | 本次 LLM 生成 |
|---|---|---|---:|
| Prot2Chat 官方预处理 | 原始函数 AST，输入 6 个完整装配；单链对照通过 | 6/6 在推理前被 `single protein only` 拒绝；结构适配器还有限长问题 | 0 |
| ProtTeX 默认 ProToken 流程 | 原始解析函数 AST，6 个完整装配；单链对照通过 | 6/6 拒绝多链输入 | 0 |
| STELLA 的 ESM3 原始 PDB 路径 | 对 6 个完整装配实际调用官方 `ESMProtein.from_pdb` | 默认只取第一条链，遗漏其他链 | 0 |
| ProteinGPT 仓库附带的 ESM-IF 工具 | 对 6 个完整装配执行 `load_coords(path,None)` | 返回拼接坐标／序列，没有链 ID 或断链行；公开演示读取 `.pt` 缓存，尚未核实其完整复合物特征生成路径 | 0 |
| ProteinGPT 作者链接的 AI-BIO Space | 额外对同 6 个完整装配运行演示编码示例指定的 `load_coords(path,'A')`；不执行神经编码器或采样 | 六次均仅返回 A 链；演示应用要求 `.pt` 特征，未发现完整装配的已验证生成路径 | 0 |
| Evolla 官方 TSV 生成流程 | 固定版本源码 AST 审查；另对 6 个装配实际运行其 B-factor 辅助函数 | TSV 生成器明确选 `result['A']`；辅助函数也只读链 A。未执行 Foldseek 或全模型 | 0 |

原四条路径合计 **24 次完整复合物解析／加载函数调用**，作者链接的 ProteinGPT Space 路径再增加 **6 次**同输入的链 A 加载检查。Evolla 的 6 次只是 B-factor 辅助函数调用，不能再当成完整模型或完整预处理调用。上述模型没有合格原生问答输出，因此准确率是 **未测／不适用**，不是 0/24、0/30 或 0/36。

六个输入为胰岛素、血红蛋白、ATCase 各两态完整装配。STELLA 的实际 ESM3 路径中，胰岛素两态分别遗漏 21、19 个已观测残基，血红蛋白各遗漏 433 个，ATCase 各遗漏 2,590 个。ATCase 原生装配化学序列共 2,778 个残基，其中 2,736 个在此输入文件中有已观测记录；二者不可混用。

## 版本与复现证据

- [Prot2Chat 官方实际解析审计](../../review/remaining_tasks_20261113/native_qa_applicability/audit.json)；[作者仓库](https://github.com/wangzc1233/Prot2Chat)。
- [另外三条实际输入路径审计](../../review/remaining_tasks_20261113/native_llm_input_audit/audit.json)，使用 [ProteinGPT](https://github.com/OviaLabs/ProteinGPT) `aa9eb6816ce86b944fd33cb61d99060fb5112237`、[STELLA](https://github.com/ocx-lab/STELLA) `067f4320a7f39120d9d91af8ccb989cb5cc40489` 和 [ProtTeX](https://github.com/mzc2113391/ProtTeX) `6eeda201f5ba0856547f475065b26063b2912923`。
- STELLA 声明 ESM 3.0.0；本机实际依赖为 3.1.6。另下载官方 3.0.0 wheel 核验：`ESMProtein.from_pdb` 的 AST 相同，`ProteinChain.from_pdb` 的可执行 AST 相同、仅文档字符串不同。[依赖版本审计](../../review/remaining_tasks_20261113/native_llm_input_audit/esm_dependency_audit.json)。未将依赖版本差异隐去。
- [Evolla 审计](../../review/remaining_tasks_20261114/evolla_input_audit.json)，[官方输入生成脚本](https://github.com/westlake-repl/Evolla/blob/63a22eb9d1cddbb92b67d7c162e594ddff482873/scripts/get_input_files.py)。Evolla 有公开权重；限制在本次核验的输入路径，不表述为权重不可得。

进一步核验了 [ProteinGPT 作者主页](https://yijia-xiao.com/)对 [AI-BIO Space](https://huggingface.co/spaces/AI-BIO/ProteinGPT-Llama3) 的直接链接。固定演示修订 `236b7d594d60729f1a8349a2088f3d83d92a5429`，其配置所指 checkpoint 确实列在仓库；本次没有下载或加载该权重。`utils.py` 的结构编码示例明确调用 `load_coords(...,'A')`，`app.py` 则只接收已有 `.pt` 特征。六次实际加载均只保留 A 链，因此此前“公开演示来源未核实”的问题已进一步解决，但完整多链输入契约仍未成立。[源码、权重清单与六次实际加载证据](../../review/remaining_tasks_20261114/proteingpt_space_audit.json)。

STELLA 的其他编码器路径不能由 ESM3 检查结果概括。额外源码核查发现 SaProt 原始文件入口明确选链 A；Prot2Text 有图编码分支，序列分支明确截至 1,021 token，但其完整复合物图和匹配的 STELLA 语言模型权重尚未完成验证，不能直接断言所有短复合物均不适用。这是静态核查，新增解析、编码器前向和 LLM 生成次数均为零。[固定源码证据](../../review/remaining_tasks_20261114/stella_other_paths_audit.json)。[官方 OPI-Struc 数据卡](https://huggingface.co/datasets/BAAI/OPI-Struc)提供注释并要求本地生成结构特征，不是本基准的现成同题回答。LLaPA 的多序列／PPI 输入和 ProteinMPNN 的逆折叠接口也不自动构成共享三维装配的自然语言问答。

补充文献核查未增加任何实跑计数：[Huo 等的 ProteinChat 论文](https://grotjahnlab.org/static/pdf/2024/Huo_ProteinChat_ResearchSquarePreprint_2024.pdf)描述序列编码器与自然语言问答，不能用来证明联合三维输入能力；[ProtChatGPT v2](https://arxiv.org/html/2402.09649v2)描述结构编码和适配器，并表示将公开代码与模型，但本次尚未取得与之匹配且可验证完整装配的公开生成路径。两者没有执行本基准的问答，不归入前面的 24 次接口实跑。

## 与已完成实验的关系

ProteinMPNN 冻结原生多链编码器＋旧开发集读出头已有三个家族的 E5 结果；Qwen 显式坐标文本问答已有完成批次，ATCase 扩展 80 条也已取回评分。这些结果保留各自名称和范围，不替代原生多链 LLM。

血红蛋白 EvoLlama 旧 72 条保留原样；新 36 条与 CRABP／Fab 68 条已补齐三家族逐题序列及原生重编号／匿名化的执行证据。现可确认三家族输入适用与实际 LLM 生成，不能据此宣称回答能力达标、代表广泛家族泛化或定位编码损失。新两家族尚未扩展交换／SE(3) 问答条件；更广泛家族覆盖和严格口袋盲测仍缺。新增接入或训练必须另列方法、数据与预算，不替换冻结结果。
