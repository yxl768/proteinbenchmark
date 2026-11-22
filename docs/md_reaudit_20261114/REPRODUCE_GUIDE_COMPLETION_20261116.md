# 分节讲解对应补充实验：复现说明（2026-11-16）

在 `E:/proteinbenchmark` 使用现有 `.encoder_venv`。本次执行新增原生对照 154 条、入口距离原 256 token 批次 72 条、相同 72 条的独立 512 token 补跑，以及 482 个严格口袋候选规格检查。三个模型批次分别验收；补跑不是新增独立题或家族，问答完整性由完成回执与评分程序核验，不由文件夹存在或请求冻结推定。

原研究方案 SHA-256：`e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d`。用户提供的分节讲解原样副本为 [source_guide_20261116.md](source_guide_20261116.md)，SHA-256：`911e0c128bbd886ec09168fa1a44109c9e0899b502568d3b4a244bca99223ed4`。原研究方案、历史结果和科学阈值不改写。

## 接收与评分

浏览器下载经独立远端字节数与 SHA-256、ZIP CRC 和成员唯一性检查后，复制到本轮 `received_complete` 目录。保留原下载文件。此前只含完整原生批、入口距离 8/72 的快照存于 `received_native_complete`；完整原生及完整 256 批次、尚无 512 输出的快照存于 `received_original_complete`，均不能称三个批次全部完成。接收程序 `evaluation.receive_guide_completion_20261116` 的 `--stage complete` 要求三个批次 154+72+72 且全部作业正常退出。

在最终回执存在后运行以下命令。它们只读取归档并评分，不启动模型或提交作业。

```powershell
$taskReceipt = Get-Content -LiteralPath 'review/guide_completion_20261116/received_complete/transfer_receipt.json' -Raw | ConvertFrom-Json
.\.encoder_venv\Scripts\python.exe -m evaluation.score_native_completion_20261116 --archive $taskReceipt.saved_path --sha256 $taskReceipt.remote_sha256
.\.encoder_venv\Scripts\python.exe -m evaluation.score_aperture_distance_20261116 $taskReceipt.saved_path --sha256 $taskReceipt.remote_sha256
.\.encoder_venv\Scripts\python.exe -m evaluation.score_aperture512_20261116 $taskReceipt.saved_path --sha256 $taskReceipt.remote_sha256
.\.encoder_venv\Scripts\python.exe -m evaluation.guide_correction_analysis_20261116
.\.encoder_venv\Scripts\python.exe -m evaluation.answer_budget_audit_20261116
.\.encoder_venv\Scripts\python.exe -m evaluation.report_guide_completion_20261116
.\.encoder_venv\Scripts\python.exe -m evaluation.verify_guide_delivery_20261116
```

三个评分入口分别要求 154/154、72/72、72/72，且对应调度状态均为 `COMPLETED / 0:0`。逐条核验请求 ID、提示摘要、运行器、模型版本、输入长度、完成清单及运行参数。原生还核验三个分片的实际编码审计与所有链的结构块数；入口距离要求各条件有 8 个不同实际 token 输入。512 包装器另要求三个分片各 24 条、原批排序及批次保持不变，并逐条核对新旧实际输入 token 哈希。缺失、重复、错误哈希或未完成作业不能通过验收。

最终交付检查还逐字比较较早快照与最终快照中的 154 条原生回答、72 条原 256 回答，并核对保存于各接收目录 `score_snapshot` 的旧逐题评分。仅更新最终归档来源，不改变原始回答或旧分数。

科学评分器仍为 `evaluation/score_remaining_qa_20261113.py`，SHA-256 `001041fb5bc7af3fea9301b826c5d8dfd498a2b56814148cb3c9456d79afd78e`。原生包装器另拒绝同源界面中的同链见证，并支持单态和缺失 B 的题目模式。154 个标准答案全部通过；添加 JSON 前缀解释及同链见证的反例均被拒绝。入口距离的 72 个标准答案在冻结包预检时全部通过。标准答案检查不是模型回答。

512 包装器只把 `at_token_limit` 的报告阈值设为该批实际的 512；JSON、数值、标签、见证和完整正确评分复用同一冻结函数，容差不变。原始 256 输出不替换、不修补、不挑选择优结果。

不截取片段 JSON，不补写字段，不根据输出重新选提示或题目。数值误差只在实际有限数值上计算，并同时报告有效字段数和原固定分母。交换与 SE(3) 一致性只在联合格式合格回答上定义，同时报告联合正确数；相同的错误文本不计成功。没有置信度字段的批次不虚构 Brier 或 ECE。三个原生家族、六个入口距离组只报告描述性结果，不给可靠家族泛化区间。

`guide_extended_metrics_20261116.py` 另做原 MD 对应的类别平衡准确率、macro-F1、距离差 MAE 和 token/延迟统计。该扩展在原生结果已评分后声明，明确是探索性描述，不伪称事前预注册。类别指标沿用原评分器的 JSON 层判断、无效标签保留固定分母；按真值实际出现的类别平均，同时列出各类别支持数。无效字段类型防护的代码修正在独立 amendment 中记录，原科学评分器和统计口径不变。

## 原生输入与执行

| 项目 | 冻结设置 |
|---|---|
| 输入 | `experiments/native_completion_20261116/`，26 题、154 请求 |
| 科学任务 | CRABP 同源界面 9 题；Fab 异源界面 8 题；血红蛋白异源界面 9 题 |
| 条件 | CRABP/Fab 各 8 条件；血红蛋白仅本次 paired/identical_A 两条件 |
| 原生路径 | 官方 ProteinMPNN/ESM2 → 官方投影层 → EvoLlama 生成，完整联合多链骨架 |
| 模型 | 同一已校验 17 文件、18,843,262,041 字节；无新增训练 |
| 模型清单 SHA-256 | `2bccb36f1bb6ad4f370b78cabfaa88f094e976db0eb3917f835208aade0533b1` |
| 运行 | CPU FP32、batch 1、贪心、种子 20261115、4096 输入、256 输出 token |
| 数组 | 20555475，分片 54、54、46 请求 |
| 上传包 SHA-256 | `1604c56b93f9a9dad33ad36f3224179bddefd57b247f65d3ae64372d718fcc7a` |

paired 提示与父批逐字相同。single_A/single_B 独立调用，同题措辞只给一个完整装配；目标态标识仅在评测侧保存。SE(3) 对完整装配统一施加 `(-y+11, x-7, z+3)`。identical_A 由两份 A 构成，第二份链名从 K 起重映射，属于人工不变性对照。missing 只给 A，不做缺原子填补。facts 使用测得数值、见证与官方非融合序列投影分支，不能称裸文本 Llama。

每个远端分片在生成前核验全部固定权重和输入文件，对原生／投影特征做 A/B 区别及 SE(3)、A/A 容差检查。独立输入复算使用 Biopython PDBParser，区别于构建器的 Gemmi 路径，共核对 223 个结构块及链到嵌入行的对应。

## 入口距离问题与执行

| 项目 | 冻结设置 |
|---|---|
| 输入 | `experiments/aperture_distance_20261116/`，8 题 × 9 条件＝72 请求 |
| 模型 | Qwen3.5-9B，修订 `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| 运行 | CPU FP32、batch 8、贪心、4096 输入、256 输出 token |
| 条件 | single_A、single_B、paired、facts、swapped、se3、sequence、missing、identical_A |
| 作业 | 20555738 |
| 上传包 SHA-256 | `c126c82eb2ce722460f668718e2dedd30771de33c8090bff7b704833ce816378` |

以上为**保留的原 256 批次**。原预检漏查标准答案长度；后来使用与远端 9B 清单 SHA-256 完全相同的 tokenizer 检查，40/72 个带空格完整精度标准答案超过 256，最长 442 token。把空格压缩、距离按原 0.5 Å 容差取整数后，仍有 30/72 个超过 256，最长 349。这是有效标准答案的长度审计，不声称枚举了所有合法输出的理论最短长度。原生 154 个标准答案最长 91 token，均能容纳于原 256 上限。

独立修正批 `experiments/aperture512_20261116/` 将全部 72 请求完整重跑，唯一生成预算变更为 `max_new_tokens=512`。原始输入、真值、题目和家族文件逐字复制；继续按任务／实际输入长度／请求 ID 排序并分成原来的 8 条批次，把整批索引按模 3 分配到三个 CPU 分片，每片 24 条。作业数组 **20556276**；上传包 SHA-256 `9437b5b6cf685265780ebd89eadb542df48b8992e267adb3d0e86b14cb6f58b6`。全部完整精度标准答案加 EOS 都在 512 以内。协议、运行器和新旧实际 token 哈希对照均归档。该补跑不增加独立题数，不新增训练，不改变原结果的历史身份。

`evaluation.answer_budget_audit_20261116` 复算两类任务的答案长度；`evaluation.guide_correction_analysis_20261116` 复用原描述性分析与探索性类别指标，并输出逐题 256/512 比较。原分析脚本及原协议不改写，新包装器的分析范围与哈希记录于 `correction_analysis_protocol.json`。

从此前经家族隔离审查的 138 个 APObind 规格中，按冻结规则复算几何入口两片区 Cα 质心距离。要求完整化学序列相同、两份不同实验沉积、查询 Cα 唯一且占有率为 1、共同有效 Cα 覆盖至少 80%、整体配准 RMSD 至少 0.25 Å。60 个规格满足采样条件，按家族连通分量及稳定／变化分层的哈希次序选出 8 题、6 组。

家族连通分量合并任一共享 CATH/Pfam、相同序列，以及 MMseqs2 全局 30% 一致性且双向覆盖 80% 或局部 40% 一致性且至少 80 残基的连接。与历史 754 成员、E6 及既有口袋／原生家族的排除证据沿用冻结登记；不声称排除预训练污染。

自然稳定样本要求距离差绝对值不超过 0.25 Å，变化样本超过原 0.5 Å 分类阈值；分别为 6 题、2 题。自然 A/B 均有实际整体构象差异，不用人工 A/A 或刚体副本充数。固定采样得到的自然变化均为减小；交换条件测试相反方向，不冒充新增自然增加样本。

这批只测几何入口距离。其前期几何已被检查，不能称全新未触碰盲测；也不是严格口袋复合开闭标签、全原子口袋可达性或文献验证的功能门控。sequence 控制保留每题片区成员，逐题输入不同。另用直接读取原始 mmCIF 原子表的 NumPy 质心算术独立核对 16 个构象测量。

## 严格口袋剩余筛查

`evaluation/pocket_blind_remainder_20261116.py` 穷尽八个既有合格参考位点的**存档精确序列检索**中，首 32 个抽样之外的剩余沉积。扣除已测重复后固定为 482 个规格；这是有限存档的剩余项，不声称穷尽实时 PDB。

冻结输入和检索哈希位于 `experiments/pocket_blind_remainder_20261116`。全部候选执行原必要条件预筛，7 个进入完整几何复算，共 168 组敏感性测量；6 个几何通过者共用 8QQ6，属于同一 FVIIa 家族。结果位于 `review/pocket_blind_remainder_20261116`。

`evaluation/pocket_blind_remainder_audit_20261116.py` 对新目标及全部至少 80 残基的蛋白伙伴应用原有结构域准入门槛。8QQ6 的三条长链在本次 PDBe CATH 快照中无可用分类覆盖，未达到至少 80% 的门槛；未知注释不视为独立家族证明，新增盲测题和模型回答仍为 0。

扩展候选复制了参考记录中的 `target_entity` 元数据。`evaluation/pocket_remainder_identity_audit_20261116.py` 另存纠正记录：六个通过规格的新目标均为 8QQ6 B 链、实体 2，规范序列与参考一致。几何程序按原始 mmCIF 精确链搜索，域审计枚举新目标的真实实体；该继承字段不用于两者的准入判断。保留原冻结记录，后续读取新目标身份应采用 `resolved_target_identity.json`。

原严格几何函数 SHA-256 保持 `488f789d749f64a985cd74bc4fcce0fb784e52a282cc7a5619708507d2031baf`。不放宽阈值、不补侧链、不以 apo/holo 标签替代当前几何标签。与此前 394 个规格合计 876 个不同规格、846 对无序 PDB 对、8 个完整网格案例、192 组敏感性测量。规格数与家族数不能混用。

## 远端程序

`cluster/native_completion_cpu_20261116.py`、`cluster/aperture_distance_cpu_20261116.py`、`cluster/aperture512_cpu_20261116.py` 是三个批次的冻结推理运行器；只使用 `freecpuQ`、每作业 32 CPU、96 GB、6 小时上限，不申请 GPU。从仓库运行 `python -m cluster.slurm_result_snapshot guide-512` 可查询三个批次的调度回执并导出 `guide_completion_512_snapshot.zip`。历史上传脚本为 `gp.py`，按[集群运行说明](../../cluster/README.md#运行器与监控脚本)可取回与交付清单一致的版本。安装器 `deliverables/nx.py`、`az.py`、`ab.py` 已执行，不应为检查结果重复提交。

最终评分目录分别是 `review/native_completion_20261116/scored`、`review/aperture_distance_20261116/scored`、`review/aperture512_20261116/scored`。独立输入复核、预算审计、分析协议与回执位于 `review/guide_completion_20261116`。数据库来源缓存和旧报告继续保留；发现的新证据单独归档，不覆盖旧批答案或把筛查失败改成成功。

## 外部现成结果的适用范围

2026-11-16 另查阅了 [CryptoBank 作者仓库](https://github.com/Gervasiolab/CryptoBank)。当前公开内容是配对和评分流水线，采用 95% 聚类配对，还可加入 AlphaFold 候选；这些规则不等于本项目要求的实验结构完整化学序列一致、全原子完整性和家族隔离。因此没有把其分数导入本项目作为已复核开闭真值，也没有把此次资料查阅计作新实验。既有 CryptoBench/PocketMiner 来源同样保留“候选资料”身份，必须通过本项目冻结准入。
