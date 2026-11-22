# 同序列异构象：蛋白质结构依据能力 Benchmark

评测模型能否依据实际输入的构象，判断同序列蛋白的几何变化。项目保存代码、结构与残基映射、问题与真值、冻结划分、模型响应和统计结果。

## GitHub 仓库内容

本仓库收录项目代码、测试、研究文档、冻结协议和部分汇总结果。文档中的若干路径指向完整的本地工作区，涉及原始结构、完整输入、模型权重、逐题响应或留出集答案的复算需要在完整工作区运行。

在仓库根目录安装依赖后，可用 `python -m baselines.run --help` 和 `python -m evaluation.evaluate --help` 查看命令。依赖版本见 [requirements.lock.txt](requirements.lock.txt)。

历史版本的独立脚本可按原 SHA-256 恢复。方法见[集群运行说明](cluster/README.md#运行器与监控脚本)和[评测入口](evaluation/README.md)。

## 八周实验报告

作业 20577797 及续跑的严格口袋迁移 **336/336 条**、新增天然门控 **23/23 条**、三个界面重排体系的全长原生多链问答 **423/423 条**均已取回并评分。严格口袋累计筛查 995 对结构，新增通过完整准入条件的家族为 0。报告逐项列出 E1–E6、八周交付和仍缺的科学证据。[八周实验结果与缺项](docs/md_reaudit_20261114/EXPERIMENT_STATUS_20261121_REAUDIT.md)

## 2026-11-17 验收记录（11-16 冻结批次）

新增原生多链对照 **154/154**、几何入口距离原 256 token 批次 **72/72**、同题 512 token 补跑 **72/72**，均已从超算取回、校验和评分。七个实际作业正常完成；298 次生成按任务与预算分开报告，不当作 298 道独立题。原生 154 条全部未通过严格 JSON。512 入口距离双态坐标题完整正确 **0/8**，测量事实题 **2/8**；事实题距离与见证均为 8/8，但六道自然稳定题的阈值判断全部错误。256 预算预检遗漏和原始失败结果保留，72/72 新旧输出前缀一致。

严格口袋新增 **482** 个规格全部筛查，6 个几何通过项属于同一 FVIIa 家族，均未通过冻结的域覆盖准入；本系列累计 876 个规格、846 对无序 PDB 对，新家族盲测仍为 **0 题／0 回答**。更多独立原生家族、功能门控自然样本及新增入口题的完整同题对照覆盖仍缺。E6 四组×三种子及 2,912 条评测是此前已完成结果，本批无新增训练；原八周方案未全部完成。

[当前完成与缺项](docs/md_reaudit_20261114/STATUS_GUIDE_COMPLETION_20261116.md) · [完整结果、E1–E6 与八周表](docs/md_reaudit_20261114/GUIDE_COMPLETION_RESULTS_20261116.md) · [复现说明](docs/md_reaudit_20261114/REPRODUCE_GUIDE_COMPLETION_20261116.md)。以下记录保留各次实验当时的状态。

## 前次实跑更新（2026-11-16）

原生路径新增逐题匹配对照 36/36、CRABP／Fab 两家族问答 68/68，均已生成、取回、校验和评分。三家族各题均有匹配序列、重编号和匿名化控制；严格 JSON 全部失败，血红蛋白／CRABP 四条件完整正确各 0/9，Fab 各 0/8。严格口袋新增 394 个不同规格检查仍为 0 阳性，家族隔离盲测问答尚未补齐。E6 四组×三种子训练与 2,912 条评测已在此前完成，本轮无新增训练。旧批分数与历史状态保留，不合并任务准确率。

[当时完成与缺项](docs/md_reaudit_20261114/STATUS_20261116.md) · [当批结果、E1–E6 与八周表](docs/md_reaudit_20261114/NATIVE_CONTROLS_BLIND_POCKET_RESULTS_20261116.md) · [当批复现说明](docs/md_reaudit_20261114/REPRODUCE_NATIVE_SUPPLEMENT_20261116.md)。以下章节为各日期的历史记录。

## 原方案八周交付与本轮补跑（2026-11-10）

门控已补 7 题／4 组，界面已补 62 题／26 组，Fold2Reason 已与基础 9B 运行同题 64 道接触题。新增免费 CPU 作业完成 156 条真实回答：界面同次坐标／事实的变化分类为 21/62、37/62；口袋 3 对／1 家族的事实方向为 3/3，完整数值证据为 1/3。门控事实题 7 个方向和距离正确，但长短语标签不符合严格枚举，原分与事后格式诊断分开保存。**E6 的新问答模型训练及四组训练消融尚未执行。** [八周逐项完成情况](docs/eight_week_completion_20261110/REPORT.md) · [更新论文](docs/eight_week_completion_20261110/MANUSCRIPT.md) · [数据卡](docs/eight_week_completion_20261110/DATA_CARD.md) · [离线复算](docs/eight_week_completion_20261110/REPRODUCE.md)

## 残基接触论文与两项辅助研究（2026-11-09）

27B 的留出工具对照已完成。在相同的 32 对构象、64 道题上，直接、固定测距和自主调用分别答对 23、64、58 道，两态距离证据合格的分别为 3、64、46 道。口袋附属研究在八对蛋白上复算了配体指定位置的可达性。界面附属研究在两对二聚体上比较了跨链接触图、埋藏面积及亚基位置对重建判定的影响。[论文主稿](docs/contact_paper_20261109/MANUSCRIPT.md) · [留出工具结果与 AI 复核](docs/contact_paper_20261109/TOOL_RESULTS.md) · [八周交付核对](docs/contact_paper_20261109/DATA_CARD.md) · [内部复算包](deliverables/contact_paper_20261109.zip) · [整包指纹和独立复算结果](deliverables/contact_paper_20261109.manifest.json)

## 六道分歧题的 AI 复核与本地补充实验（2026-11-09）

AI 已复核全部六道 9B/27B 得分分歧题。27B 有 5 题、9B 有 1 题的两态分类正确，两模型的两态距离证据均为 0/6。27B 在 64 道共同题上按原标签为 23/64，按自报距离另行重判为 43/64。Prot2Chat 在同一蛋白的两道开发题上交换二选一选项后为 0/2，冻结探针在 430 道新残基对上为 141/430。ESM3 在新增 16 个留出分组的片段边界题上保留了 226/276 道的两态标签。[本轮报告与逐题复核](docs/ai_followup_20261109/REPORT.md) · [复算说明与小型内部包](docs/ai_followup_20261109/REPRODUCE.md)

## 指定残基读出与接触阈值补充实验（2026-11-08 至 11-09）

在 Prot2Chat 原生问答使用的 16 对留出构象上，开发集训练的线性探针读取指定残基时答对 54/146 道两态题，读取错位残基时答对 42/146 道。ESM3 对原来 146 道题全部保留两态接触标签，原题距判定边界至少 1.002 Å。新抽取的 430 道留出重建题有 354 道保留两态标签，其中距阈值不足 0.25 Å 的一档为 68/128。另完成 38,114 条冻结几何工具对照、结构公开年份分层，以及 7,673 道新增问题的坐标复核。[论文补充结果](docs/local_completion_20261108/REPORT.md) · [数据卡](docs/local_completion_20261108/DATA_CARD.md) · [复算包与运行说明](docs/local_completion_20261108/REPRODUCE.md)

## Prot2Chat 作者样例与接触题格式对照（2026-11-08）

在相同权重与作者采样设置下，官方演示和项目接口均逐字复现 O58276 的发布文本，明确提到 ATP 结合和水解。在另一道开发题上，两种构象的 Cα 距离分别为 18.21 Å（不接触）和 6.58 Å（接触）；要求直接返回标签或写进 JSON，可评分回答均为 **0/2**。这 8 条 CPU FP32 推理单独报告；冻结留出集三项 **0/146** 仍是协议下的端到端结果，无法据此估计模型本身的几何准确率。[实验报告](review/prot2chat_diagnostics_20261108/REPORT.md) · [原始回答](review/prot2chat_diagnostics_20261108/cpu/responses.jsonl)

## 同题比较、结构重建与输入对照（2026-11-07 至 11-08）

在完全相同的 64 道坐标留出题上，9B 和 27B 的 PairAcc 分别为 **29.69%（19/64）** 和 **35.94%（23/64）**。配对组宏平均差为 **+6.25 个百分点**，95% 区间为 **−1.56 至 +14.06**。在满足完整主链条件的 16 对、146 道留出题上，ESM3 重建坐标保留了全部两态接触标签。Prot2Chat 使用同一题集，实际换构象后 146/146 道题的原始文本发生改变，其问答在冻结 JSON 接口下全部格式失败。[本地补充实验与分母](docs/local_followup_20261107/REPORT.md) · [运行说明](docs/local_followup_20261107/REPRODUCE.md)

完整留出池中，DPLM2 在同一组刚体变换下有 308/7,304 个查询端点结构 token 改变，八个探针共有 447/31,856 次单态判定改变，4,012 个几何标签均保持一致。另完成 679 道辅助界面及文献距离题的坐标程序对照，所有原始结构和权重都在本地使用。[补充数据卡](docs/local_followup_20261107/DATA_CARD.md) · [小型内部复算包](deliverables/local_followup_20261107.zip)

## 27B 与 Prot2Chat 问答补跑（2026-11-07）

冻结清单中的 8 项运行已全部验收，共 1,868 条回答，其中开发实验 572 条、留出实验 1,296 条。结果已按请求 ID 与原清单逐项核对，并在本地用冻结评分器重算。累计使用 26.42 GPU 小时，授权上限为 30 GPU 小时，付费 API 调用为 0。[验收与用量](review/missing_runs_20261107/status.json) · [留出成绩与分母](review/missing_runs_20261107/heldout_summary.json)

**Qwen3.5-27B** 在 32 对构象、64 道坐标留出诊断题上有 23 题的 A、B 两态标签都正确。组宏平均 PairAcc 为 **35.94%**，按 32 个分组重采样得到的 95% 区间为 **25.00%–46.88%**。接触状态发生变化的题答对 4/32，状态稳定的题答对 19/32，128 条回答均符合格式。[冻结评分结果](review/missing_runs_20261107/strong_heldout/scored/qwen35_27b_heldout_diagnostic/metrics.json)

**Prot2Chat** 在满足原生主链输入要求的 16 对构象、146 道留出题上完成四种条件，各生成 292 条回答。1,168 条原始回答全部未通过规定的 JSON 解析。按冻结协议计入失败后，原生结构、同序列构象替换及 SE(3) 三项的 PairAcc 均为 **0%**，纯序列条件的合规拒答率为 **0%**。复核覆盖全部原始文本及 876 条含结构输入的文件哈希和特征形状。[导入凭据](review/missing_runs_20261107/native_heldout/import_receipt.json) · [分条件评分](review/missing_runs_20261107/native_heldout/scored/)

开发诊断的 12 对构象、24 道题上，27B 直接坐标、固定工具、自主工具的 PairAcc 分别为 37.5%、100%、79.17%。自主工具实际调用 30 次，两类工具共 78 次返回均已独立复算。Prot2Chat 开发试跑的 20 条回答均为格式失败，10 个真实结构的编码器检查已完成。[27B 开发复核](review/missing_runs_20261107/strong_development_review.json) · [Prot2Chat 开发复核](review/missing_runs_20261107/native_profile/import_report.json)

## 正式留出表示实验补跑（2026-11-06）

已在本机完成 ESM3、DPLM2 的主留出集表示评测：223 对构象、2,006 道题、132 个保守分组。28 个线性/MLP 探针只用 57 对、606 道开发题训练并提前锁定。线性探针的组宏平均 PairAcc（全部题 / 变化题）：ESM3 为 **55.16% / 34.73%**，DPLM2 结构分词器为 **49.54% / 40.93%**，DPLM2 多模态隐藏表示为 **37.76% / 12.26%**。两编码器均实际处理全部 223 对，支持 1,991 题；其余 15 题因原子占有率不满足本轨规则而按失败保留在主分母中。

追加一次完整留出集 ESM3 SE(3) 检查：7,304 次去重后的查询残基 token 比较和 31,856 次探针预测比较均不变。已独立核对 112,336 次状态预测、126 个组宏平均值，381 项测试通过。本轮上传 0 字节、GPU 作业 0、付费 API 调用 0。

[本轮完整报告](docs/heldout_representations_20261106/REPORT.md) · [指标与置信区间](experiments/heldout_representations_20261106/scored/metrics.csv) · [复现步骤](docs/heldout_representations_20261106/REPRODUCE.md) · [11 月 6 日补跑前的问答清单](review/heldout_completion_20261106/missing_QA_runs.json)

## 无需上传大文件的实验（2026-11-05）

已用本地 CPU 完成当前主开发集 57 对构象、606 道题的表示诊断：按 15 个保守同源/依赖组逐组留出，对 ESM3、DPLM2 表示、纯序列、直接距离和打乱训练标签等 7 组条件运行线性及三种子 MLP 探针，共 420 次拟合。变化题上的组宏平均 PairAcc，ESM3 线性探针为 42.02%，DPLM2 结构分词器为 39.13%，两个纯序列对照均为 0%。这些是开发集交叉验证结果，不替代正式留出模型成绩。

另对 114 个真实结构执行 ESM3 原始输入与三组 SE(3) 变换，1,212 个重算特征与旧缓存一致；6,468 次 token 比较有 1 次变化，四个探针的 14,544 次分类比较均不变。已复核全部 49,628 条冻结请求和 4,012 条 9B 留出回答，主结果保持 33.89%。本轮没有上传文件、调用付费 API 或提交 GPU 作业，27B 与 Prot2Chat 原生问答仍待实跑。

[本轮报告与训练决策](docs/offline_experiments_20261105/REPORT.md) · [复现说明](docs/offline_experiments_20261105/REPRODUCE.md) · [指标表](experiments/offline_representation_20261105/probes/metrics.csv) · [约 2.43 MB 的复现包](deliverables/offline_experiments_20261105.zip)

## 前四周实验状态（2026-11-04）

| 周次 | 已验收的工作 | 复核入口 |
|---|---|---|
| 1 · 先导集 | 已逐项核对 20 篇文献的题名和出处。127 个候选中接收 30 对，覆盖 30 个精确序列组，97 个排除项有原因。重新解析原始结构后，30 对的原子映射、327 道题和任务可用性均与冻结记录一致。AI 逐对复核后推荐 325 道开发题。 | [文献](docs/week1/literature_register.json) · [映射](review/week1_20261023/summary.json) · [AI 复核](review/week1_ai_review_20261023/summary.json) |
| 2 · 标签 | 已从原始结构独立复算 6,122 道接触题、64 道门控相关距离及对照题、746 道基础界面题。接触题覆盖 661 对构象，140,806 项程序对照全部通过，最大距离差约 7.11 × 10⁻¹⁵ Å。64 个口袋判定方案进入隔离，真实口袋开闭记为未评估，准确率为 `null`。 | [独立复算](review/release_completion_20261025/isolated_final_20261026/summary.json) · [准入标准](review/release_completion_20261025/acceptance_final_20261026/criteria.json) |
| 3 · 模型与对照 | 9B 的直接回答、固定工具、Agent 已有 552 条开发记录，标签频率参照已运行。27B 的三组共 552 条首轮输入已核验。集群从 Hugging Face 和魔搭准备同版权重的 CPU 作业分别失败（`20483826`、`20484498`），均未进入 GPU 问答。27B 实测 0/456、0/48、0/48，准确率和自主工具调用数为 `null`。按当前范围暂缓 Prot2Chat 原生问答。 | [9B](review/week3_20261026/acceptance.json) · [标签频率](runs/week3_frequency_dev_v1/results.json) · [27B 首轮输入](review/week3_full_20261029/strong_first_inputs_20261104.json) · [算力中心运行](cluster/README.md) |
| 4 · 数据冻结 | 主接触开发集 57 对、606 题。主留出集 223 对、2,006 题、132 个保守同源分组。已逐条复核 11 种条件共 49,628 条请求、配对关系和真值，并检查开发与留出隔离。 | [冻结清单](experiments/paper_core_v2_20261026/experiment.lock.json) · [任务统计](review/cpu_paper_progress_20261031/tables/data_inventory.json) · [验证程序](conformation_grounding/verify_core_freeze.py) |

27B 在 12 对构象、24 道开发题上需要 456 条直接回答、48 条固定工具回答和 48 条 Agent 回答。三组首轮输入最长分别为 1,240、625 和 1,144 token，均低于冻结的 4,096 token 上限。固定工具的 48 个距离均已用坐标独立复算。后续 Agent 轮次的输入和实际工具调用数随模型回答记录。[核验程序](evaluation/week3_27b_input_audit.py) · [冻结权重和分词记录](review/week3_full_20261029/strong_cpu_preflight.json)

Prot2Chat 此前在 CPU 上对 10 个真实结构验证了九个 ProteinMPNN 编码器。本轮跳过 20 条原生问答，准确率为 `null`。[编码器实测记录](review/week3_native_20261029/encoder_cpu.json)

9B 已另行完成留出集坐标评测，共 4,012 条单态回答。主研究结论限于已测接触任务，门控和界面只支持现有覆盖范围内的辅助分析。训练与开发合计 100–300 对是训练扩展的目标，当前冻结主开发集为 57 对。详见[论文进展](docs/paper_progress_20261031/REPORT.md)及[10 月 31 日的资源与预算快照](review/week3_full_20261031/resource_contingency.json)。

### 第三周的本地对照（2026-11-04）

在冻结的 12 个构象对上，每对各有一道接触变化题和一道接触稳定题。复核 9B 归档回答时，给原始坐标，两态均答对的题分别为 0/12 和 8/12。把坐标替换为另一构象，变化题的 24 次有方向比较中，22 次仍报同一标签，2 次至少一侧未给出有效标签。给准确距离事实，或由固定工具先测量距离，两组题都达到 12/12。自由选工具的 9B Agent 在 48 条请求中调用了 0 次工具。以上计数来自开发集。

刚体变换后，9B 在 48 次比较中有 47 次给出相同标签，其中 27 次前后都正确、20 次前后都错误。47 次能比较所报距离的回答中，有 27 次相差超过 0.5 Å。另用确定性程序注入缓存故障，完整提示键在两种呈现顺序下都使 24/24 题的两态标签正确，故意遗漏坐标的键则使 12 道变化题全错。纯序列条件下，24/24 道题的 A/B 输入及原始回答分别相同，合规拒答为 0/48，几何准确率为空。[逐项计数](review/week3_paired_controls_20261104.json) · [复算程序](evaluation/week3_paired_controls.py)

27B 的 Agent 接口另用冻结分词器在 48 条输入上演练了两条预设路径，包含连续调用工具及格式错误后的重试。共核对 288 个轮次输入，最长 1,412 token，低于 4,096 上限。该演练未生成模型回答。27B 的直接、固定工具和自主 Agent 三组实测均待权重就位。[预设路径核验](review/week3_full_20261029/strong_scripted_rounds_20261104.json) · [复算程序](evaluation/week3_27b_input_audit.py)

已将拟用于 27B 的固定工具输入逐条与 9B 实际工具返回值、评测真值对齐。在 48 条归档测量中，有 8 条在本机复算时最后一位小数不同，最大差为 1.78 × 10⁻¹⁵ Å。评分器现在能用原子坐标精确复算归档中的数值写法，再按原样重建提示并检查摘要；48/48 条均通过这项复核。各条记录中的 27B 分词摘要是本地重建值。

按同题两态都正确计，9B 直接回答与固定工具都答对 8/24 题，另有 16/24 题仅固定工具答对。9B 自由 Agent 与直接回答答对的是同样的 8 题；48 条 Agent 原始记录均是首轮直接作答。这里只对 9B 评分，27B 自主调用次数尚不可观测。[逐请求配对和工具记录](review/week3_full_20261029/matched_tool_controls_20261104.json)

### 接触变化的事后诊断（2026-11-04）

Prot2Chat 原生问答可独立补跑。现有 9B 坐标轨已能分析模型报出的距离和最终分类。以下复算使用全部 4,012 条既有回答，在评测器侧配对 A、B，只对真值为接触形成或消失的 672 道题统计变化方向。其余 1,334 道为接触状态稳定题。全留出集的原主指标为组宏平均 PairAcc 33.89%。

| 672 道变化题上的诊断 | 逐题正确数 | 132 个保守分组等权平均（95% 分组 bootstrap 区间） |
|---|---:|---:|
| 模型所报的两个距离给出正确的靠近或远离方向 | 417 / 672（62.05%） | 62.03%（56.26%–67.41%） |
| 按原有 8 Å 阈值换算模型所报距离，两态接触分类均正确 | 134 / 672（19.94%） | 17.24%（13.18%–21.90%） |
| 模型直接给出的两态接触标签均正确 | 6 / 672（0.89%） | 1.12%（0.17%–2.27%） |

方向并列的 35 题和距离不可比较的 5 题都保留在分母内。417 道方向正确的题中，有 412 道的最终标签没有同时答对两态。结果描述该检查点在局部 Cα 坐标输入下的输出行为；Prot2Chat 问答与强模型问答各自仍待实测。这次复算未新增模型推理。[聚合结果](review/heldout_contact_change_20261104.json) · [复算程序](evaluation/contact_change_diagnostic.py)

在项目根目录运行 `python -m evaluation.contact_change_diagnostic` 可直接复算并打印上表所用统计。

## 项目入口

| 目录 | 内容 |
|---|---|
| [data_manifest/](data_manifest/INDEX.md) | 来源、版本、候选和排除原因 |
| [splits/](splits/INDEX.md) | 蛋白/家族分组与冻结划分 |
| [structures/](structures/INDEX.md) | 原始与标准化结构 |
| [mapping/](mapping/INDEX.md) | 链、序列和残基编号映射 |
| [labels_private/](labels_private/INDEX.md) | 评测器侧真值与独立复算 |
| [questions/](questions/INDEX.md) | 模型可见的问题与请求 |
| [baselines/](baselines/README.md) | 模型适配、固定工具、集群脚本和权重入口 |
| [evaluation/](evaluation/README.md) | 评分、置信区间和失败分类 |
| [configs/](configs/INDEX.md) | 阈值、资源预算与冻结协议 |
| [results/](results/README.md) | 原始回答、工具轨迹与分析数据 |
| [docs/](docs/INDEX.md) | 关键文档导航 |

`conformation_grounding/` 是实现代码，`tests/` 是验证代码。`datasets/`、`resources/`、`experiments/`、`runs/`、`review/` 等实体存储目录设为隐藏，分类入口通过 Windows 目录联接访问同一份内容。不要按重复目录删除联接目标。迁移方法和原始结构共享存储说明见[目录使用说明](docs/organization/README.md)。

## 阅读与运行

- [研究方案](同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md)
- [零基础分节讲解](同序列异构象_蛋白质3D空间理解Benchmark_零基础分节讲解.md)
- [数据卡](docs/publication_candidate/DATA_CARD.md)、[来源与许可范围](docs/publication_candidate/source_rights.md)
- [数据复算](docs/publication_candidate/reproduction.md)、[第3周协议](docs/week3/implementation_protocol_20261026.md)
- [已有模型结果复算](docs/paper_progress_20261031/REPRODUCE.md)、[论文草稿](docs/paper_progress_20261031/MANUSCRIPT_DRAFT.md)
- [模型接入](baselines/README.md)、[算力中心操作](cluster/README.md)

在项目根目录运行，使用 `requirements.lock.txt` 对应的依赖。查看命令和验证目录：

```powershell
.\.venv\Scripts\python.exe -m baselines.run --help
.\.venv\Scripts\python.exe -m baselines.week3 --help
.\.venv\Scripts\python.exe -m evaluation.evaluate --help
.\.venv\Scripts\python.exe docs/organization/verify_layout.py
```

复核第 4 周的冻结数据，或在新输出路径复跑第 3 周的本地补充实验。原生编码使用项目的 CPU PyTorch 环境，脚本校验权重和输入后在临时目录运行。

```powershell
.\.venv\Scripts\python.exe -B -m conformation_grounding.verify_core_freeze
.\.venv\Scripts\python.exe -B -m baselines.label_frequency --output "$env:TEMP\pb-frequency-replay.json"
.\.encoder_venv\Scripts\python.exe -B baselines/prot2chat_encoder_audit.py --output "$env:TEMP\pb-encoder-replay.json"
```

回归检查：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

冻结输入和已有结果保持版本化，变更模型、阈值、划分或提示词时创建新实验版本。模型输入与私有真值分开；含正式留出答案的分析目录仅供评测，不整体发送给待评模型。
