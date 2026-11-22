"""Render the original E1–E6 and eight-week progress without pooling task results."""
import json
from conformation_grounding.io import ROOT,load,dump,sha256

OUT=ROOT/'review/completion_20261119'
DOC=ROOT/'docs/md_reaudit_20261114/EXPERIMENT_STATUS_20261119.md'


def main():
    s=load(OUT/'completion_summary.json');d=s['development'];p=s['strict_screen'];n=s['native_calibration']
    replay=load(OUT/'development100_coordinate_replay.json');assert replay['passed']
    assert n['complete'] and d['pairs']==100 and d['questions']==1024
    diag=load(ROOT/'review/native_positive_calibration_20261119/diagnostics.json')
    by={(r['condition'],r['kind']):r for r in n['by_condition']}
    modes=[('text_only','纯文本，同一 LLM'),('sequence_pair','两份完整序列前缀'),('native_A','单个完整原生复合物'),('native_AB','两个完整原生复合物 A/B')]
    table=[]
    for key,label in modes:
        a=by[key,'all'];c=by[key,'literal_copy'];f=by[key,'visible_fact']
        table.append(f"| {label} | {c['complete_correct']}/3 | {f['complete_correct']}/3 | {a['json_valid']}/6 | {a['at_token_limit']}/6 |")
    batchrows=[]
    for b in p['batches']:
        r=b['screen'];batchrows.append(f"| {b['name']} | {r['selected']} | {r['metadata_eligible']} | {r['ecod_qualified']} | {r['positive_specs']} |")
    text=f'''# 原方案实验结果与缺项更新：2026-11-19

**本轮完成两项实质补充：开发资源达到 100 对／1,024 题／21 组；原生模型的 24 条格式与可见事实对照已在算力中心生成、取回、校验和评分。** 严格口袋新增家族隔离盲测仍未补齐。本轮三批来源共冻结 746 个规格，53 个进入原几何前置检查，最终新增准入 0。

本版按原 E1–E6 分别报告，接触、入口距离、严格口袋和界面不合并准确率。原研究方案及讲解未修改。研究方案 SHA-256 为 `e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d`，讲解副本为 `911e0c128bbd886ec09168fa1a44109c9e0899b502568d3b4a244bca99223ed4`。[上版完整实验结果](EXPERIMENT_STATUS_20261118.md)

## 1. 开发资源已达到 100 对下限

| 来源 | 构象对 | 合格题 | 分组口径 |
|---|---:|---:|---|
| 历史 E6 开发来源 | 57 | 606 | 15 个保守组 |
| 11 月 18 日开发扩展 | 6 | 57 | 新增 6 组 |
| 本轮相同蛋白的其他构象 | 37 | 361 | 新增独立家族 0 |
| 现有可用开发资源 | **100** | **1,024** | **21 组** |

本轮 37 对来自 23 个已有蛋白。它们继承原开发分组，不能当作新增独立家族，也没有进入旧测试集。每个锚定蛋白至多两对；新增端点经过 0.25 Å 全局对齐 RMSD 的去冗余检查，接触、端点质量和完整化学序列规则不变。先冻结候选，再生成几何标签，没有用模型输出选样。

63 个锚定开发蛋白的在线精确序列检索有 30 个正常响应、33 个服务器错误，失败记录保留；按预先声明的获取补充，从 RCSB 官方 100% 实体序列簇获取候选，再核对整个构建体。序列簇原文件 22,625,071 字节，分块、ETag 与完整 SHA-256 校验通过；序列簇身份不代替精确序列核验。[RCSB 官方文件说明](https://www.rcsb.org/docs/programmatic-access/file-download-services)

冻结 361 个配对候选，实际审查 170 个：37 个准入、133 个排除。另 80 个依每锚点两对上限跳过，111 个在达到全局目标后未审。早期准入摘要中 `unmeasured_after_target_cap=191` 把后两类合计在一起；原文件保留，本版使用分开的正确计数，不改变任何准入或标签。[队列计数核对](../../review/completion_20261119/development_curation_queue_reconciliation.json)

新增原始问题 364 道，质量准入 361 道：形成 71、丢失 68、保持接触 111、保持非接触 111。8,372 项确定性控制及准入阶段独立复算全部通过，最大独立距离差约 7.11e-15 Å。没有发现新增 PDB 与原非开发划分冲突。历史 606 题也重新核验了原冻结准入表与代码／输入锁，均质量合格，具有改变与稳定题。[新增准入](../../review/development_anchor_extension_20261119/admission_summary.json) · [历史质量核验](../../review/completion_20261119/historical_development_quality_verification.json)

统一索引及无答案问题已经冻结，并对全部 100 对／1,024 题从原始 mmCIF 进行了 Biopython／Gemmi 双解析及接触标签重算，最大距离差为 {replay['max_distance_error_A']:.3g} Å。原 E6 仍是旧 57 对来源、575 题训练／31 题验证；本轮新增资源没有产生训练更新或新的接触模型回答。

[100 对索引](../../datasets/development100_20261119/members.jsonl) · [1,024 道无答案题](../../datasets/development100_20261119/questions.jsonl) · [数据卡](../../datasets/development100_20261119/DATA_CARD.md) · [全量坐标重算](../../review/completion_20261119/development100_coordinate_replay.json)

[100 对原始坐标与复算资料包](../../deliverables/development100_reproducibility_20261119.zip) 仅保存在本地，含固定依赖和独立标签重算入口，不含模型权重或留出测试答案；不等同于已上传这批新开发数据或在扩充集合上完成训练。

## 2. 原生模型的格式／读出校准：24/24 已完成

这是在看到旧原生实验失败后另行冻结的诊断，包含 **3 段 JSON 复制与 3 道可见事实题，四种输入条件**。它不是新增蛋白几何题或新家族盲测，不修复或重评分旧 99 条 CDK2/cyclin A 回答。

同一固定 EvoLlama LLM、ProteinMPNN、ESM2 与投影权重，完整权重文件在生成前逐个核对。四条件使用相同的六段问题文字。纯文本使用官方对话模板；其余使用官方输入准备，分别输入两份完整序列、一个完整两链复合物、A/B 两个完整两链复合物。每个复合物 558 残基、两条链，主链完整，没有截断或重建原子。

CPU FP32、24 线程、贪心、输入上限 4,096、输出上限 256 token。作业 **20568856** 于 **2026-11-19 16:27:43–16:48:28** 运行，`COMPLETED/0:0`，24 条终局回答全部取回并重解码，分配 **8.3 CPU 核时、0 GPU 小时**。原申请六小时，排队时依据上一批吞吐缩短为 90 分钟，模型与生成预算未改；实际约 21 分钟。

| 输入条件 | JSON 复制完整正确 | 可见事实完整正确 | 严格 JSON | 达 256 token 上限 |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

纯文本的三段 JSON 均原样复制。可见事实题中，稳定题和缺失题包含正确内容，但附带解释／代码围栏，按冻结规则仍失败；接触事实题还出现 `retained/true/true` 与 4 Å／12 Å 矛盾的语义错误。编码前缀条件经常产生与请求无关的蛋白功能注释。没有抽取嵌套答案来修复官方分数。

这表明当前检查点／提示／官方输入准备下存在格式和指令读出限制。前缀长度与模态仍有混杂，六道合成控制不能唯一定位原因，尤其不能据此证明结构编码器已经丢失几何信息。原生完整输入路径可运行，与问答输出合格是两项不同结论。

归档 115,142 字节，远端／本地 SHA-256 均为 `3a733abfe10d00a40f2d0095c61bef736e3cf10175163225a496ce9f7d9aea82`，ZIP CRC、24 个冻结请求、执行配置、模型清单及原始 token 重解码全部通过。普通浏览器下载未完成最终命名；从已完整写入的临时下载文件读取只读快照，验证完整远端哈希及所有 CRC 后保存研究归档，浏览器源文件未更改。没有把临时下载的界面状态冒充已完成保存。

[原始结果包](../../review/native_positive_calibration_20261119/received/nc19_results.zip) · [传输回执](../../review/native_positive_calibration_20261119/received/transfer_receipt.json) · [评分汇总](../../review/native_positive_calibration_20261119/scored_summary.json) · [逐题原文与评分](../../review/native_positive_calibration_20261119/per_request.jsonl) · [失败诊断](../../review/native_positive_calibration_20261119/diagnostics.json)

![算力中心完成回执与归档哈希](../../review/native_positive_calibration_20261119/remote_completed_20261119.jpg)

截图上方是取回阶段已处理的辅助打包／查询错误，底部为最终成功的归档回执；24 条模型生成没有技术失败，最终状态由持久化 Slurm 账目及原始文件共同核对。

## 3. 严格口袋：新增筛查有结果，隔离盲测仍缺

| 批次 | 冻结来源规格 | 元数据通过 | 进入原几何前置检查 | 新严格阳性 |
|---|---:|---:|---:|---:|
{chr(10).join(batchrows)}

前两批对应相对此前 76 个 CryptoBank 获取键新选出的 293 个 accession，不声称这 293 个从未出现在任何历史来源清单。第三批从所有已通过家族隔离的 8 个 discovery accession 扩查其他规格，实际有 4 个 accession 的 71 个规格可选，不能再增加独立家族数。

这次取消的是旧 13 种来源物种及旧元数据档案交集的获取限制；第三批另声明将来源分辨率上限从 1.8 Å 扩到 2.5 Å。完整构建体、局部重原子、CCD、域覆盖、伙伴同源性、官方 ECOD，以及入口／体积／连通性、所有装配、两种对齐和网格／探针／Monte Carlo 规则保持不变。

746 个来源规格中 226 个通过元数据，53 个通过全部家族／伙伴检查后进入原几何流程：24 个入口 Cα 缺失、19 个无法唯一确定关联配体、8 个局部原子缺失／模糊、1 个配体原子模糊、1 个入口变化未过固定边界。因此本轮新增完整敏感性网格测量为 **0**，不能写成 53 次或 746 次全条件口袋测量。

3SAN 的一次域注释 TLS 失败已经恢复，随后因历史 CATH 重叠排除，剩余域注释网络未解决项为 0。6O8V、6XRV 的两项来源规格仍未取得官方条目元数据；原 9CKN 的未解决来源状态也保留，均未当作几何阴性。

与上版定义的来源批次去重合计 **{p['unique_physical_specs_in_defined_cumulative_cohorts']} 个物理规格、{p['unique_unordered_PDB_pairs']} 个无序 PDB 对**。新增 53 个规格只增加了 17 个无序 PDB 对。上一版 207L/1LZ4 的几何阳性仍因共价加合差异排除，未变成新合格家族。既有严格面板仍为 **4 对／3 家族、24 条模型问答**；新家族隔离盲测问题及模型输出仍为 **0**。

[最新去重及来源范围](../../review/completion_20261119/strict_screen_latest.json) · [首批](../../review/strict_broad_taxa_20261119/summary.json) · [剩余批](../../review/strict_broad_remaining_20261119/summary.json) · [其他规格批](../../review/strict_independent_siblings_20261119/summary.json)

## 4. E1–E6 的实跑与缺项

| 原实验 | 已有完成结果 | 当前限制／仍缺 |
|---|---|---|
| E1 核心能力 | 接触主集 223 对／2,006 题／132 组；9B 4,012 个单态输出，以及 27B、Prot2Chat 子集。接触变化排序、合取、界面角度／计数等 298 条已评分；原生 CDK2 99 条、新入口 77 条及同题扩展 161 条均已完成 | 严格口袋新家族盲测仍空；口袋／界面样本量不足以支持广泛跨家族结论 |
| E2 输入消融 | 序列、坐标、替代构象、事实、单态／双态及缺失控制均已有实跑；本轮补齐同一 LLM 的纯文本／序列／原生前缀 24 条校准 | 校准为合成正控制，不新增蛋白几何能力证据；原生输出仍不达严格格式要求 |
| E3 必要对照 | 顺序交换、SE(3)、重编号、匿名化和 A/A；入口面板有自然稳定与两个变化方向；原生输入不变性通过 | 原生有效回答不足以作可靠输出一致性结论；一致性本身不能替代正确性 |
| E4 工具作用 | 固定流程与真实 agent 已实跑；新七题固定流程 7/7、自主工具 6/7、14 次调用；Fold2Reason 和 27B 双态各 0/7，事实分别 6/7、5/7 | 新严格口袋家族上仍缺相同问题的直接／固定工具／agent 比较 |
| E5 表示瓶颈 | ESM3／DPLM2 探针、重建和学习曲线；原生完整多链面板 5 家族，其中 3 个异源复合物面板。本轮新增格式／读出诊断 | 当前原生失败不能单独归因于编码器；更多独立家族上的表示及语言读出验证仍有限 |
| E6 迁移与改进 | 四组训练×三种子、768 次更新、2,912 条评测已完成；完整证据正确率未显示稳定收益。原生与 Fold2Reason 不计作这四组训练 | 本轮没有新训练；旧训练使用 57 对来源、64 题／32 组评测，未证明严格新口袋家族迁移或全主集收益 |

E6 旧完整证据结果保留：基础 3.13%，单态 1.04±0.90%，配对 2.08±0.90%，配对＋不变性 1.56±0.00%，配对＋证据 1.56±0.00%。低分是已完成负结果，没有通过选种子、修答案或改分母变成“改进成功”。[E6 报告](../remaining_experiments_20261113/REPORT_20261114.md)

## 5. 原八周任务完成了哪些

| 阶段 | 已完成的工作 | 仍缺／边界 |
|---|---|---|
| 第 1 周：来源与先导 | 原先导、精确序列与映射、排除记录；本轮增加正式 RCSB 序列簇来源与口袋来源扩查 | 新严格口袋独立家族仍未准入 |
| 第 2 周：标签复算 | 接触、入口、口袋、界面几何及独立验证；本轮新增 361 道合格开发题，全部 1,024 题重算 | 没有把原子缺失当作开放，也没有用来源 cryptic 标记替代标签 |
| 第 3 周：接入与控制 | 通用／专用／原生及工具模型、逐题序列与编号控制；本轮 24 条读出校准完成 | 原生输入和运行合格，回答格式与能力未达标 |
| 第 4 周：扩大与冻结 | 主集和任务请求已有冻结；开发资源现达 100 对下限，100 对索引／1,024 题已锁定 | 新严格口袋隔离盲测题集仍为空；21 组没有因构象扩展而增加 |
| 第 5 周：主评测与工具 | 已有主评测、298 条组合题、入口强基线／agent 与原生实验均已取回评分 | 更广严格口袋家族上的同题模型比较仍缺 |
| 第 6 周：表示诊断 | 表示探针、重建、学习曲线、多链原生推理及本轮格式校准 | 尚不足以唯一定位全部瓶颈或证明广泛泛化 |
| 第 7 周：训练与复核 | E6 四组×三种子及 AI／独立坐标复核完成；本轮 8,372 个新增控制通过 | 无人工专家签审；未证明严格新家族迁移；本轮未重训 |
| 第 8 周：整理复现 | 原始回答、哈希、逐题评分、数据卡、100 对坐标重算与本报告 | 所有科学目标尚未达成；没有执行对外发布／投稿 |

这是原文任务顺序的完成核验，不代表实际经过八周。原文允许在口袋／界面样本不足时先完成接触与明确位点几何核心；本版继续如实列出严格口袋缺项。入口距离仅是指定几何指标；若要额外称其为生物功能开关，需要相应功能证据，不能只凭距离变化作此推断。

## 6. 复现与当前未完成项

本轮模型评分重放：

```powershell
./.encoder_venv/Scripts/python.exe -m evaluation.score_native_positive_20261119 --archive review/native_positive_calibration_20261119/received/nc19_results.zip --sha256 3a733abfe10d00a40f2d0095c61bef736e3cf10175163225a496ce9f7d9aea82
./.encoder_venv/Scripts/python.exe -m evaluation.verify_development100_20261119
./.encoder_venv/Scripts/python.exe -m evaluation.close_experiments_20261119
./.encoder_venv/Scripts/python.exe -m evaluation.report_status_20261119
```

当前仍需补齐的核心是 **新增严格合格口袋家族及其家族隔离盲测问答**；还需更大独立样本才能支持广泛的口袋／界面与原生多链泛化结论。本轮完成的数据扩展与读出校准不能替代这些实验。MD 轨迹和视觉轨仍按原文作为可选扩展，没有冒充已完成，也未另加为本轮强制条件。
'''
    DOC.write_text(text,encoding='utf8')
    dump(OUT/'report_receipt.json',dict(path=DOC.relative_to(ROOT).as_posix(),sha256=sha256(DOC),source_summary_sha256=sha256(OUT/'completion_summary.json'),
        original_goals_complete=False,development_target_lower_bound_met=True,native_calibration_complete=True,strict_new_family_blind_QA_complete=False))
    print(str(DOC),sha256(DOC),flush=True)


if __name__=='__main__':main()
