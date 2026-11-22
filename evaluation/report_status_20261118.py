"""Build the dated E1--E6/eight-week report from verified experiment artifacts."""
from datetime import datetime
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256

DOC = ROOT / 'docs/md_reaudit_20261114/EXPERIMENT_STATUS_20261118.md'
OUT = ROOT / 'review/completion_20261118'


def main():
    original = ROOT / '同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'
    guide = ROOT / 'docs/md_reaudit_20261114/source_guide_20261116.md'
    assert sha256(original) == 'e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d'
    assert sha256(guide) == '911e0c128bbd886ec09168fa1a44109c9e0899b502568d3b4a244bca99223ed4'
    gate_dir = ROOT / 'review/cryptobank_aperture_20261118'
    native_dir = ROOT / 'review/native_cdk2_exact_partners_20261117'
    gate = load(gate_dir / 'scored_summary.json')
    native = load(native_dir / 'scored_summary.json')
    aperture_native = load(ROOT / 'review/native_aperture_20261117/scored_summary.json')
    diagnostics = load(OUT / 'model_diagnostics.json')
    dev = load(ROOT / 'review/development_extension_20261118/admission_summary.json')
    recovery = load(ROOT / 'review/development_metadata_recovery_20261118/recovery_summary.json')
    screening = load(OUT / 'strict_screen_aggregate.json')
    questions = load(ROOT / 'experiments/cryptobank_aperture_20261118/questions_private.json')
    rows = read_jsonl(gate_dir / 'per_request.jsonl')
    scored_by_key = {(r['question_id'], r['condition']): r for r in rows}
    sensitivity = []
    for cutoff in [.4, .5, .6]:
        selected = [q for q in questions if abs(q['distances']['B'] - q['distances']['A']) <= .25
                    or abs(q['distances']['B'] - q['distances']['A']) > cutoff]
        sensitivity.append(dict(change_inclusion_threshold_A=cutoff, stable_inclusion_max_A=.25,
            retained_questions=len(selected), groups=len({q['group'] for q in selected}),
            paired_change_correct=sum(scored_by_key[q['question_id'], 'paired']['change_correct'] for q in selected),
            paired_full_correct=sum(scored_by_key[q['question_id'], 'paired']['complete_answer_correct'] for q in selected),
            facts_full_correct=sum(scored_by_key[q['question_id'], 'facts']['complete_answer_correct'] for q in selected)))
    dump(OUT / 'gate_margin_sensitivity.json', dict(exploratory=True, original_labels_changed=False,
        definition='Filter the already scored panel by distance-change inclusion margin. Do not redefine labels, rerun models, or replace the seven-question primary result.', rows=sensitivity))
    conditions = ['single_A', 'single_B', 'single_both_states', 'paired', 'facts',
                  'swapped', 'se3', 'sequence', 'missing', 'identical_A', 'renumber', 'anonymous']
    names = dict(single_A='单态 A', single_B='单态 B', single_both_states='两次单态均正确（派生）',
                 paired='双态坐标', facts='测得事实', swapped='交换 A/B', se3='整体 SE(3)',
                 sequence='逐题匹配序列', missing='缺失 B', identical_A='人工 A/A',
                 renumber='重编号', anonymous='匿名编号')
    gate_table = []
    for c in conditions:
        m = gate['metrics'][c]
        def ratio(k):
            v = m[k]
            return f"{v['success']}/{v['denominator']}" if v['denominator'] else '不适用'
        gate_table.append(f"| {names[c]} | {ratio('json_valid')} | {ratio('schema_valid')} | {ratio('change_correct')} | {ratio('distances_correct')} | {ratio('complete_answer_correct')} |")
    question_table = [f"| {q['pair_id'].split('/')[-1].replace('_', '/')} | {q['group'].split('/')[-1][:8]} | {q['distances']['A']:.6f} | {q['distances']['B']:.6f} | {q['distances']['B']-q['distances']['A']:+.6f} | {q['change']} |" for q in questions]
    controls_table = [f"| {names[c]} | {d['label_consistent']}/{d['questions']} | {d['numbers_consistent']}/{d['questions']} | {d['both_correct']}/{d['questions']} |"
                      for c, d in diagnostics['gate']['consistency'].items()]
    cost_table = []
    for name, report in [('新增 CDK2/cyclin A 原生多链', native), ('新增四组入口距离', gate)]:
        a = report['accounting']
        cost_table.append(f"| {name} | {report['job']} | {a[2]}/{a[3]} | {report['actual_generations']} | {a[4]} | {a[5]} | {report['allocated_cpu_hours']:.4f} | {a[7]} |")
    total_new_cpu = native['allocated_cpu_hours'] + gate['allocated_cpu_hours']
    native_audit = native['native_official_input_audit']['pairs'][0]
    text = f'''# 原方案实验状态与本轮补齐结果：2026-11-18

**已通过已登录的算力中心侧边栏取回两项作业的全部 176 条回答，完成远端／本地 SHA-256、ZIP CRC、请求与运行配置、原始输出 token 重解码及冻结评分。没有缺失回答。** 99 条来自新增异源复合物原生 LLM，77 条来自四个新分组的入口距离问答。原生路径运行合格，但回答格式不合格；新入口面板直接坐标完整正确 0/7，测得事实 4/7。低分保留，不能把运行成功写成能力达标。

严格口袋新家族盲测仍未补齐；新增开发数据已准入 2 对／16 题，开发资源合计 **59 对／622 题／17 组**，仍未达到原方案 100–300 对的扩展目标。E6 四组训练早已实跑完成，本轮没有新增训练。本版沿用原 E1–E6，不合并接触、入口距离、严格口袋和界面成绩。

原研究方案及分节讲解未改动。原方案 SHA-256：`{sha256(original)}`；讲解副本 SHA-256：`{sha256(guide)}`。这是八周任务清单的进度核验，不表示已经实现全部科学目标，也不表示实际用时恰好八周。用户授权 AI 复核，人工专家签字数仍为 0。

## 1. 已取回的真实模型实验

| 实验 | 独立题目／分组 | 实际生成 | 完整性与评分状态 | 主要结果 |
|---|---|---:|---|---|
| CDK2/cyclin A 新异源复合物 | 9 题／1 个新增原生面板家族 | 99/99 | 已取回、重解码、评分 | 严格 JSON 0/99；完整正确 0/99 |
| 新入口距离面板 | 7 题／4 个新分组 | 77/77 | 已取回、重解码、评分 | 双态坐标 0/7；测得事实 4/7 |
| 入口距离的完整原生结构输入补充 | 1 题／1 组；来自旧八题 | 11/11 | 已取回、评分 | 严格 JSON 0/11；完整正确 0/11 |

第三项为作业 20561722，已于 11 月 17 日 23:54:05 结束。它是旧八题中唯一符合完整 N/CA/C/O 主链要求的 4JZ1/1EAW，241 个残基；不是 11 道独立题，也不是新增的多链复合物。其余七题不因补原子或截链而冒充可适用输入。[原生入口结果](../../review/native_aperture_20261117/scored_summary.json)

前一版的 267 条终局回答也已完成，其中自主工具有额外中间生成，因此实际生成 283 次。按文件清点，上版加本版三个批次为 454 条终局回答、470 次实际生成；**这些数量不用于合并准确率或计算独立样本量**。[上版完整结果](FOLLOWUP_RESULTS_20261117.md)

### 新异源复合物的原生多链路径

1FVV/1FIN 的两态均保留 CDK2（298 残基）与 cyclin A（260 残基），完整伙伴序列一致，共 558 残基。采用固定的官方原生编码器、融合和 LLM 权重，完整多链共同输入，没有截链、填补主链或退化成仅序列输入。9 题含接触形成、保持接触、保持非接触各 3 题，没有自然接触丢失题。

11 条件为单态 A、单态 B、双态、逐题序列、事实、缺失 B、交换、A/A、SE(3)、重编号及匿名编号。CPU FP32、贪心生成、4096 输入上限、256 输出上限。运行时输入审计再次通过：两个状态特征确实不同；重编号／匿名编号投影误差为 0；SE(3) 原始／投影最大差分别为 {native_audit['se3_raw_difference']:.8g}／{native_audit['se3_projected_difference']:.8g}，低于冻结的 0.002 容差。

99 条输出全部无法按冻结严格 JSON 规则解析，81 条达到 256 token 上限；事实与缺失条件合计 18 条没有达到上限，同样未通过。标准答案最长 91 token，能够放入原预算。结果保留为**当前提示、模型及预算下端到端回答失败**，不能单独定位为编码器信息丢失，也不能把条件 MAE 写成 0 Å；没有有效数值时 MAE 不可估计。

该复合物与既有四个原生面板家族通过 CATH/Pfam 与 MMseqs 检查后分离，原生面板增至 **5 个家族，其中 3 个为异源复合物面板**。其 CATH 家族已经存在于更早的项目数据，故不称全项目未见家族盲测；也未声称排除了模型预训练污染。这里的合格指完整输入及运行路径，未指问答能力合格。

[原始回答包](../../review/native_cdk2_exact_partners_20261117/received/cdk17_results.zip) · [传输回执](../../review/native_cdk2_exact_partners_20261117/received/transfer_receipt.json) · [逐题评分](../../review/native_cdk2_exact_partners_20261117/per_request.jsonl) · [分项汇总](../../review/native_cdk2_exact_partners_20261117/scored_summary.json) · [家族独立性](../../review/native_cdk2_exact_partners_20261117/family_independence_audit.json) · [失败及控制诊断](../../review/native_cdk2_exact_partners_20261117/diagnostics_20261118.json)

### 新入口距离面板的结果

在 1066 个已筛查规格中，229 个具有固定入口片段，94 个满足本批坐标条件；按预先冻结的家族／方向分层规则选出 7 题、4 个分组。这四组与旧面板六组分离，合计 15 题／10 组，含 10 道自然稳定、4 道距离减小、1 道距离增大。先前接触开发门控题和本面板不叠加作独立家族数。

入口定义沿用固定配体周围两片 Cα 的质心距离。两态完整聚合物化学序列相同，查询原子均已解析；共同 Cα 覆盖至少 80%，全局刚体对齐 RMSD 至少 0.25 Å。自然稳定要求绝对距离差不超过 0.25 Å，改变要求超过 0.5 Å。直接坐标提示包含所需固定片段的 Cα，**不是全原子口袋输入，也不是文献已验证的功能门控**。

| A/B 结构 | 分组缩写 | A（Å） | B（Å） | B−A（Å） | 真值 |
|---|---|---:|---:|---:|---|
{chr(10).join(question_table)}

4AGM/2J1X 的变化仅比 0.5 Å 边界多约 0.000563 Å，应保留这一敏感性限制。事后描述性检查把改变题纳入边界提高到 0.6 Å 后，保留 6 题，双态完整正确仍 0/6、事实完整正确 3/6；原 7 题主结果及标签不变。此检查不是新盲测或模型重跑。[边界敏感性](../../review/completion_20261118/gate_margin_sensitivity.json)

Qwen3.5-9B 的模型修订、提示模板、512 输出 token、batch 8、CPU FP32、贪心生成均在请求冻结时确定。77 条输入 token 哈希及输出重解码全部吻合，0 条达到输出上限。逐题匹配序列、重编号及匿名化控制均已实际运行。

| 条件 | 严格 JSON | 字段合格 | 变化／应否拒答正确 | 必需距离正确 | 完整回答正确 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(gate_table)}

两次单态均正确为已有输出的配对统计，不增加生成次数。序列／缺失条件只检验正确拒答及仍可见的证据，不算从序列预测几何。缺失 B 的 7 条虽都给出“证据不足”，但省略 A 态应报告的数值／证据字段，完整正确为 0；人工 A/A 的变化标签都正确，但两态距离证据不正确，不能算自然稳定成功。事实条件两条 JSON 失败、五条数值正确，其中四条完整正确。

双态坐标在自然稳定子集的变化标签为 1/4、自然改变为 1/3；两子集完整正确均为 0。固定分母下，变化类别 balanced accuracy 为 0.25，真值出现类别 macro-F1 为 0.2444。双态坐标的有限距离覆盖 14/14，条件距离 MAE 为 5.3188 Å、距离变化 MAE 为 0.8222 Å。事实条件只有 10/14 个有限距离，条件 MAE 约 0.0000256 Å；未输出字段不从固定正确率分母移除。

| 控制相对原双态 | 标签一致 | 两态数值均一致 | 前后均完整正确 |
|---|---:|---:|---:|
{chr(10).join(controls_table)}

数值一致使用原 0.5 Å 容差，交换先对调两态并转换方向；这是标签／数值一致性，未冒充见证原子完全一致。四组样本只给描述性统计，不给可靠的跨家族泛化区间。固定工具流程真实执行 14 次测量、7/7 正确，但本七题尚未运行新的 LLM 自主工具、27B 或 Fold2Reason 同题批次；旧八题的这些对照已完成，不能把旧成绩填入新七题。

[原始回答包](../../review/cryptobank_aperture_20261118/received/ca18_results.zip) · [传输回执](../../review/cryptobank_aperture_20261118/received/transfer_receipt.json) · [逐题评分](../../review/cryptobank_aperture_20261118/per_request.jsonl) · [分条件汇总](../../review/cryptobank_aperture_20261118/scored_summary.json) · [数值、失败与控制诊断](../../review/cryptobank_aperture_20261118/diagnostics_20261118.json)

## 2. 严格口袋：筛查已推进，盲测仍缺合格样本

沿用原固定入口、重原子完整性、化学组分字典、局部／全局对齐、所有目标装配、网格／探针与独立 Monte Carlo 方向规则；未放宽阈值、补侧链或把外部 cryptic 注释直接用作答案。

| 本轮批次 | 冻结候选规格 | 完成严格前置几何筛查 | 新严格阳性 |
|---|---:|---:|---:|
| CryptoBank 首批 | 162 | 54 | 0 |
| 同一元数据池剩余 | 1560 | 996 | 0 |
| 高分辨率扩展 | 348 | 16 | 0 |
| 新参考位点的精确构建体扩展 | 59 | 50 | 0 |

首两批覆盖元数据预筛选得到的全部 1722 规格。高分辨率批从更大来源池抽取 71 个 accession 的 348 规格，未声称穷尽其余所有结构。新参考扩展在进一步排除已用家族后仅 EED 家族的 3 个参考位点通过自身完整性检查；自配对检查不是新开闭标签，50 个新规格仍均未严格通过。

四批经物理规格哈希去重为 **1116 个规格、355 个无序 PDB 对、13 种 CATH 域注释组合**。这里的 355 是本批结构对数量，与早期 355 个采样键不是同一口径；域组合也不能直接当作独立家族。1116 个均在前置条件停止，本批新增完整敏感性网格测量为 0，不能写成 1116 次全条件口袋测量。

排除原因：630 个无法唯一确定目标链关联配体，248 个局部重原子不完整／模糊，96 个入口 Cα 缺失，83 个配体原子模糊，36 个配体重原子与 CCD 不一致，19 个入口变化未过固定边界，3 个局部锚点不足，1 个化学序列不同。原 O80 字典并发读写失败已复算为局部原子不完整，保留旧记录及单独技术恢复回执。另一个高分辨率来源 9CKN 再请求官方元数据仍返回空，保留为来源未解决，未当作几何阴性。

既有严格口袋仍为 **4 对／3 个保守家族、24 条模型问答**；新增严格家族隔离盲测模型题仍为 **0**。新入口距离题不能填补此项。家族排除采用“所有已暴露历史家族”这一保守准则，强于原文只要求训练／开发与测试分离；这是已声明的研究选择，不是原 MD 额外强制条款。零阳性说明本批在这些规则下没有准入样本，不说明其它公开结构不可能满足条件。

[汇总及去重哈希](../../review/completion_20261118/strict_screen_aggregate.json) · [CryptoBank 首批](../../review/cryptobank_pocket_20261117/summary.json) · [剩余批技术恢复](../../review/cryptobank_remainder_20261117/technical_recovery/reconciled_cases.jsonl) · [高分辨率结果](../../review/cryptobank_high_resolution_20261117/summary.json) · [参考扩展结果](../../review/strict_reference_extension_20261118/summary.json) · [9CKN 重试](../../review/cryptobank_high_resolution_20261117/metadata_recovery.json)

## 3. 开发集补充与正式准入

从 14674 个归档元数据条目整理后有 710 个可采样 accession，冻结 SHA 顺序前 240 个、共 480 个配对规格。保持既有接触配置、精确构建体序列、独立解析器、查询端点质量与确定性控制；没有用模型答对与否选样。本批保守排除所有既有家族、两批入口面板、五个原生家族及预留口袋参考家族，强于 MD 的测试家族隔离要求。

初次有 98 个规格通过域覆盖，官方 ECOD 同源域检查后剩 19 个规格／9 个 accession。另 3 个初次网络失败规格已恢复元数据、通过 CATH 覆盖，但全部因官方 ECOD 与历史家族重叠排除。因此不再把这 3 个计为仍在等待的网络问题，也不加作新的独立筛查样本。

19 个候选中实际检查 18 个，另一个因同一 accession 已准入而按协议跳过：2 对准入，3 个因化学修饰／非标准聚合物排除，13 个无清晰接触变化。新增数据为：

| 结构对 | accession | CATH | 官方 ECOD H 组 | 合格题 |
|---|---|---|---|---:|
| 4H5X/4H71 | P53350 | 3.30.1120.30 | 292.2 | 8 |
| 1SVJ/2A29 | P03960 | 3.40.1110.10 | 267.1 | 8 |

第二对为已沉积 NMR 结构，本批只使用各文件现有的单模型坐标，不推断动力学。两对均同时有改变题与稳定题，共 16 题通过独立几何及端点质量，368 项确定性控制全部通过；最大独立距离差 {dev['max_independent_distance_error_A']:.5g} Å。域信息与冻结 MMseqs 阈值支持两组彼此及与历史集合分离。

已写入单独 `development_only` 准入清单、无答案问题文件、私有真值及哈希锁。合计可用开发资源为 **59 对、622 题、17 组**，距 100 对仍差 **41 对**。历史 E6 的 57 对训练／验证来源、模型权重及成绩不变；新增 16 题没有训练更新或模型生成，不能称已经在扩大后的开发集上训练。

[准入结果](../../review/development_extension_20261118/admission_summary.json) · [新划分](../../datasets/development_extension_20261118/splits/development_admission_20261118.jsonl) · [无答案问题](../../datasets/development_extension_20261118/questions/development_questions_20261118.jsonl) · [数据哈希锁](../../review/development_extension_20261118/admission.lock.json) · [网络失败恢复后的最终排除](../../review/development_metadata_recovery_20261118/recovery_summary.json)

## 4. E1–E6 按原定义验收

| 原实验 | 已完成的实跑证据 | 仍缺／不达标与解释边界 |
|---|---|---|
| E1 核心能力 | 接触主留出 223 对、2006 题、132 组；9B 4012 个单态输出及 27B、Prot2Chat 子集。接触变化排序、合取、界面角度／计数等 298 条已评分。本版新增原生多链 99 条、入口 77 条及原生入口 11 条均完整评分 | 严格新口袋家族盲测仍 0；原生回答未达格式／证据要求。接触规模不能外推口袋和界面 |
| E2 输入消融 | 主集序列、坐标、替代构象、事实；新增 7 题和 9 题的逐题匹配序列、单态／双态、事实及缺失控制均实跑 | 新入口原生完整输入仅旧八题中的 1 题可适用；事实正确不等于从原始结构算对 |
| E3 必要对照 | 交换、SE(3)、重编号、匿名化及 A/A；新增四组有自然稳定与两个变化方向；原生 CDK2 输入不变性审计通过 | 原生输出无可比的有效 JSON；一致性不能代替正确性。功能门控证据和更多独立自然样本仍有限 |
| E4 工具作用 | 既有直接／固定流程／真实 agent 对照（历史 103 次工具调用）；旧八题新增 agent 7/8、16 次真实调用，固定流程 8/8。新七题固定流程 7/7、14 次测量 | 新七题的自主 agent、27B、Fold2Reason 同题扩展未跑。离线几何与 facts 输入不计自主调用 |
| E5 表示瓶颈 | ESM3／DPLM2 表示、固定探针和重建；学习曲线 180 次拟合；原生完整多链 LLM 面板现有 5 个家族，含 3 个异源复合物面板 | 原生全链路径已跑通，不再列为“尚无生成”；格式失败不能单独归咎于编码器，广泛跨家族能力仍无支持 |
| E6 迁移与改进 | 四组（单态、配对、配对＋不变性、配对＋证据）×3 种子；768 次更新、2912 条评测全部完成。另有现成 Fold2Reason 同题推理 | 64 题／32 组诊断设置未显示稳定改善，是已完成负结果。本轮无重训；严格新口袋家族外迁移仍无准入测试数据 |

E6 既有完整证据正确率：基础模型 3.13%；单态 1.04±0.90%，配对 2.08±0.90%，配对＋不变性 1.56±0.00%，配对＋证据 1.56±0.00%。各组全部种子已保留，不以补缺为由筛选成功重跑。[E6 原始完整报告](../remaining_experiments_20261113/REPORT_20261114.md) · [组合题 298 条](COMPOSITIONAL_RESULTS_20261115.md) · [旧八题强基线／工具结果](FOLLOWUP_RESULTS_20261117.md)

## 5. 原八周任务做了哪些

| 原阶段 | 已完成 | 仍缺／本版限制 |
|---|---|---|
| 第 1 周：来源与先导集 | 文献与来源、精确构建体、原子映射、候选及排除记录；新增多链与口袋来源筛查 | 严格口袋独立家族少，新家族盲测未获得准入样本 |
| 第 2 周：标签和独立复算 | 接触、入口距离、口袋与界面几何；本版 1116 个严格前置筛查、7 个入口题与 16 个新开发题 | 未把前置筛查记成全网格测量；功能开闭标签覆盖不足 |
| 第 3 周：模型接入与控制 | 通用、专用、工具、原生路径；五个原生家族及新增逐题对照的真实生成 | 输入／运行合格与模型答案合格分别记录 |
| 第 4 周：冻结划分及题目 | 主集划分、请求哈希、私有真值、家族排除；新开发数据单独准入 | 开发集 59 对仍低于扩展目标；严格口袋盲测题集仍为空 |
| 第 5 周：主评测与工具实验 | 既有主表及组合题；本版 99＋77＋11 全部取回评分，旧八题强基线与自主工具已完成 | 新七题的完整强基线／自主工具矩阵尚未运行；不能用旧题结果替代 |
| 第 6 周：表示诊断 | 表示／探针／重建、学习曲线、完整原生多链端到端实跑 | 多链小面板与格式失败不足以定位全部瓶颈 |
| 第 7 周：训练消融与复核 | E6 四组×三种子、AI 复核、独立几何、输出与控制审计 | 新严格家族迁移未验证；没有人工专家签审，不伪装为人工审核 |
| 第 8 周：整理和复现 | 原始归档、哈希、评分、数据卡／复现脚本与本报告 | 尚未形成覆盖所有科学目标的最终发布／投稿版本；本轮未执行对外发布 |

原文将 E1–E4 设为最小完整研究，E5–E6 依资源扩展；当前已运行的扩展不能替代严格口袋缺项。MD 轨迹 50–100 蛋白、视觉轨等是可选扩展，未记为已做，也未另加为本轮强制验收条件。

## 6. 结束时间、成本及复现

| 作业内容 | 作业号 | 状态／退出码 | 回答数 | 运行秒 | 分配核数 | CPU 核时 | 结束时间（中心当地时间） |
|---|---|---|---:|---:|---:|---:|---|
{chr(10).join(cost_table)}

两项新归档合计 **{total_new_cpu:.4f} CPU 核时、0 GPU 小时**。另原生入口 11 条为 4.9733 CPU 核时，三批合计 {total_new_cpu + aperture_native['allocated_cpu_hours']:.4f} CPU 核时。只统计实际 Slurm 分配，不重复相加 `.batch`／`.extern`；这不是货币账单，也未纳入所有历史作业。CDK2 输入／输出 token 为 145832／20979，新入口为 62479／12357。未调用付费 API。

两包分别为 120200／83973 字节，SHA-256 为：

- CDK2：`{native['source_archive_sha256']}`。
- 新入口：`{gate['source_archive_sha256']}`。

新入口普通下载没有完成落盘；改由同一已登录侧边栏的文件预览读取远端原 ZIP 的 base64 编码，解码后原大小、SHA-256 和所有 ZIP CRC 均一致。未修改浏览器安全设置，也未修改原始模型输出。

在仓库根目录复算当前评分与报告（不生成、不训练）：

```powershell
./.encoder_venv/Scripts/python.exe -m evaluation.score_panels_20261118 cdk review/native_cdk2_exact_partners_20261117/received/cdk17_results.zip --sha256 {native['source_archive_sha256']}
./.encoder_venv/Scripts/python.exe -m evaluation.score_panels_20261118 gate review/cryptobank_aperture_20261118/received/ca18_results.zip --sha256 {gate['source_archive_sha256']}
./.encoder_venv/Scripts/python.exe -m evaluation.finish_followup_20261118
./.encoder_venv/Scripts/python.exe -m evaluation.report_status_20261118
```

首次重建开发批次用 `evaluation.development_extension_20261118` 的 `select`、`qualify`、`generate` 三步；源代码与冻结候选保留。需要在线重新拉元数据的技术恢复另用 `evaluation.development_metadata_recovery_20261118`。已冻结分组不随元数据更新静默覆盖。

本版的明确缺项是：**严格口袋新增独立家族与隔离盲测、足量的训练／开发构象对、覆盖更广且功能证据充分的门控／界面验证，以及新七题尚未运行的强基线与自主工具同题扩展。** 原生多链运行路径、逐题控制和 E6 训练均已有真实实验；它们的低分、有限家族覆盖与缺失实验分别记录。

![侧边栏远端完成与原始归档哈希](../../review/followup_20261117/remote_completed_20261118.png)
'''
    from evaluation.report_extensions_20261118 import extend, reconcile_completion
    text = extend(text)
    reconcile_completion()
    latest_dev = ROOT / 'review/development_remaining_admission_20261118/admission_summary.json'
    if latest_dev.exists():
        dev = load(latest_dev)
    matched = ROOT / 'review/aperture_matched_extension_20261118/scored_summary.json'
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text, encoding='utf-8')
    # Resolve all local Markdown targets so the delivered report has no broken file links.
    linked = {}
    for target in re.findall(r'\]\(([^)]+)\)', text):
        if '://' in target:
            continue
        path = (DOC.parent / target).resolve()
        assert path.exists(), str(path)
        if path.is_file():
            linked[path.relative_to(ROOT).as_posix()] = sha256(path)
    inputs = dict(linked)
    inputs.update({original.relative_to(ROOT).as_posix(): sha256(original),
                   guide.relative_to(ROOT).as_posix(): sha256(guide),
                   'evaluation/report_status_20261118.py': sha256(__file__),
                   'evaluation/finish_followup_20261118.py': sha256(ROOT / 'evaluation/finish_followup_20261118.py'),
                   'evaluation/score_panels_20261118.py': sha256(ROOT / 'evaluation/score_panels_20261118.py')})
    for name in ['report_extensions_20261118.py', 'score_aperture_matched_20261118.py',
                 'aperture_matched_extension_20261118.py', 'strict_screen_closure_20261118.py',
                 'admit_development_remaining_20261118.py', 'development_remaining_20261118.py',
                 'development_remaining_recovery_20261118.py', 'resume_development_remaining_20261118.py',
                 'strict_resolution_remaining_20261118.py', 'strict_resolution_recovery_20261118.py',
                 'strict_test_family_extension_20261118.py', 'development_scoped_extension_20261118.py']:
        p = ROOT / 'evaluation' / name
        inputs[p.relative_to(ROOT).as_posix()] = sha256(p)
    p = OUT / 'completion_summary.json'
    inputs[p.relative_to(ROOT).as_posix()] = sha256(p)
    dump(OUT / 'new_reproduction_scripts.json', {p:h for p,h in inputs.items() if p.startswith('evaluation/')})
    dump(OUT / 'report_manifest.json', dict(
        verified_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        report=DOC.relative_to(ROOT).as_posix(), report_sha256=sha256(DOC),
        files=inputs, source_MD_unchanged=True, all_report_links_exist=True,
        all_original_goals_complete=False, received_scored_new_job_responses=176 + (161 if matched.exists() else 0),
        current_development_pairs=dev['combined_available_pairs'],
        current_development_questions=dev['combined_available_questions'],
        initial_development_metadata_errors_resolved=recovery['still_unresolved']==0,
        strict_new_family_blind_questions=screening['new_strict_blind_model_questions']))
    print(dict(report=str(DOC), sha256=sha256(DOC), linked_files=len(linked)))


if __name__ == '__main__':
    main()
