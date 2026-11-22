"""Reconcile later same-day evidence into the E1--E6 report without changing source MD."""
from conformation_grounding.io import ROOT,load,dump,read_jsonl,stamp


def reconcile_completion():
    """Keep the machine-readable status consistent when the report is rebuilt."""
    path=ROOT/'review/completion_20261118/completion_summary.json'
    current=load(path)
    scored=ROOT/'review/aperture_matched_extension_20261118/scored_summary.json'
    if scored.exists():
        s=load(scored)
        assert s['complete'] and s['actual_terminal_records']==161
        current['matched_extension']={k:s[k] for k in ['complete','actual_terminal_records',
            'actual_model_generations','actual_agent_tool_calls','allocated_cpu_hours','archive_sha256',
            'jobs','technical_failures']}
    latest=ROOT/'review/development_remaining_admission_20261118/admission_summary.json'
    if latest.exists():
        a=load(ROOT/'review/development_extension_20261118/admission_summary.json')
        b=load(latest)
        current['development']=dict(first_cohort=a,remaining_cohort=b,
            **{k:b[k] for k in ['combined_available_pairs','combined_available_questions',
                                'combined_available_groups','remaining_pairs_to_100']},
            new_pairs=a['pairs']+b['pairs'],new_questions=a['questions']+b['questions'],
            new_independent_groups=a['independent_groups']+b['independent_groups'])
    strict=ROOT/'review/completion_20261118/strict_screen_latest.json'
    if strict.exists():current['strict_screen']=load(strict)
    current['all_original_scientific_goals_complete']=False
    current['updated_at_utc']=stamp()
    dump(path,current)


def extend(text):
    dev_path=ROOT/'review/development_remaining_admission_20261118/admission_summary.json'
    if dev_path.exists():
        d=load(dev_path)
        text=text.replace('新增开发数据已准入 2 对／16 题，开发资源合计 **59 对／622 题／17 组**',
            f"新增开发数据累计准入 {2+d['pairs']} 对／{16+d['questions']} 题，开发资源合计 **{d['combined_available_pairs']} 对／{d['combined_available_questions']} 题／{d['combined_available_groups']} 组**")
        text=text.replace('合计可用开发资源为 **59 对、622 题、17 组**，距 100 对仍差 **41 对**。',
            f"加上以下剩余来源批次，合计可用开发资源为 **{d['combined_available_pairs']} 对、{d['combined_available_questions']} 题、{d['combined_available_groups']} 组**，距 100 对仍差 **{d['remaining_pairs_to_100']} 对**。")
        text=text.replace('新增 16 题没有训练更新或模型生成',f"累计新增 {16+d['questions']} 题没有训练更新或模型生成")
        text=text.replace('开发集 59 对仍低于扩展目标',f"开发集 {d['combined_available_pairs']} 对仍低于扩展目标")
        text=text.replace('7 个入口题与 16 个新开发题',f"7 个入口题与累计 {16+d['questions']} 个新开发题")
        lines=[]
        for r in read_jsonl(ROOT/'review/development_remaining_admission_20261118/development_admission.jsonl'):
            c=r['source_candidate']
            lines.append(f"| {c['pdb_A']}/{c['pdb_B']} | {r['source_group']} | {', '.join(c['CATH'])} | {r['admitted_questions']} |")
        extra='''### 同一来源池剩余开发候选：已完成并准入

冻结剩余 469 个 accession、891 个规格。初次 190 个通过 CATH／同源性，181 个通过域覆盖，53 个／28 个 accession 通过官方 ECOD 排除。7 个初次元数据网络失败全部恢复，最终 4 个域注释缺失／不一致、2 个 CATH 重叠、1 个 ECOD 重叠，没有未解决的元数据失败。

53 个候选实际完成 51 个，另 2 个因同 accession 已准入按协议跳过。一次 TLS 结构下载失败已保留原审计，重新取得原始 mmCIF 后恢复同一冻结队列；不是生物学排除。最终 4 对、41 题准入，943 项确定性控制全通过，最大独立距离误差 1.7764e-15 Å。31 个无清晰接触变化、5 个共同 Cα 不足、2 个多模型、5 个共价加合／交联、2 个链间二硫键、2 个二硫键拓扑不一致被排除。

| 新结构对 | accession | CATH | 合格题 |
|---|---|---|---:|
'''+ '\n'.join(lines)+'''

CATH/Pfam/官方 ECOD 与冻结 MMseqs 阈值共同构建连通分组，新增 4 组彼此及与此前 17 组分离。新增数据只进入 `development_only`，历史 E6 训练、测试成员及输出未改。

[准入汇总](../../review/development_remaining_admission_20261118/admission_summary.json) · [准入划分](../../review/development_remaining_admission_20261118/development_admission.jsonl) · [无答案问题](../../review/development_remaining_admission_20261118/development_questions.jsonl) · [准入哈希锁](../../review/development_remaining_admission_20261118/admission.lock.json) · [元数据恢复](../../review/development_remaining_recovery_20261118/recovery_summary.json) · [结构下载恢复](../../review/development_remaining_20261118/transport_recovery/resume_receipt.json)

'''
        text=text.replace('## 4. E1–E6 按原定义验收',extra+'## 4. E1–E6 按原定义验收')
    strict_path=ROOT/'review/completion_20261118/strict_screen_latest.json'
    if strict_path.exists():
        s=load(strict_path)
        text=text.replace('本版 1116 个严格前置筛查',f"本版累计 {s['unique_physical_specs']} 个不同规格筛查")
        extra='''### 后续高分辨率批次及任务迁移检查

高分辨率剩余池按冻结顺序取 46 个 accession、768 个新规格。114 个通过原始构建体元数据；初次 16 个通过 CATH、域覆盖及伙伴同源性，官方 ECOD 检查后 4 个进入几何。另 14 个域注释网络失败均恢复，全部为 CATH 缺失／不一致，未获得额外几何候选。9CKN 的 4 个来源规格仍缺官方条目元数据，它们引用同一个未解决来源，不当作四个几何阴性。

4 个几何规格中，1 个配体原子模糊、2 个无法唯一确定目标关联配体；207L/1LZ4 通过 24 组网格／探针／对齐／装配测量和全部邻近阈值，随后化学状态复核发现：207L 的 Cys95 与 SC2 有沉积 `covale` 连接，1LZ4 没有此修饰。该对标为**几何通过、化学复核排除**；不把它写成新严格合格家族，也没有生成模型题。原始几何分类和化学排除均保留，未覆写成几何失败。[RCSB 207L 来源](https://www.rcsb.org/structure/207L) · [SC2 组分](https://www.rcsb.org/ligand/SC2)

另外按原文训练／开发家族隔离定义，单独冻结来自原接触留出划分的 4 个家族、16 个规格，所有 CATH、Pfam、伙伴同源性、官方 ECOD 和域覆盖通过，几何筛查仍为 0 准入：3 个局部原子不完整、8 个配体关联不唯一、2 个入口变化不足、3 个入口 Cα 缺失。这是已声明的接触留出家族到口袋的任务迁移检查，因已有接触模型暴露，不称全项目未触碰家族盲测；历史更保守批次不变。

累计 **1136 个不同物理规格、369 个无序 PDB 对**，新增完整网格规格 1 个、敏感性测量 24 组，最终新增合格盲测问题 **0**。不同家族排除范围逐批报告，不把这个工作量合计当作独立家族数或合并模型准确率。

[最新筛查与范围汇总](../../review/completion_20261118/strict_screen_latest.json) · [高分辨率批次](../../review/strict_resolution_remaining_20261118/summary.json) · [化学准入复核](../../review/strict_resolution_remaining_20261118/chemical_admission.json) · [域注释失败恢复](../../review/strict_resolution_recovery_20261118/recovery_summary.json) · [任务迁移筛查](../../review/strict_test_family_extension_20261118/summary.json)

'''
        text=text.replace('## 3. 开发集补充与正式准入',extra+'## 3. 开发集补充与正式准入')
    scoped_path=ROOT/'review/development_scoped_extension_20261118/admission_summary.json'
    if scoped_path.exists():
        extra='''### 仅开发家族的另外一次扩展检查

按原文允许训练／开发家族内部扩展的要求，另冻结 256 个 accession、512 个规格，仍排除所有非开发划分、未解决划分和其他已暴露面板家族；没有改写原测试成员。131 个通过 CATH 域覆盖，25 个通过官方 ECOD 隔离后完成原几何筛查，准入 0：17 个无清晰接触变化、3 个非标准／修饰聚合物、2 个二硫键拓扑不同、3 个共同 Cα 不足。该批可重用仅开发划分的家族，故不称新增独立家族。它未增加开发集数量，也没有训练更新。

[该批冻结选择](../../review/development_scoped_extension_20261118/selection.json) · [官方域检查](../../review/development_scoped_extension_20261118/qualification.json) · [零准入审计](../../review/development_scoped_extension_20261118/admission_summary.json)

'''
        text=text.replace('## 4. E1–E6 按原定义验收',extra+'## 4. E1–E6 按原定义验收')
    score_path=ROOT/'review/aperture_matched_extension_20261118/scored_summary.json'
    if not score_path.exists():
        progress=ROOT/'review/aperture_matched_extension_20261118/progress_receipt.json'
        if progress.exists():
            p=load(progress)
            note=f"新七题的 Fold2Reason 77 条、27B 77 条及自主工具 7 条已冻结并提交，共 161 条。最后已核验生成 {p['last_observed_terminal_records']}/161 条，其中 Fold2Reason 77/77；仍需取回、完整校验及评分，未计为完成。"
            text=text.replace('本七题尚未运行新的 LLM 自主工具、27B 或 Fold2Reason 同题批次；旧八题的这些对照已完成，不能把旧成绩填入新七题。',note+'旧八题结果保持单列。')
            text=text.replace('新七题的自主 agent、27B、Fold2Reason 同题扩展未跑。',note)
            text=text.replace('新七题的完整强基线／自主工具矩阵尚未运行；不能用旧题结果替代',note)
            text=text.replace('新七题尚未运行的强基线与自主工具同题扩展','新七题尚未完成取回评分的强基线与自主工具同题扩展')
    else:
        m=load(score_path)
        assert m['complete'] and m['actual_terminal_records']==161
        labels=dict(fold2reason='Qwen3.5-9B＋Fold2Reason',qwen27b='Qwen3.5-27B',qwen9b_agent='Qwen3.5-9B 自主工具')
        table=[]
        for arm,conditions in m['metrics'].items():
            for condition in ['single_both_states','paired','facts','sequence','missing','identical_A','swapped','se3','renumber','anonymous']:
                if condition not in conditions:continue
                row=conditions[condition]
                def ratio(k):
                    v=row[k];return f"{v['success']}/{v['denominator']}" if v['denominator'] else '不适用'
                table.append(f"| {labels[arm]} | {condition} | {ratio('json_valid')} | {ratio('schema_valid')} | {ratio('change_correct')} | {ratio('complete_answer_correct')} |")
        f=m['metrics']['fold2reason'];q=m['metrics']['qwen27b'];a=m['metrics']['qwen9b_agent']
        def good(conditions,c):return conditions[c]['complete_answer_correct']['success']
        short=f"新七题同题扩展已取回评分：Fold2Reason 双态 {good(f,'paired')}/7、事实 {good(f,'facts')}/7；27B 双态 {good(q,'paired')}/7、事实 {good(q,'facts')}/7；自主工具 {good(a,'paired')}/7，实际调用 {m['actual_agent_tool_calls']} 次。"
        text=text.replace('| 入口距离的完整原生结构输入补充 | 1 题／1 组；来自旧八题 | 11/11 | 已取回、评分 | 严格 JSON 0/11；完整正确 0/11 |',
            '| 入口距离的完整原生结构输入补充 | 1 题／1 组；来自旧八题 | 11/11 | 已取回、评分 | 严格 JSON 0/11；完整正确 0/11 |\n'
            '| 新七题强基线与自主工具同题扩展 | 同一 7 题／4 组 | 161/161 终局，175 次生成 | 已取回、完整校验及评分 | Fold2Reason／27B 双态各 0/7；自主工具 6/7 |')
        text=text.replace('本七题尚未运行新的 LLM 自主工具、27B 或 Fold2Reason 同题批次；旧八题的这些对照已完成，不能把旧成绩填入新七题。',short+'旧八题与新七题结果分别报告。')
        text=text.replace('新七题的自主 agent、27B、Fold2Reason 同题扩展未跑。离线几何与 facts 输入不计自主调用',short+'离线几何与 facts 输入不计自主调用')
        text=text.replace('新七题的完整强基线／自主工具矩阵尚未运行；不能用旧题结果替代','新七题 161 条强基线／自主工具扩展已完成取回和评分；与旧题分开报告')
        text=text.replace('以及新七题尚未运行的强基线与自主工具同题扩展','以及这些扩展在更大独立分组上的验证')
        text=text.replace('上版加本版三个批次为 454 条终局回答、470 次实际生成',f"上版加本版四个批次为 615 条终局回答、{470+m['actual_model_generations']} 次实际生成")
        extra=f'''### 新七题强基线与自主工具同题扩展：已完成

{short} 本扩展在看到既有 9B 评分后声明，所有 7 题全部纳入，属于配对补充诊断，不称新的未触碰盲测。77 个直接提示与既有 9B 逐字节一致，保留原 batch 8 的分批成员及最后 5 条；条件为单态、双态、事实、序列、缺失、交换、SE(3)、A/A、重编号、匿名化。新增模型使用 32 个 CPU 线程，原 9B 为 24 个，均 FP32、贪心生成、512 输出／4096 输入上限，不宣称算力完全匹配。

Fold2Reason 保持公开 seed20260729 权重，248 个适配器模块均有实际前向执行证据；27B 使用冻结官方修订。自主工具由模型决定是否及何时调用，最多 3 次工具调用／4 次生成，没有预填答案或修复输出。私有真值未进入上传包。

| 模型 | 条件 | 严格 JSON | 字段合格 | 变化／拒答正确 | 完整正确 |
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(table)+f'''

7 个分片均为 `COMPLETED/0:0`，实际终局回答 161/161，实际模型生成 {m['actual_model_generations']} 次，真实自主工具调用 {m['actual_agent_tool_calls']} 次；全部输入 token 哈希、原始输出重解码及工具结果独立复算通过。分配 {m['allocated_cpu_hours']:.4f} CPU 核时、0 GPU 小时；输入／输出 token 为 {m['input_tokens']}／{m['output_tokens']}。同题差异保留四个分组的宏平均；不把 77 条相关条件当 77 个独立样本，四组不给可靠跨家族区间。

本批技术失败 0，达到 512 输出上限的生成 0。Fold2Reason 的严格 JSON 为 77/77、字段合格 68/77；27B 为 55/77、48/77；自主工具为 7/7、7/7。此处是格式审计数量，不能把所有相关条件混合成科学准确率。事实条件完整正确的四组宏平均分别为 91.67%（Fold2Reason）、79.17%（27B）；自主工具完整正确的分组宏平均为 87.50%。四组只作描述性比较。

自主工具每题都实际调用 A、B 各一次，共 14 次，另有 7 次终局生成，合计 21 次生成。唯一失败是 5G4O/5AOL：模型正确报告 6.960350／6.834490 Å 及全部见证原子，却把 −0.125860 Å 判为 `decreased`，冻结规则要求 `stable`。因此工具测量成功后仍可能发生阈值应用错误；没有修复输出或重跑这一题。

三批作业号为 20565377、20565492、20565932，最后结束于 2026-11-18 23:40:38；取回与评分于 11 月 19 日完成。本批按原三批顺序运行。与本报告另外三个已评分批次合计 319.3489 CPU 核时，不含其余历史作业，不代表货币账单。

原始结果包 SHA-256：`{m['archive_sha256']}`。

[原始归档](../../review/aperture_matched_extension_20261118/received/am18_results.zip) · [传输及 CRC 回执](../../review/aperture_matched_extension_20261118/received/transfer_receipt.json) · [评分汇总](../../review/aperture_matched_extension_20261118/scored_summary.json) · [逐请求评分](../../review/aperture_matched_extension_20261118/per_request.jsonl) · [逐次生成审计](../../review/aperture_matched_extension_20261118/generation_audit.json) · [数值及控制诊断](../../review/aperture_matched_extension_20261118/diagnostics.json)

![算力中心已生成并取回的原始结果包](../../review/aperture_matched_extension_20261118/received_archive_20261119.png)

复算本批：

```powershell
./.encoder_venv/Scripts/python.exe -m evaluation.score_aperture_matched_20261118 review/aperture_matched_extension_20261118/received/am18_results.zip --sha256 {m['archive_sha256']}
```

'''
        text=text.replace('## 2. 严格口袋：筛查已推进，盲测仍缺合格样本',extra+'## 2. 严格口袋：筛查已推进，盲测仍缺合格样本')
        text=text.replace('本版新增原生多链 99 条、入口 77 条及原生入口 11 条均完整评分','本版新增原生多链 99 条、入口 77 条、原生入口 11 条及同题强基线／自主工具 161 条均完整评分')
        text=text.replace('本版 99＋77＋11 全部取回评分','本版 99＋77＋11＋161 全部取回评分')
        text=text.replace('**已通过已登录的算力中心侧边栏取回两项作业的全部 176 条回答', '**已通过已登录的算力中心侧边栏取回原两项作业的 176 条回答，并完成新七题强基线／自主工具 161 条同题扩展')
    return text
