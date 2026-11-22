"""Report verified completion separately from input preparation and negative results."""
from datetime import datetime
from zoneinfo import ZoneInfo
from conformation_grounding.io import ROOT,load,sha256,dump

DOC=ROOT/'docs/md_reaudit_20261114/FOLLOWUP_RESULTS_20261117.md'
def frac(m,key):
    v=m[key];return (str(v['success'])+'/'+str(v['denominator'])) if v['denominator'] else '—'
def main():
    base=ROOT/'review/followup_20261117';all_results=load(base/'summary.json') if (base/'summary.json').exists() else {'complete':False,'cohorts':{}}
    q=all_results['cohorts'].get('aperture_followup_20261117');n=all_results['cohorts'].get('native_extension_qa_20261117')
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    native_audit=load(ROOT/'review/native_pool_extension_20261117/family_independence_audit.json')
    pocket=load(ROOT/'review/pocket_other_chains_20261117/summary.json')
    recovery=load(ROOT/'review/pocket_metadata_recovery_20261117/summary.json')
    fixed=load(ROOT/'review/aperture_followup_20261117/fixed_tool_results.json')
    assert native_audit['passed'] and pocket['complete'] and fixed['complete']
    fixed_correct=sum(r['score']['complete_answer_correct'] for r in fixed['cases'])
    rows=[]
    for title,r in [('入口距离同题扩展',q),('新增原生多链家族',n)]:
        rows.append('| '+title+' | '+('尚无已验收快照' if r is None else str(r['actual_terminal_records'])+'/'+str(r['expected_cases'])+' 条已接收并评分')+' | '+('完整作业与结果已验收' if r and r['complete'] else '进行中，不计整体完成')+' |')
    metrics=[]
    for cohort,r in [('入口距离',q),('原生多链',n)]:
        if not r:continue
        for arm,conditions in r['metrics'].items():
            for c,m in conditions.items():
                expected=m['complete_answer_correct']['denominator'];missing=m['missing']['success']
                if missing or expected==0:
                    metrics.append(f'| {cohort} / {arm} | {c} | {expected-missing}/{expected} | 待齐 | 待齐 | 待齐 |')
                else:metrics.append(f'| {cohort} / {arm} | {c} | {expected}/{expected} | {frac(m,"json_valid")} | {frac(m,"change_correct")} | {frac(m,"complete_answer_correct")} |')
    jobs=[]
    for r in [q,n]:
        if r and r['slurm']:
            for line in r['slurm']['sacct'].splitlines():
                a=line.split('|');jobs.append('| '+' | '.join([a[1],a[0],a[2],a[3],a[4],a[5],a[6]])+' |')
    text=f'''# 原 MD 对照补实验：2026-11-17

更新时间：{stamp}。以下模型计数只依据已取回、核对远端 SHA-256 与 ZIP CRC、验证冻结包及逐题记录后的快照。**{'本批两组模型请求均已完成验收。' if all_results['complete'] else '本批模型实验仍在进行，不把上传、输入审查或提交作业记作实验完成。'}**

原研究方案及分节讲解保持原样。E1–E6 按原定义分列；入口几何距离、严格复合口袋标签、原生多链问答分别报告。既有负结果不改写、不筛选成功重跑。

| 本轮模型实验 | 已收到结果 | 验收状态 |
|---|---|---|
{chr(10).join(rows)}

本批最终验收为 **267 条终局回答、283 次模型生成、17 道不同问题**。入口 8 题／6 个保守分组产生 168 条终局回答，含 agent 的中间轮次共 184 次生成；原生 9 题／1 个家族产生 99 条。两批均无技术失败。原生数组 **20560301** 的三个分片全部正常退出（0:0），最后一项于 **2026-11-17 21:33:21** 完成。归档 398,978 字节、335 项，远端与本地 SHA-256 均为 `f0284f89fa426cf1a59dc9853eff055951080790ef690c54cbb4dac37a7c7598`。入口的 184 次生成输入哈希逐一重现；原生 135 个结构块（8 个不同输入文件）经另一解析器复算，最大距离误差 0.000005758 Å。
 
| 本批主要比较 | 双态／端到端完整正确 | 给出测得事实后完整正确 |
|---|---|---|
| Qwen3.5-9B（既有同题 512 对照） | 0/8 | 2/8 |
| Qwen3.5-27B | 0/8 | 7/8 |
| Qwen3.5-9B + Fold2Reason | 0/8 | 8/8 |
| Qwen3.5-9B 自主工具 | 7/8（16 次真实调用） | 不适用 |
| 固定测量流程 | 8/8（16 次确定性调用，无模型生成） | 不适用 |
| EvoLlama 原生双链 OMP decarboxylase | 0/9 | 0/9 |
 
原生 99/99 都有返回文本，严格 JSON、字段合规、完整正确均为 0/99；输入合格、输出不达标。仅序列条件的正确拒答也不等于有结构输入时的正确几何回答。由于入口只有 6 组、原生本批只有 1 组，不报跨家族置信区间。
 
[完整包与远端哈希回执](../../review/followup_20261117/received_complete/transfer_receipt.json) · [完整原始归档](../../review/followup_20261117/received_complete/followup_snapshot_20261117.zip) · [逐次输入哈希](../../review/followup_20261117/token_audit_f0284f89fa42.json) · [独立结构复算](../../review/followup_20261117/native_independent_input_audit.json) · [分条件诊断](../../review/followup_20261117/diagnostics.json)
 
## 已补完的本地检查

- 固定测量工具：八道原入口题全部实算，16 次工具调用，完整答案 **{fixed_correct}/8**。这不计入 LLM 生成或自主 agent 调用。
- 原生多链：1134 对未做过原生检查的候选全部登记。四对下载未决另行恢复，分别因长度、主链或装配不合格排除。唯一新通过者是 1DQW / 1DQX，酵母 OMP decarboxylase 同源二聚体，每态两条 267 残基链；完整 N/CA/C/O、534 个残基整体进入原生编码器。
- 家族核验：两态各链 CATH 3.20.20.70 覆盖100%，与既有三类原生面板作 MMseqs 全对全核验，无达到冻结阈值的跨家族边。新增原生面板家族1个，面板合计4个；该类已存在历史几何数据，**不作为全新家族盲测**。9题×11条件=99请求，状态见上表。
- 严格口袋：冻结199个其他作者链组合；80个因与既有或已暴露家族同源而排除，2个域注释缺失或不一致，117个／12个保守域集合进入完整性检查。新增严格阳性 **0**，没有新增模型题。117个失败为局部原子不完整或歧义33、无唯一相关配体41、配体 altloc 歧义15、配体重原子不完整12、完整化学序列不符5、入口 Cα 缺失11。未放宽阈值，未补原子。
- 先前57对候选涉及的15个缺失 RCSB 条目已重查：请求成功，但仍返回不可用条目，恢复0个；不将其当作生物学阴性或模型答错。

这里的199个链规格不是199对独立构象，更不是199个家族；1134对原生候选也不能计作1134个合格输入。

## 冻结的模型实验与同题结果

入口距离仍用原八题／六组（六个自然稳定题、两个减小题）：27B与Fold2Reason各72个原样提示，保留原输入排序及每批8个；9B另加16个重编号／匿名编号请求和8个真实自主调用请求，共168个终局请求。自主调用每题至多3次工具、4次模型生成，实际调用次数从轨迹统计。重编号为+100，匿名编号是确定性随机排列；原题本就没有蛋白名称，因此匿名对照只检查残基标识依赖。

所有 Qwen 直接回答预算512 tokens、CPU FP32、输入上限4096，不截断。168个标准答案全部经冻结评分器验收，最长458 tokens，另留 EOS；原生99个标准答案最长91 tokens，预算256，保守输入长度上界1770。评估标签仅在本地，上传包不包含私有答案。

完整性、格式和科学正确性分开统计；没有定义的指标用“—”表示。单态配对统计是由独立 A/B 调用组合，不能当作额外生成。

| 实验／模型 | 条件 | 已收到／应有 | 严格 JSON | 变化正确 | 完整答案正确 |
|---|---|---|---|---|---|
{chr(10).join(metrics)}

既有9B同题512批：双态完整0/8，准确事实2/8，逐题序列1/8，保留原始结果作为参照；不是本轮新生成。完整工具流程本轮8/8与这些直接模型条件分开报告。实际 agent 工具调用：{q['actual_agent_tool_calls'] if q else 0}次，均以远端轨迹为凭。

## 作业与结果链

原8任务数组被调度器以 QOSMaxSubmitJobPerUserLimit 拒绝，没有产生该数组作业。随后按0–2、3–5、6–7三批依次提交，最后提交原生0–2；全部沿用冻结请求、权重和生成参数。续交进程每60秒查状态、至多运行24小时，任一已有任务失败即停止后续提交。无 GPU、付费API或新增训练。

| 数组项 | 实际作业 ID | 状态 | 退出码 | 分配秒 | CPU | 结束时间 |
|---|---|---|---|---|---|---|
{chr(10).join(jobs)}

当前已验收快照记录的分配 CPU 核时：{sum(r['allocated_cpu_hours'] for r in [q,n] if r):.4f}。新训练更新数0。

## E1–E6：哪些做了、哪些仍缺

| 原实验 | 既有实跑与本轮补充 | 未完成或结论边界 |
|---|---|---|
| E1 核心能力 | 接触主集223对、2006题、132组；已有排序、合取、界面角度等真实问答。本轮追加入口同题模型和第四个原生家族 | 严格口袋新家族隔离问答仍0；接触规模不能外推其他任务 |
| E2 输入消融 | 既有序列／坐标／事实等条件；本轮27B和Fold2Reason原八题九条件，新增原生家族单态、双态、逐题序列、事实、缺失条件 | 仅完整接收并评分者才算补齐；原生事实条件不冒充结构编码问答 |
| E3 必要对照 | 既有交换、SE(3)、编号与匿名控制；本轮入口16个直接编号控制，新增原生家族交换、SE(3)、编号、匿名及A/A | A/A不冒充自然稳定；入口样本无自然增加方向，功能门控证据及覆盖仍有限 |
| E4 工具作用 | 既有真实 agent 与固定流程对照；本轮固定流程8/8、16次实调用；新 agent 8 题已实际生成，完整正确 7/8，共调用工具 16 次 | agent必须有实际生成轨迹；离线复算与facts提示不能计为自主调用 |
| E5 表示瓶颈 | 既有ESM3/DPLM2表示、探针和重建；本轮第四个家族使用完整多链官方编码、融合、LLM路径 | 输入适用性通过不等于模型任务合格；新增同源二聚体不能算新增异源复合物家族 |
| E6 迁移改进 | 既有四组×三种子、768次更新、2912条评测；本轮只运行已有Fold2Reason权重同题推理 | 既有未见稳定收益是已完成实验的负结果；严格新口袋家族外收益尚无测试依据，不自动重复训练 |

## 原八周安排验收

| 周次 | 已完成内容 | 当前缺项或限制 |
|---|---|---|
| 1 | 文献、先导结构、来源／序列映射；本轮新增多链筛查和家族审查 | 严格口袋新家族盲测仍缺样本 |
| 2 | 原接触、距离、口袋、界面几何；本轮199个链规格与固定工具复算 | 无新增合格严格口袋；功能门控自然样本覆盖有限 |
| 3 | 通用／专用模型及工具接入；本轮冻结匹配基线与第四个原生家族输入 | 接入通过与问答正确分别验收 |
| 4 | 原划分、阈值、排除登记、私有真值和新请求哈希冻结 | 严格口袋盲测仍为空，已暴露家族不能重新称盲测 |
| 5 | 既有主集、组合题、口袋诊断及原生真实问答；本轮实际数见上表 | 本批 267 条终局回答均已取回并评分；新家族严格口袋仍无合格模型题 |
| 6 | 表示探针、重建、学习曲线；本轮新增原生多链家族路径 | 小家族面板不足以支持广泛泛化结论 |
| 7 | E6四组消融、AI复核、独立解析器及输出评分 | AI复核不记人工专家签字；不把负结果改成训练未跑 |
| 8 | 冻结数据、脚本、原始输出、回执、分项结果与复现记录 | 本轮整体完成状态见顶部；原八周全部科学目标仍不能宣称实现 |

仍需补齐的是合格严格口袋的新家族隔离自然样本及模型问答，以及更广的功能门控／异源复合物覆盖。未证实模型改善与未执行实验分开记录。可选视觉与MD扩展不作为本轮必跑任务。

[原八周完整历史结果](GUIDE_COMPLETION_RESULTS_20261116.md) · [本轮机器结果](../../review/followup_20261117/summary.json) · [严格口袋筛查](../../review/pocket_other_chains_20261117/summary.json) · [原生家族审计](../../review/native_pool_extension_20261117/family_independence_audit.json) · [输入与答案预检](../../review/native_pool_extension_20261117/qa_preflight.json) · [分节讲解原文副本](source_guide_20261116.md)
'''
    assert all_results['complete'] and q['actual_model_generations']==184 and n['actual_model_generations']==99 and q['actual_agent_tool_calls']==16
    DOC.write_text(text,encoding='utf8',newline='\n')
    print(str(DOC))
if __name__=='__main__':main()
