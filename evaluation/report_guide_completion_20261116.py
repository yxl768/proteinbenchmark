"""Build task-separated documentation only from fully verified final artifacts."""
from datetime import datetime
from zoneinfo import ZoneInfo
from zipfile import ZipFile
import json
from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256

DOC = ROOT/'docs/md_reaudit_20261114'
R = ROOT/'review/guide_completion_20261116'
FAMILIES = {'human_hemoglobin': '血红蛋白／异源界面', 'native_P62965': 'CRABP／同源界面', 'native_P01857': 'Fab／异源界面'}
CONDITIONS = {'paired':'双态输入', 'single_A':'单态 A', 'single_B':'单态 B', 'single_both_states':'两次单态均正确', 'facts':'测得事实',
              'swapped':'交换 A/B', 'se3':'整体刚体变换', 'sequence':'仅序列', 'missing':'缺失 B', 'identical_A':'人工 A/A'}


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---']*len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def fraction(metric):
    return f"{metric['success']}/{metric['denominator']}" if metric['denominator'] else '不适用'


def main():
    receipt = load(R/'received_complete/transfer_receipt.json')
    n = load(ROOT/'review/native_completion_20261116/scored/summary.json')
    g = load(ROOT/'review/aperture512_20261116/scored/summary.json')
    oldg = load(ROOT/'review/aperture_distance_20261116/scored/summary.json')
    extra = load(R/'budget512_analysis/output_audit.json')
    comparison = load(R/'budget_comparison.json')
    extended = load(R/'extended_metrics.json')
    budget = load(R/'answer_budget_audit.json')
    audit = load(R/'independent_input_audit.json')
    pocket = load(ROOT/'review/pocket_blind_remainder_20261116/summary.json')
    domain = load(ROOT/'review/pocket_blind_remainder_20261116/positive_domain_summary.json')
    counts = load(ROOT/'review/native_completion_20261116/combined_pocket_screen_counts.json')
    assert n['complete'] and g['complete'] and oldg['complete'] and n['actual_generations'] == 154 and g['actual_generations'] == oldg['actual_generations'] == 72
    assert all(r['json_valid'] == r['schema_valid'] == r['complete_answer_correct'] == 0 for r in n['conditions'])
    assert n['archive_sha256'] == g['archive_sha256'] == oldg['archive_sha256'] == receipt['remote_sha256'] == sha256(receipt['saved_path'])
    total_cpu=n['allocated_cpu_hours']+g['allocated_cpu_hours']+oldg['allocated_cpu_hours']
    assert audit['passed'] and audit['native_structure_blocks'] == 223 and audit['aperture_questions'] == 8
    assert counts['unique_source_site_specs'] == 876 and domain['family_blind_admissible_specs'] == 0
    assert sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md') == 'e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d'
    assert sha256(ROOT/'evaluation/guide_completion_audit_20261116.py') == load(R/'analysis_protocol.json')['script_sha256']
    with ZipFile(receipt['saved_path']) as z:
        raw_native = [json.loads(z.read(name)) for name in z.namelist()
                      if name.startswith('native_completion_20261116/results/') and '/responses/' in name and name.endswith('.json')]
    example_keys=sorted({(r['group'],r['condition']) for r in raw_native})
    examples=[]
    for key in example_keys:
        r=min([r for r in raw_native if (r['group'],r['condition'])==key],key=lambda x:x['request_id'])
        examples.append({k:r[k] for k in ['request_id','question_id','group','condition','prompt_sha256','raw_response','output_tokens']})
    dump(ROOT/'review/native_completion_20261116/scored/qualitative_examples.json',
         dict(selection='Lowest request_id in every family/condition; fixed ordering, not selected by response content.',records=examples))
    native_table = table(['条件', '血红蛋白完整正确', 'CRABP 完整正确', 'Fab 完整正确'],
        [[CONDITIONS[c]] + [next((f"{r['complete_answer_correct']}/{r['n']}" for r in n['conditions'] if r['group']==family and r['condition']==c), '本批未跑')
          for family in FAMILIES] for c in ['paired','single_A','single_B','facts','swapped','se3','missing','identical_A']])
    native_length_table = table(['家族', '本批回答', '达到 256 token 上限', '输出 token 范围'],
        [[name, len(rr := [r for r in raw_native if r['group']==fam]), sum(r['output_tokens']==256 for r in rr),
          f"{min(r['output_tokens'] for r in rr)}–{max(r['output_tokens'] for r in rr)}"] for fam,name in FAMILIES.items()])
    gate_table = table(['条件', 'JSON 合格', '变化／拒答正确', '距离／空值正确', '完整正确'],
        [[CONDITIONS[c]] + [fraction(g['metrics'][c][k]) for k in ['json_valid','change_correct','distances_correct','complete_answer_correct']]
         for c in CONDITIONS if c in g['metrics']])
    budget_table=table(['条件','256：完整正确','512：完整正确','256／512：字段合格','256／512：达到上限','输出前缀一致'],
        [[CONDITIONS[x['condition']],f"{x['old_complete']}/{x['n']}",f"{x['new_complete']}/{x['n']}",
          f"{x['old_schema']}/{x['n']} → {x['new_schema']}/{x['n']}",f"{x['old_at_cap']} → {x['new_at_cap']}",f"{x['prefix_matches']}/{x['n']}"] for x in comparison['conditions']])
    erows=[x for x in extended['aperture512_20261116']['records'] if x['group']=='all_six_groups' and x['condition'] in ['paired','facts','swapped','se3','identical_A']]
    class_table=table(['512 条件','变化准确率','类别平衡准确率','真值类别 macro-F1','双态有限距离／题数','距离差 MAE（Å）'],
        [[CONDITIONS[x['condition']],f"{x['change_metrics']['correct']}/{x['change_metrics']['n']}",
          f"{x['change_metrics']['balanced_accuracy']:.4f}",f"{x['change_metrics']['macro_F1_present_classes']:.4f}",
          f"{x['delta_distance']['finite_pairs']}/{x['delta_distance']['required_pairs']}",
          '不可估计' if x['delta_distance']['conditional_MAE_A'] is None else f"{x['delta_distance']['conditional_MAE_A']:.4f}"] for x in erows])
    token_table=table(['独立批次','实际生成','输入 token','输出 token','逐请求推理耗时之和（秒）'],
        [[label,extended[p]['total_requests'],extended[p]['input_tokens'],extended[p]['output_tokens'],
          '未记录；使用作业核时' if extended[p]['native_inference_seconds'] is None else f"{extended[p]['native_inference_seconds']:.2f}"]
         for p,label in [('native_completion_20261116','原生多链'),('aperture_distance_20261116','入口距离 256'),('aperture512_20261116','入口距离 512')]])
    ng = extra['native_completion_20261116']; gg = extra['aperture512_20261116']
    control_table = table(['批次／条件', '比较题数', '联合格式合格', '合格且一致', '联合完整正确'],
        [[label+'／'+CONDITIONS[x['condition']],x['n'],x['jointly_valid'],x['consistent'],x['jointly_correct']]
         for label, data in [('原生 CRABP/Fab',ng),('入口距离',gg)] for x in data['control_summary']])
    strata = gg['natural_strata']
    strata_table = table(['条件', '自然稳定：变化判断', '自然变化：变化判断', '自然稳定：完整正确', '自然变化：完整正确'],
        [[CONDITIONS[c]] + [f"{strata[s][c][k]}/{strata[s][c]['n']}" for k in ['change_correct','complete_correct'] for s in ['stable','changed']]
         for c in ['paired','facts','swapped','se3']])
    qrows = load(ROOT/'experiments/aperture_distance_20261116/questions_private.json')
    gate_targets={x['request_id']:x for x in read_jsonl(ROOT/'experiments/aperture512_20261116/targets_private.jsonl')}
    gate_requests={x['request_id']:x for x in read_jsonl(ROOT/'experiments/aperture512_20261116/requests.jsonl')}
    fact_review=[]
    for r in read_jsonl(ROOT/'review/aperture512_20261116/scored/per_request.jsonl'):
        if r['condition']!='facts':continue
        t=gate_targets[r['request_id']]
        fact_review.append(dict(request_id=r['request_id'],question_id=r['question_id'],
            explicit_threshold_in_prompt='increased if delta>0.5, decreased if delta< -0.5, or stable otherwise' in gate_requests[r['request_id']]['prompt'],
            true_delta_A=t['states']['B']['distance']-t['states']['A']['distance'],true_change=t['change'],
            model_change=r['parsed'].get('change'),distances_correct=r['distances_correct'],witnesses_correct=r['witnesses_correct'],
            complete_answer_correct=r['complete_answer_correct']))
    assert len(fact_review)==8 and all(r['explicit_threshold_in_prompt'] for r in fact_review)
    stable_facts=[r for r in fact_review if r['true_change']=='stable']
    dump(R/'fact_threshold_review.json',dict(status='Post-output descriptive review of all eight facts requests; no score or prompt changes.',
        archive_sha256=receipt['remote_sha256'],rows=fact_review))
    question_table = table(['问题 ID', '组尾码', 'A／B 结构', 'A／B 距离（Å）', '自然类别'],
        [[q['question_id'],q['group'][-8:],q['source_states']['A']['pdb_id']+'/'+q['source_states']['B']['pdb_id'],
          f"{q['distances']['A']:.4f}/{q['distances']['B']:.4f}",q['change']] for q in qrows])
    job_rows=[]
    for e in receipt['monitor']['entries']:
        for line in e['sacct'].splitlines():
            actual,job,state,code,seconds,cpus,end=line.split('|')
            job_rows.append([job,actual,state+'/'+code,seconds,cpus,end.replace('T',' ')])
    job_table=table(['数组／作业', '实际 ID', '状态／退出码', '秒', 'CPU 数', '北京时间结束'],job_rows)
    pocket_table=table(['新目标', '参考结构', '参考配体', '几何复算', '盲测准入'],
        [[x['apo']+':'+x['apo_chain'],x['holo']+':'+x['holo_chain'],x['ligand'],'通过','未通过域覆盖'] for x in pocket['strict_positive_cases']])
    num_table=table(['入口距离条件', '有限数值字段／所需字段', '有数值时的 MAE（Å）', '0.5 Å 内字段／固定分母'],
        [[CONDITIONS[x['condition']],f"{x['valid_finite_fields']}/{x['required_numeric_fields']}",
          '不可估计' if x['conditional_MAE_A'] is None else f"{x['conditional_MAE_A']:.4f}",
          f"{x['tolerance_fixed_denominator']['0.5']['correct']}/{x['tolerance_fixed_denominator']['0.5']['denominator']}"]
         for x in gg['numeric'] if x['required_numeric_fields']])
    text=f'''# 按原方案与分节讲解补充实验：2026-11-16 批次最终结果

最终结果接收与验收日期：{receipt['received_at'][:10]}（北京时间）。文件名中的 20261116 保留冻结批次标识。

**新增原生对照 154/154、几何入口距离原批 72/72，以及相同 72 请求的 512 token 完整补跑，均已实跑、取回、校验及评分。严格口袋新增筛查 482/482 个规格，但新家族盲测仍未补齐。** 合计 298 次新生成是执行次数；补跑不是新增独立题或家族，各科学任务和两个输出预算批次分别评分。

本报告接续 [此前 104 条原生对照及口袋筛查](NATIVE_CONTROLS_BLIND_POCKET_RESULTS_20261116.md)。原研究方案和旧冻结结果保留原样；对照用户提供的 [分节讲解原样副本](source_guide_20261116.md) 核验。原 MD SHA-256 为 `e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d`。讲解文档用于解释验收范围，不作为已完成实验的证据。

## 本轮原生多链补充

CRABP 同源界面 9 题、Fab 异源界面 8 题，分别运行单态 A/B、双态、事实、交换、SE(3)、缺失 B、人工 A/A 八条件，共 136 条；血红蛋白 9 题补跑双态与 A/A，共 18 条。三个家族均为此前已使用的家族，本批新增独立家族数为 0。此前 104 条中的逐题序列、重编号、匿名化结果继续单独保存。

{native_table}

新增 154 条的严格 JSON、字段合规与完整正确均为 0。单态两次均正确也为 CRABP 0/9、Fab 0/8。所有回答保留在固定分母内，不修补 JSON 或重试择优。测得事实条件也失败，因此不能把端到端失败单独归因于结构编码器丢失几何信息。独立长度审计确认本批全部标准答案加 EOS 可容纳于 256 上限，带空格的完整精度标准答案最长 91 token；模型达到上限与任务必需答案超预算分开解释。

{native_length_table}

按每个家族／条件的请求 ID 字典序选取示例，可见短句、复述任务及无关功能叙述等失败；这些不是有效几何回答或真实功能注释。全部原始文本随包保留，示例选择不依赖回答内容。[固定顺序错误示例](../../review/native_completion_20261116/scored/qualitative_examples.json)

原生路径使用同一官方 EvoLlama 权重、真实 ProteinMPNN/ESM2 联合多链编码、官方投影和语言模型生成。每个分片再次校验完整权重并执行输入前向审计，链边界、残基行和全装配均保留。输入资格通过与模型问答失败分别记录；不能把有输出视为能力达标，也不能因答错就声称原生路径没有实跑。

Biopython 独立复算了 154 请求中的 223 个结构块，最大距离误差 {audit['max_native_error_A']:.9f} Å。三个远端分片的输入审计通过；A/B 区别及整体 SE(3)、A/A 特征不变性按冻结容差检查。A/A 是人工控制，不能计入自然稳定样本。[原生评分](../../review/native_completion_20261116/scored/summary.json) · [独立几何复算](../../review/guide_completion_20261116/independent_input_audit.json)

## 几何入口距离与自然稳定样本

从此前家族隔离的 138 个 APObind 规格按冻结规则复算，60 个满足采样要求；按家族连通组和稳定／变化分层固定哈希抽样，得到 8 题、6 个保守组，其中自然稳定 6 题、自然减小 2 题。整体对齐 RMSD 均至少 0.25 Å，稳定区域取真实不同实验构象，距离差不超过 0.25 Å。自然增加样本未被本次固定抽样选中，交换条件不充当新增自然样本。

{question_table}

这批测量固定片区的 Cα 质心距离，单独归入门控相关几何距离诊断。它**不是严格口袋复合开闭标签、全原子通达性或文献验证的功能门控**；已有前期几何观察，不能称未触碰的前瞻盲测。家族隔离不等于预训练去污染。八题逐题序列控制保留片区成员，远端各条件的八份实际输入 token 均不同。

本批只运行 Qwen3.5-9B 的九个条件；这八题尚无同题 27B、Fold2Reason、原生模型或自主工具结果，也没有本批直接重编号／匿名化问答。主接触或此前原生批次的相应对照不能替代这些同题覆盖。

### 输出预算缺陷及独立补跑

原批固定 Qwen3.5-9B、CPU FP32、batch 8、贪心、4096 输入和 256 输出上限。原预检验证了标准答案可以被评分器接受，却漏查答案的 token 长度；后续核验发现，40/72 个带空格完整精度标准答案超过 256 token，最长 442；即使压缩空格并采用满足原 0.5 Å 容差的整数距离，仍有 30/72 个超过原上限，最长 349。这里报告的是可接受标准答案的长度，不声称求出了所有合法序列化的理论最短值。

因此原 256 批次保留为预算受限诊断，不能把其失败完全归因于模型。另冻结**全部 72 条、仅输出上限改为 512**的补跑，三个分片各 24 条。请求、题目、私有标签及家族映射逐字相同；沿用原排序和每 8 条的批次，将整批按索引模 3 分配。实际输入 token 摘要 72/72 与原批相同，全部完整精度标准答案加 EOS 均容纳于 512，不修补回答或只重跑失败题，无新增训练。[长度审计](../../review/guide_completion_20261116/answer_budget_audit.json) · [补跑冻结协议](../../experiments/aperture512_20261116/protocol.json)

{budget_table}

输出前缀一致表示原批已生成的 token 与补跑的对应前缀相同；该检查只作描述，不用作筛选或剔除条件。[逐题预算比较](../../review/guide_completion_20261116/budget_comparison.json) · [完整保留的 256 评分](../../review/aperture_distance_20261116/scored/summary.json)

以下为 **512 token 补跑**的结果。单态行不定义双态变化类别，“两次单态均正确”由两次独立调用在评测端配对得到。

{gate_table}

输出后的全量事实题复核显示：两态距离正确 {sum(r['distances_correct'] for r in fact_review)}/8、见证正确 {sum(r['witnesses_correct'] for r in fact_review)}/8，但自然稳定题中有 {sum(r['model_change']!='stable' for r in stable_facts)}/{len(stable_facts)} 被判成增大或减小。八份原提示都已明确写出 ±0.5 Å 分类阈值；可见数值正确与阈值判断正确是两回事。该复核不重写模型标签或提升原分。[全部八题的阈值核对](../../review/guide_completion_20261116/fact_threshold_review.json)

{strata_table}

{class_table}

类别平衡准确率与 macro-F1 仅对真值实际出现的类别求平均，并在 JSON 中列出类别支持数；无效或缺失标签仍为失败。人工 A/A 只有稳定类，单独报告。距离差 MAE 仅条件于双态有限数值，覆盖数和原题数同时列出。这些扩展统计是输出后声明的探索性描述，不伪称新事前注册。[分类与数值差指标](../../review/aperture512_20261116/scored/extended_metrics.json)

不经本批结果拟合的恒答“稳定”参照，在自然 paired/swapped 变化分类上为 {gg['constant_stable_baseline']['micro_correct']}/{gg['constant_stable_baseline']['n']}，组宏平均 {gg['constant_stable_baseline']['group_macro']:.2%}。这是类别判断参照，不提供距离证据。稳定样本较多，不能只凭整体变化分类分数宣称构象理解。

{num_table}

原始 mmCIF 原子表与独立 NumPy 算术对 16 个测量的最大误差为 {audit['max_aperture_raw_error_A']:.3g} Å。数值 MAE 仅条件于实际有限字段，0.25/0.5/1.0 Å 敏感性统计保留固定字段分母。六组结果只作描述性分析，不报可靠家族泛化区间。[512 入口距离评分](../../review/aperture512_20261116/scored/summary.json) · [逐组评分](../../review/aperture512_20261116/scored/per_family.json) · [数值与分层审计](../../review/aperture512_20261116/scored/descriptive_audit.json)

## 交换与刚体变换问答

{control_table}

一致性要求两份输出均字段合格，再比较按 A/B 规范化后的标签、数值和证据；联合完整正确另列。有相同错误文本而无有效字段时，一致率没有有效分母，不能记为 100%。原生没有有限几何字段，条件 MAE 不可估计；不将它写成 0 Å。[原生及 512 对照审计](../../review/guide_completion_20261116/budget512_analysis/output_audit.json) · [原生及 256 对照审计](../../review/guide_completion_20261116/output_audit.json)

## 严格口袋：新增筛查与未完成项

本轮穷尽八个合格参考位点的存档精确序列检索中，首 32 个样本以外的剩余项。扣除既有规格后固定 482 项，全部运行；50 项完整化学序列不符、140 项入口差不足、70 项局部原子不完整或歧义、215 项查询 Cα 无法解析，7 项进入完整复算，共 168 组敏感性测量，其中 6 项几何通过。

{pocket_table}

六项共享 8QQ6 目标，均属于 FVIIa，不能计作六个独立家族。新目标及两个长蛋白伙伴在本次 PDBe CATH 快照中均没有可用分类覆盖，未达到本项目盲测协议事先冻结的至少 80% 门槛；80% 是操作性准入标准，并非原 MD 的原文数字。没有已知 Pfam 重叠也不能替代缺失的域覆盖证据。新增家族盲测准入 0、模型问题 0、模型回答 0，准确率为未测。即使未来补齐域注释，也仍须完成目标与伙伴的全部构建体及隔离准入检查。

扩展候选继承了参考记录的 `target_entity` 字段；单独纠正审计确认新目标是 8QQ6 B 链、实体 2。实际几何采用原始 mmCIF 精确链搜索，域审计枚举真实新目标实体，因此该元数据问题没有改变几何结果或盲测拒绝结论。旧冻结记录不覆盖。[实体纠正审计](../../review/pocket_blind_remainder_20261116/resolved_target_identity.json)

与此前 394 个规格合计 **876 个不同规格、846 对无序 PDB 对**，8 个完整几何案例、192 组敏感性测量；新盲测合格家族仍为 0。这是当前家族隔离系列的统计，不是整个项目所有历史口袋筛查的总数。既有严格口袋仍为 4 对、3 个保守组、24 条模型回答，身份是整理后的诊断集，不能改称新家族盲测。

[482 项原始结果](../../review/pocket_blind_remainder_20261116/cases.jsonl) · [完整参数复算](../../review/pocket_blind_remainder_20261116/sensitivity.jsonl) · [目标及伙伴域审计](../../review/pocket_blind_remainder_20261116/positive_domain_summary.json) · [去重计数](../../review/native_completion_20261116/combined_pocket_screen_counts.json)

## 作业、传输与成本

{job_table}

原生批次分配 {n['allocated_cpu_hours']:.4f} CPU 核时，入口距离 256 批次 {oldg['allocated_cpu_hours']:.4f}、512 补跑 {g['allocated_cpu_hours']:.4f} CPU 核时；共 {total_cpu:.4f} CPU 核时，GPU 为 0，无新增训练。均为 freecpuQ、32 CPU、96 GB、6 小时墙限。核时按七个实际作业的分配计算，不重复计 batch/extern，不包含本机筛查，不据此推断现金费用。

{token_table}

原生逐请求耗时之和不是并行数组的总墙钟时间；Qwen 未保存逐请求耗时，不从批次耗时虚构每题延迟。原生按家族和条件的类别、拒答与 token 指标另存。[三个独立批次的扩展统计](../../review/guide_completion_20261116/extended_metrics.json)

最终快照 **{receipt['local_bytes']:,} 字节、{receipt['zip_members']} 个成员**，远端与本机 SHA-256 均为 `{receipt['remote_sha256']}`，CRC 及逐请求锁定文件核验通过。下载工具超时后，在浏览器临时下载中找到完整字节，验证后另存归档，保留原文件及较早的中途快照。[接收回执](../../review/guide_completion_20261116/received_complete/transfer_receipt.json) · [原始结果包](../../review/guide_completion_20261116/received_complete/guide_completion_snapshot.zip)

![超算完成回执](../../review/guide_completion_20261116/completion.jpg)

## E1–E6 分项验收

| 实验 | 已有实跑与本次补充 | 仍缺／不达标 |
|---|---|---|
| E1 核心能力 | 接触主留出 223 对、2,006 题、132 组，9B 4,012 单态回答；27B 同题子集、Prot2Chat 原生子集；排序／合取／界面角度等历史 298 条已完成。本轮原生 154 条、入口距离 72 条及同题 512 补跑 72 条分别评分 | 接触主集规模不能外推门控、口袋、界面；严格新家族口袋盲测缺失；当前原生问答格式与证据均未达标；256 入口距离预算缺陷单列 |
| E2 输入消融 | 原坐标／序列／替代构象／事实消融；原生三家族逐题序列已在前批完成；本轮补 CRABP/Fab 单态／双态／事实／缺失，入口距离九条件 | 旧血红蛋白 72 条批中的重复序列提示仍是历史缺陷，后批匹配控制不替换旧数据；事实给对不等于从坐标算对 |
| E3 必要对照 | 主集交换、SE(3)、重编号、匿名化；前批原生编号／匿名控制；本轮补 CRABP/Fab 交换和 SE(3)，三家族 A/A，新增六个自然稳定入口题 | 原生有效回答一致性不可估计；新八道入口题尚无直接重编号／匿名化问答；A/A 不冒充自然稳定；功能门控及自然增加方向覆盖仍不足 |
| E4 工具作用 | 既有同题直接／固定流程／真实 agent 对照和 103 次实际工具调用已归档 | 本轮离线几何审计及 facts 提示不算新增 agent 调用；未覆盖所有新增家族任务 |
| E5 表示瓶颈 | ESM3/DPLM2 表示、SE(3)、探针与重建已做；三家族完整原生多链到真实 LLM 输出；开发学习曲线 180 次拟合已归档 | 端到端格式失败不能定位到编码器；原生仅三家族，不能宣称广泛泛化 |
| E6 迁移改进 | 既有 Fold2Reason 同题结果；四训练组 × 三种子、768 次更新、2,912 条评测已完成 | 既有 64 题诊断规模，未显示稳定收益；新严格口袋家族外迁移收益未建立，本轮无新增训练 |

主接触留出已达到原方案 200–500 对、争取至少 100 组的工程规模；这仅支持其自身任务。开发集仍为 57 对、606 题、15 组，低于训练／开发 100–300 对的扩展目标。原方案说明 E1–E4 为最小研究、E5–E6 依资源扩展；扩大可选扩展不能替代缺失的主任务证据。

原主接触 4,012 条回答的探索性 Brier、风险—覆盖率与数值误差已归档；原置信度字段没有严格概率语义，因此校准解释保留限制。开发学习曲线 180 次拟合、11,160 个验证态预测，仅用 31 道验证题／3 组，不使用测试题。本轮不把它们误报为新训练，也不从没有置信度的新批答案虚构校准分数。[既有校准审计](../../review/md_reaudit_20261114/uncertainty/summary.json) · [既有开发学习曲线](../../review/md_reaudit_20261114/learning_curve/summary.json)

## 原八周任务做了哪些

以下按原方案阶段验收，不表示实际耗时八周，也不表示全部研究目标完成。

| 阶段 | 已完成 | 尚缺／边界 |
|---|---|---|
| 第 1 周 | 文献、先导集、来源与序列映射；原生三个家族审查 | 严格口袋独立家族仍少；新盲测尚无准入样本 |
| 第 2 周 | 接触、门控相关距离、口袋、界面标签与独立复算；本轮 482 项筛查、223 个原生结构块及 16 个距离复算 | 六个几何阳性仍只一族且未获盲测准入；自然门控及多链覆盖有限 |
| 第 3 周 | 通用与专用基线接入，逐题序列、编号／匿名控制；本轮真实原生八条件补充 | 运行路径合格不等于模型任务合格；原生格式与证据失败保留 |
| 第 4 周 | 主集划分、请求和阈值冻结；严格口袋排除登记与新批哈希锁 | 盲测协议完整，但严格新家族问答集仍为空 |
| 第 5 周 | 主接触评测、工具对照、重原子／异源界面／组合题、旧口袋及原生批；新增原生 154、入口距离原批 72、512 同题补跑 72 分别评分 | 不合并不同科学任务、旧新批或条件的准确率；256 输出预算缺陷和低分保留 |
| 第 6 周 | 表示探针／重建、开发学习曲线、三家族原生多链端到端实跑 | 不由格式失败单独定位表示瓶颈；缺更广泛原生家族 |
| 第 7 周 | 三种子 E6 消融与迁移、AI 复核、独立解析器审计、格式／数值／一致性分析 | AI 复核不记人工专家签字；小家族面板不报可靠泛化区间；新口袋家族外改进未证实 |
| 第 8 周 | 原始输出、回执、哈希、分项结果、成本和复现说明归档 | 严格口袋新家族盲测与广泛功能覆盖仍未完成；未宣称全方案完成或已发布投稿 |

## 当前剩余工作

1. **严格口袋新家族盲测**：需要找到满足完整化学序列、局部全原子、装配、稳健几何、域覆盖及家族隔离的自然结构对，再冻结同题模型请求。当前 0 题／0 回答，不以旧四对诊断或几何入口距离代替。
2. **覆盖范围**：原生 LLM 仍为三个家族；入口距离新增六组，但不等同于功能门控验证，也没有新增自然增加样本。需要更多独立复合物及功能门控家族，才能作更广泛泛化结论。
3. **方法能力与迁移目标未获支持**：当前原生模型严格格式／几何回答未通过；既有 E6 未显示稳定提升。这些是已完成实验的负结果，不是未执行记录。若继续追求改进，应另行冻结训练与家族外评测，不能修改本批提示、阈值或挑选成功重跑来提升旧分数。
4. **同题覆盖矩阵**：新增入口八题只有 9B 九条件；强模型、Fold2Reason、原生／自主工具及直接重编号／匿名化的同题结果尚缺。已有其他题集上的相应实验单独有效，不等于该新题集的完整覆盖。

MD 50–100 蛋白扩展、视觉轨道和错误身份提示属于可选或扩展内容，未把它们算作已完成，也未当作本轮必跑清单。所有未完成项保留，不将输入适用性通过、候选筛查或作业提交等同于最终实验完成。

[复现说明](REPRODUCE_GUIDE_COMPLETION_20261116.md) · [此前 E6 与重原子等补充结果](../remaining_experiments_20261113/REPORT_20261114.md) · [组合题结果](COMPOSITIONAL_RESULTS_20261115.md)
'''
    (DOC/'GUIDE_COMPLETION_RESULTS_20261116.md').write_text(text,encoding='utf-8')
    paired=g['metrics']['paired'];facts=g['metrics']['facts']
    status=f'''# 分节讲解复核后的最新状态（{receipt['received_at'][:10]} 验收）

对应 2026-11-16 冻结批次，最后一个作业于 2026-11-16 23:56:55 正常结束。

**本次新增原生 154/154、入口距离 256 原批 72/72，以及同题 512 token 补跑 72/72，均已生成、取回、校验、评分。严格口袋新家族盲测仍未补齐。** 三个批次合计 298 次生成，按任务和预算分别报告，不当作 298 道独立题；原 MD、旧批数据与科学阈值保留原样。

| 项目 | 结果 | 状态 |
|---|---|---|
| 原生多链新增对照 | 三个既有家族、26 题；CRABP/Fab 八条件，血红蛋白双态／A/A；154 条严格 JSON 与完整正确均为 0 | 实验完成，模型能力未达标 |
| 几何入口距离 512 补跑 | 原八题／六组／72 条；自然稳定六题、减小两题。双态完整正确 {fraction(paired['complete_answer_correct'])}，事实 {fraction(facts['complete_answer_correct'])} | 已验收；不是严格口袋开闭或已验证功能门控 |
| 原 256 批次 | 72 条全部保留，双态完整正确 {fraction(oldg['metrics']['paired']['complete_answer_correct'])}，事实 {fraction(oldg['metrics']['facts']['complete_answer_correct'])} | 标准答案长度预检遗漏，存在预算缺陷；不把失败全部归因于模型 |
| 严格口袋剩余筛查 | 新增 482 项全部检查；6 个几何通过规格属于一个 FVIIa 家族，均未过目标及长伙伴域覆盖 | 筛查完成，新家族盲测 0 题／0 回答 |
| E6 | 此前四组×三种子、768 次更新、2,912 条评测 | 既有诊断完成，本轮无新增训练；未建立新口袋家族外收益 |

家族隔离系列累计 876 个不同规格、846 对无序 PDB 对；不能把规格数量当独立家族数。既有严格口袋为四对／三个保守组／24 条回答，继续作为整理后诊断结果。

全部七个实际作业均正常完成，新增分配 {total_cpu:.4f} CPU 核时，GPU 0。原生数组 20555475；入口距离原作业 20555738；512 补跑数组 20556276。结果包 {receipt['local_bytes']:,} 字节、{receipt['zip_members']} 成员，远端／本机 SHA-256 与 CRC 均一致。

**仍缺：** 合格严格口袋的新家族隔离盲测及对应模型问答；更多原生多链独立家族和功能门控自然样本；新增入口八题的同题其他模型／工具及直接编号／匿名控制；有证据支持的家族外改进。原生问答失败已作为结果保留，不能据此宣称原八周全部目标完成。

[完整结果、E1–E6 与八周表](GUIDE_COMPLETION_RESULTS_20261116.md) · [复现说明](REPRODUCE_GUIDE_COMPLETION_20261116.md) · [接收回执](../../review/guide_completion_20261116/received_complete/transfer_receipt.json)
'''
    (DOC/'STATUS_GUIDE_COMPLETION_20261116.md').write_text(status,encoding='utf-8')
    dump(R/'report_evidence.json',dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        source_receipt_sha256=sha256(R/'received_complete/transfer_receipt.json'),native_summary_sha256=sha256(ROOT/'review/native_completion_20261116/scored/summary.json'),
        aperture_summary_sha256=sha256(ROOT/'review/aperture_distance_20261116/scored/summary.json'),
        aperture512_summary_sha256=sha256(ROOT/'review/aperture512_20261116/scored/summary.json'),
        report_sha256=sha256(DOC/'GUIDE_COMPLETION_RESULTS_20261116.md'),status_sha256=sha256(DOC/'STATUS_GUIDE_COMPLETION_20261116.md'),
        script_sha256=sha256(__file__)))
    print('REPORTS_COMPLETE', receipt['remote_sha256'])


if __name__=='__main__':
    main()
