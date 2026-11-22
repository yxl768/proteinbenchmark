"""Publish the latest verified experimental outputs and the union of pocket screens."""
from collections import Counter,defaultdict
import json
from statistics import mean, stdev
from zipfile import ZipFile

from conformation_grounding.io import ROOT, load, read_jsonl, sha256
from evaluation.report_scored_followup_20261120 import geometry_ids, write
from evaluation.score_remaining_units_20261120 import E6, NATIVE, OUT, ROI, STABLE
from evaluation.supplementary_metrics_20261113 import describe, difference, single_pairs
from evaluation.score_e6_20261113 import score_row as e6_answer_grade

PRIMARY = 'native_distinct_stable_qa_20261120'
DOC = ROOT/'docs/md_reaudit_20261114/EXPERIMENT_STATUS_20261120_CONTINUATION.md'
COHORTS = {
    'strict_cryptobench_full_20261120': 'CryptoBench 作者标注的配体位点',
    'strict_published_reference_siblings_20261120': '已发表参考位点的其它构象',
    'strict_reference_proteomes_20261120': '参考蛋白组归档首批',
    'strict_reference_proteomes_remainder_20261120': '同一候选池余集',
}
CONDITIONS = {'full_atoms':'完整原子坐标','se3_full_atoms':'刚体变换后的原子坐标','facts':'给定几何事实',
              'swapped_facts':'交换两态的几何事实','sequence':'逐题匹配序列','missing_B_facts':'缺失 B 几何事实'}
NATIVE_INPUTS = {'native_AB':'原生双态','swapped':'交换双态','sequence':'逐题匹配序列','text_facts':'文本事实'}
FOUR_CHAIN_INPUTS = {'paired':'原生双态','single_A':'仅结构 A','single_B':'仅结构 B','sequence':'逐题匹配序列',
                     'facts':'给定几何事实','missing':'缺失一态证据','swapped':'交换双态','identical_A':'两态均为 A',
                     'se3':'刚体变换','renumber':'重编号','anonymous':'匿名化'}
ARMS = {'single_state':'单态训练','paired_state':'配对训练','paired':'配对训练',
        'paired_plus_invariance':'配对加不变性','paired_plus_evidence':'配对加证据'}


def strict_union():
    old = ROOT/'review/followup_20261120'
    checks = load(old/'strict_and_continuous_reconciliation.json')['source_files_sha256']
    sources = {p:h for p,h in checks.items() if p.endswith('.jsonl')}
    latest = load(old/'latest_strict_search.json')
    sources.update({p:h for p,h in latest['inputs_sha256'].items() if p.endswith('/geometry_cases.jsonl')})
    keys, pairs = set(),set()
    for p,h in sources.items():
        assert sha256(ROOT/p)==h
        k,v=geometry_ids(read_jsonl(ROOT/p)); keys.update(k); pairs.update(v)
    assert (len(keys),len(pairs))==(latest['cumulative_geometry_specs'],latest['cumulative_unordered_PDB_pairs'])==(1287,484)
    batches={}
    cohorts=dict(COHORTS)
    for extra,label in [('strict_lab_metabolism_20261120','实验室模式菌株的代谢蛋白'),
                        ('strict_verified_family_states_20261120','已通过家族核验的其它配体状态'),
                        ('strict_remaining_ligand_copies_20261121','相同构建体的其余配体及链副本'),
                        ('strict_animal_proteomes_20261121','另外七个动物物种的已审校蛋白'),
                        ('strict_apobind_remainder_20261121','APObind 全部配对索引中的未测构象'),
                        ('strict_apobind_siblings_20261121','新通过家族核验的参考链在 RCSB 的其它沉积构象'),
                        ('strict_alternate_references_20261121','四个新候选 accession 的其它配体参考态与链副本')]:
        if (ROOT/'review'/extra/'summary.json').is_file():cohorts[extra]=label
    for cohort,label in cohorts.items():
        folder=ROOT/'review'/cohort
        geometry=folder/'geometry_cases.jsonl'; report=load(folder/'summary.json')
        sites=read_jsonl(geometry); measurements=read_jsonl(folder/'measurements.jsonl')
        assert report['complete'] and report['strict_thresholds_unchanged']
        assert report['fixed_sites']==len(sites) and report['measurements']==len(measurements)
        admitted=load(ROOT/'experiments'/cohort/'admitted_cases.json')
        assert len(admitted)==report['admitted_strict_sites']
        k,v=geometry_ids(sites)
        batches[cohort]=dict(label=label,summary=report,new_keys=len(k-keys),new_pairs=len(v-pairs))
        keys.update(k);pairs.update(v)
        for file in [geometry,folder/'summary.json',folder/'measurements.jsonl',folder/'family_summary.json',
                     ROOT/'experiments'/cohort/'admitted_cases.json']:
            sources[file.relative_to(ROOT).as_posix()]=sha256(file)
        for file in [folder/'selection.json',ROOT/'experiments'/cohort/'selection_protocol.json']:
            if file.is_file():sources[file.relative_to(ROOT).as_posix()]=sha256(file)
    return dict(cumulative_geometry_specs=len(keys),cumulative_unordered_PDB_pairs=len(pairs),
                new_admitted_sites=sum(b['summary']['admitted_strict_sites'] for b in batches.values()),
                cohorts=batches,inputs_sha256=sources)


def e6_statistics(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['run']].append(r)
    completed={k:v for k,v in groups.items() if len(v)==224}
    per_run, comparisons, per_arm = {},{},defaultdict(list)
    for run, records in sorted(completed.items()):
        assert len({r['request_id'] for r in records})==224
        paired=[r for r in records if r['condition']=='paired']
        assert len(paired)==64 and len({r['group'] for r in paired})==32
        per_run[run]=dict(paired=describe(paired,'complete_answer_correct'),
                          single_both=describe(single_pairs(records),'complete_answer_correct'))
        if run=='base':continue
        if 'base' in completed:
            base=[r for r in completed['base'] if r['condition']=='paired']
            comparisons[run]={k:difference(base,paired,k) for k in ('complete_answer_correct','labels_correct','change_correct')}
        per_arm[run.split('/')[0]].append(per_run[run]['paired']['micro'])
    aggregate={a:dict(seeds=3,mean=mean(v),sample_sd=stdev(v)) for a,v in per_arm.items() if len(v)==3}
    if 'base' in completed:
        base=sorted((r for r in completed['base'] if r['condition']=='paired'),key=lambda r:r['question_id'])
        for arm, values in aggregate.items():
            seeds=[{r['question_id']:r for r in completed[arm+'/seed_'+str(s)] if r['condition']=='paired'} for s in (7,17,27)]
            assert all(set(v)=={r['question_id'] for r in base} for v in seeds)
            averaged=[]
            fields=('complete_answer_correct','labels_correct','change_correct')
            for r in base:
                rs=[v[r['question_id']] for v in seeds]
                assert all(row['group']==r['group'] and all(row[k] is not None for k in fields) for row in rs)
                averaged.append(dict(question_id=r['question_id'],group=r['group'],**{k:mean(float(row[k]) for row in rs) for k in fields}))
            values['against_base']={k:difference(base,averaged,k) for k in fields}
    return dict(verified_full_runs=per_run,three_seed_metrics=aggregate,paired_against_base=comparisons)


def job_accounting(slurm):
    expected={unit['job'] for units in slurm['by_study'].values() for unit in units if unit.get('job')}
    rows=[r.split('|') for r in slurm['accounting']]
    assert all(len(r)==8 for r in rows) and len({r[0] for r in rows})==len(rows)
    accountable={r[0] for r in rows}
    assert accountable<=expected
    finished=[r for r in rows if r[2:4]==['COMPLETED','0:0']]
    return dict(reported_jobs=len(rows),successful_jobs=len(finished),registered_jobs=len(expected),
                queue_rows=len(slurm['queue']),last_successful_end=max((r[7] for r in finished),default=None),
                allocated_cpu_hours_completed_jobs=sum(int(r[4])*int(r[5]) for r in finished)/3600,
                all_reported_successful=bool(expected) and len(finished)==len(expected))


def line_done(s):
    return str(s['actual'])+'/'+str(s['expected'])


def training_pool_comparison(archive, rows):
    previous=ROOT/'review/cluster_execution_20261113/snapshot_all_0313/extended'
    frozen=ROOT/'experiments/e6_adapter_20261111'
    request={r['request_id']:r for r in read_jsonl(frozen/'evaluation_requests.jsonl')}
    gold={r['question_id']:r for r in read_jsonl(frozen/'evaluation_targets_private.jsonl')}
    old_summary=load(previous/'e6_scored/summary.json')
    assert old_summary['complete'] and old_summary['scorer_sha256']==sha256(ROOT/'evaluation/score_e6_20261113.py')
    receipts=load(previous/'e6_receipts.json')
    old_base={};old_paired=defaultdict(list);new_paired=defaultdict(list)
    for receipt in receipts:
        bundle=ROOT/receipt['archive']
        assert sha256(bundle)==receipt['sha256']==old_summary['archive_hashes'][receipt['arm']]
        with ZipFile(bundle) as input_zip:
            for name in input_zip.namelist():
                if '/responses/' not in name:continue
                rr=json.loads(input_zip.read(name))
                q=request[rr['request_id']]
                assert rr['prompt_sha256']==q['prompt_sha256']
                tag=rr['checkpoint'];run='base' if tag=='base' else receipt['arm']+'/'+tag
                if tag=='base':old_base[rr['request_id']]=rr['output_ids']
                if q['condition']=='paired':
                    old_paired[run].append(e6_answer_grade(q,gold[q['question_id']],rr))
    assert len(old_base)==224 and all(len(v)==64 for v in old_paired.values())
    with ZipFile(archive) as current:
        new_base={}
        for n in current.namelist():
            if not n.startswith(E6+'/') or '/base/responses/' not in n:continue
            rr=json.loads(current.read(n))
            new_base[rr['request_id']]=rr['output_ids']
    assert set(new_base)<=set(old_base)
    for r in rows:
        if r['condition']=='paired':new_paired[r['run']].append(r)
    full={k:v for k,v in new_paired.items() if sum(r['run']==k for r in rows)==224}
    comp={}
    for run,rs in full.items():
        old=old_paired[run]
        comp[run]=dict(old_correct=sum(r['complete_answer_correct'] for r in old),new_correct=sum(r['complete_answer_correct'] for r in rs),
                       paired_group_delta=difference(old,rs,'complete_answer_correct'))
    return dict(old_development_pairs=57,new_development_pairs=100,matched_base_requests=len(new_base),
                identical_base_token_sequences=sum(v==old_base[k] for k,v in new_base.items()),complete_run_comparisons=comp,
                old_receipts_sha256=sha256(previous/'e6_receipts.json'))


def native_discovery():
    prior=['native_new_complexes_20261120','native_complete_deposits_20261120']+[f'native_model_system_siblings_{i}_20261120' for i in range(3)]
    fresh=['native_model_organism_assemblies_20261120','native_model_organism_siblings_20261120','native_reference_animals_20261121']
    known=set(); cohorts={}
    for name in prior+fresh:
        candidates=ROOT/'experiments'/name/'candidate_pairs.json'
        summary=ROOT/'review'/name/'summary.json'
        if not summary.is_file():continue
        pairs={tuple(sorted((r['A'],r['B']))) for r in load(candidates)}
        if name in fresh:
            s=load(summary)
            cohorts[name]=dict(pairs=len(pairs),new_pairs=len(pairs-known),source_entries=s.get('source_entries',s.get('shared_deposits')),full_change_pairs=s.get('qualified_geometry_pairs',s.get('full_geometry_pairs')),
                              input_sha256=sha256(candidates),summary_sha256=sha256(summary))
        known.update(pairs)
    return dict(distinct_physical_pairs=len(known),new_cohorts=cohorts)


def report():
    folder=max(p.parent for p in (OUT/'scored').glob('remaining_experiments_*/summary.json'))
    score=load(folder/'summary.json');archive=ROOT/score['archive']
    assert score['bytes']==archive.stat().st_size and sha256(archive)==score['sha256']
    studies=score['studies']; part=lambda s: studies.get(s,dict(actual=0,expected=66,completed=False,by_condition=[]))
    roi,native,e6,old,four=map(part,(ROI,NATIVE,E6,STABLE,PRIMARY))
    strict=strict_union()
    erows=read_jsonl(folder/(E6+'.jsonl'))
    metrics=e6_statistics(erows)
    pool_comparison=training_pool_comparison(archive,erows)
    search=native_discovery()
    copies='strict_remaining_ligand_copies_20261121'
    grid_file=ROOT/'review'/copies/'independent_grid_summary.json'
    independent_grid=load(grid_file) if grid_file.is_file() else None
    if independent_grid:
        assert independent_grid['complete'] and independent_grid['geometry_sha256']==sha256(grid_file.with_name('geometry_cases.jsonl'))
        assert independent_grid['measurements_sha256']==sha256(grid_file.with_name('measurements.jsonl'))
    witness_path=OUT/'new_pocket_exclusion_summary.json'
    witnesses=load(witness_path) if witness_path.is_file() else None
    if witnesses:
        assert witnesses['witness_file_sha256']==sha256(OUT/'new_pocket_exclusion_witnesses.jsonl')
        for name,hashes in witnesses['input_hashes'].items():
            assert hashes['geometry_sha256']==sha256(ROOT/'review'/name/'geometry_cases.jsonl')
    transfer_name='strict_contact_holdout_cryptobench_20261121'
    transfer_folder=ROOT/'review'/transfer_name;transfer=None
    if (transfer_folder/'summary.json').is_file():
        audit_file=transfer_folder/'metadata_audit.jsonl';audit=read_jsonl(audit_file)
        selection=load(transfer_folder/'selection.json');result=load(transfer_folder/'summary.json')
        assert result['complete'] and result['strict_thresholds_unchanged'] and len(audit)==result['selected_specs']==selection['selected_specs']
        transfer=dict(selection=selection,result=result,metadata_reasons=dict(Counter(reason for r in audit for reason in set(r['reasons']))),
                      metadata_audit_sha256=sha256(audit_file),summary_sha256=sha256(transfer_folder/'summary.json'),
                      protocol_sha256=sha256(ROOT/'experiments'/transfer_name/'selection_protocol.json'))
    homolog_file=ROOT/'review/e6_heldout_family_audit_20261121/summary.json'
    homolog=load(homolog_file) if homolog_file.is_file() else None
    if homolog:
        assert homolog['complete'] and homolog['per_panel_sha256']==sha256(homolog_file.with_name('by_panel_and_split.jsonl'))
    direct={r['request_id']:r for r in read_jsonl(ROOT/'review/fixed_roi_blind_qa_20261119/per_request.jsonl')}
    agent_rows=read_jsonl(folder/(ROI+'.jsonl'))
    direct_matched=defaultdict(int)
    roi_families=defaultdict(lambda:dict(requests=0,agent_correct=0,direct_correct=0,actions=0))
    for row in agent_rows:
        d=direct[row['request_id']]
        assert (d['question_id'],d['group'],d['condition'])==(row['question_id'],row['group'],row['condition'])
        direct_matched[row['condition']]+=d['complete_correct']
        f=roi_families[row['group']]
        f['requests']+=1;f['agent_correct']+=row['complete_correct'];f['direct_correct']+=d['complete_correct'];f['actions']+=row['tool_actions']
    assert len(erows)==e6['actual']
    done=sum(r['complete'] for r in e6['units']);adapters=sum(r['adapter_verified'] for r in e6['units'])
    with ZipFile(archive) as z:
        turns=[g for n in z.namelist() if n.startswith(ROI+'/') and '/responses/' in n for g in json.loads(z.read(n))['generations']]
        costs=dict(generations=len(turns),input_tokens=sum(g['input_tokens'] for g in turns),
                   output_tokens=sum(len(g['output_ids']) for g in turns),elapsed_inference_seconds=sum(g['inference_seconds'] for g in turns))
    assert costs['generations']==roi['actual_generations']
    qualified=load(ROOT/'review/native_stable_diffraction_20261120/summary.json')
    distinct,=[r for r in read_jsonl(ROOT/'review/native_stable_diffraction_20261120/diffraction_audit.jsonl') if r['pair_id'] in qualified['eligible_selected']]
    receipt=load(ROOT/'review'/PRIMARY/'packet_receipt.json')
    assert (receipt['requests'],distinct['common_hkl'])==(66,19143)
    plan_file,=ROOT.glob('*Benchmark研究方案_20261006.md')
    plan_sha=sha256(plan_file)
    assert plan_sha==load(ROOT/'experiments/strict_verified_family_states_20261120/selection_protocol.json')['original_plan_sha256']
    jobs=job_accounting(score['slurm'])
    if all(v['completed'] for v in studies.values()):
        assert jobs['registered_jobs']==23 and jobs['all_reported_successful']
    proof=dict(as_of_hpc_local=score['slurm']['local_time'].strip(),scored_summary=(folder/'summary.json').relative_to(ROOT).as_posix(),
               scored_summary_sha256=sha256(folder/'summary.json'),archive=score['archive'],archive_sha256=score['sha256'],archive_bytes=score['bytes'],
               science={k:{p:v[p] for p in ('actual','expected','completed')} for k,v in studies.items()},
               job_accounting=jobs,roi_by_family=dict(roi_families),roi_cost=costs,e6_verified_updates=e6['verified_updates'],e6_adapters=adapters,e6_finished_units=done,
               e6_metrics=metrics,training_pool_comparison=pool_comparison,strict_pockets=strict,independent_diffraction=distinct,
               independent_strict_grid=independent_grid,new_pocket_exclusion_audit=witnesses,contact_holdout_task_transfer=transfer,actual_e6_family_overlap=homolog,
               native_pair_discovery=search,matched_direct_roi_correct=dict(direct_matched),
               source_plan_sha256=plan_sha,
               source_guide_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark_零基础分节讲解.md'))
    write(OUT/'latest_verified.json',proof)
    def ref(path):return '../../'+path
    lines=['# 同序列异构象基准的补充实跑结果','',
           f"模型输出归档采集于 {proof['as_of_hpc_local']}（北京时间）。回答数按已取回并评分的逐题输出统计，训练步数按实际梯度日志统计。"
           f"归档为 {score['bytes']:,} 字节，SHA-256 为 `{score['sha256']}`。[原始归档]({ref(score['archive'])}) · [逐项评分]({ref(proof['scored_summary'])}) · [机器可读核验记录](../../review/remaining_units_20261120/latest_verified.json)",
           '',f"实验编号和八周安排沿用 10 月 6 日研究方案。[研究方案]({ref(plan_file.name)}) · [零基础分节讲解](../../同序列异构象_蛋白质3D空间理解Benchmark_零基础分节讲解.md)",
           '','## 原方案 E1–E6','','| 实验 | 已核验的结果 | 仍缺或适用范围 |','|---|---|---|',
           '| E1 核心能力 | 接触主集 223 对、2,006 题、132 组。9B 单态输出 4,012 条，接触 PairAcc 33.89%。接触排序、多条件合取和界面组合请求 298 条已评分。连续口袋六家族直接问答 36/36 | 新严格开闭家族盲测仍需合格阳性 |',
           '| E2 输入消融 | 连续口袋直接完整坐标 0/6、给定几何事实 6/6；原生位置诊断 42/42 已评分 | 新增五选一原生读出按下表报告 |',
           '| E3 必要对照 | 连续口袋交换事实 6/6、刚体变换坐标 0/6、匹配序列 0/6。原生重编号、匿名化、缺失、A/A 等保留原题逐项判分 | 位置诊断的合成控制有 6 个独立问题 |',
           f"| E4 工具作用 | 门控 7 题固定流程 7/7，自主工具 6/7、14 次调用。连续口袋同题固定程序 36/36，直接模型 36/36 已评分，自主工具分支 {line_done(roi)} 条已评分 | 这批自主工具实际调用 {roi['executed_tool_actions']} 次 |",
           f"| E5 表示瓶颈 | ESM3、DPLM2 探针、重建、学习曲线及既有 5 家族原生面板。三个异源复合物五选一 {line_done(native)} 条，新增酵母四链原生问答 {line_done(four)} 条 | 酵母六题为稳定对照，新增重排阳性家族为 0 |",
           f"| E6 迁移改进 | 原 57 对开发集四组各三种子已完成。扩展至 100 对后实测 {e6['verified_updates']}/768 次更新、{line_done(e6)} 条回答、{done}/12 个完整训练与评测单元 | 固定诊断集 64 题、32 组；新增严格阳性家族的迁移尚无分母 |",
           '','旧批完整数值、同题条件和逐题文件见[上一版实跑报告](EXPERIMENT_STATUS_20261120.md)。门控扩展的 Fold2Reason 双态 0/7、给定事实 6/7，使用与 9B 一致的直接提示。[门控同题基线](EXPERIMENT_STATUS_20261118.md)',
           '','## 连续口袋的自主工具评测','','| 六家族输入 | 已回答 | 合法 JSON | 自主工具分支完整正确 | 直接模型在同题完整正确 |','|---|---:|---:|---:|---:|']
    for r in roi['by_condition']:
        lines.append(f"| {CONDITIONS[r['condition']]} | {r['n']}/6 | {r['json_valid']} | {r['complete_correct']}/{r['n']} | {direct_matched[r['condition']]}/{r['n']} |")
    if roi['completed'] and not roi['executed_tool_actions']:
        lines+=['',f"在允许自主调用的条件下，Qwen3.5-9B 在全部 36 个请求中均直接作答，调用次数为零。完整正确 {sum(f['agent_correct'] for f in roi_families.values())}/36，原直接问答为 {sum(direct_matched.values())}/36，固定程序为 36/36。两个模型条件的提示存在工具说明差异，分数差不能归因于工具运算。",
                '', '| 留出家族 | 自主分支完整正确 | 原直接问答完整正确 | 实际调用次数 |','|---|---:|---:|---:|']
        for g,v in sorted(roi_families.items()):
            lines.append(f"| {g} | {v['agent_correct']}/{v['requests']} | {v['direct_correct']}/{v['requests']} | {v['actions']} |")
    lines+=['',f"同一模型可主动请求测量 A 或 B，每题至多三次。已回收 {costs['generations']} 次生成、{roi['executed_tool_actions']} 次实际工具调用，输入共 {costs['input_tokens']:,} token，输出 {costs['output_tokens']:,} token，各次模型生成时间合计 {costs['elapsed_inference_seconds']/3600:.2f} 小时。纯序列对照的 8 个几何字段都应答 `null`，这项得分反映模型能否识别证据不足。"
            '[工具输入复算](../../review/roi_agent_20261120/tool_validation.json)',
            '','## 原生多链读出','','| 四种输入 | 已回答 | 贪心首 token 为合法选项 | 贪心选对 | 限定在五个选项内选对 |','|---|---:|---:|---:|---:|']
    for r in native['by_condition']:
        lines.append(f"| {NATIVE_INPUTS[r['condition']]} | {r['n']} | {r['valid']} | {r['greedy_correct']} | {r['restricted_correct']} |")
    lines+=['','三个既有异源复合物共 26 道题，每题比较 4 种输入和 2 种选项顺序。选项内读出将每个字母带空格与不带空格的两个 token 概率相加。以下按同题成对统计，只有两种顺序的实际输出均已取回，才进入该行分母。'
            '[坐标独立复算](../../review/native_contact_readout_20261120/coordinate_validation.json)',
            '', '| 输入 | 两种顺序回齐的题数 | 贪心两次均正确 | 限定选项两次均正确 | 限定选项两次选择同一语义类别 |','|---|---:|---:|---:|---:|']
    for r in native['by_question_both_permutations']:
        lines.append(f"| {NATIVE_INPUTS[r['condition']]} | {r['n']}/26 | {r['greedy_both']}/{r['n']} | {r['restricted_both']}/{r['n']} | {r['restricted_agrees']}/{r['n']} |")
    lines+=['',f"新增酵母复合物使用 5CIC／5CID，A₂B₂ 每态共 804 残基，按四组可能的异型链组合取最小距离。6 道题含 3 道保持接触、3 道保持不接触。两实验有 {distinct['common_hkl']:,} 个共同反射，振幅相关系数 {distinct['pearson_measured_amplitudes']:.3f}。两态为同一已沉积构建体，配体条件不同。相对既有五个原生面板家族独立，其中一个 CATH 超家族在较广历史基准中出现。"
            '[衍射审计](../../review/native_stable_diffraction_20261120/diffraction_audit.jsonl) · [RCSB 5CIC](https://www.rcsb.org/structure/5CIC) · [RCSB 5CID](https://www.rcsb.org/structure/5CID)',
            '',f"11 种输入控制的四链实验已评分 {line_done(four)}，其中 {sum(r['complete_answer_correct'] for r in four['by_condition'])} 条完整正确。初选的 4P4Q／5CIF 晶胞相同，已匹配反射振幅完全相关，独立性未通过，列为技术对照。该对照独立记录 {line_done(old)} 条，完整正确 {sum(r['complete_answer_correct'] for r in old['by_condition'])} 条。",
            '', '| 酵母四链输入 | 已评分／冻结题数 | 合法 JSON | 全字段正确 |','|---|---:|---:|---:|']
    four_rows={r['condition']:r for r in four['by_condition']}
    for condition,label in FOUR_CHAIN_INPUTS.items():
        row=four_rows.get(condition,{'n':0,'json_valid':0,'complete_answer_correct':0})
        lines.append(f"| {label} | {row['n']}/6 | {row['json_valid']} | {row['complete_answer_correct']} |")
    lines+=['',f"结构发现各批去重后核查 {search['distinct_physical_pairs']} 个物理配对。补查模式生物完整装配和同伴蛋白的其它沉积条目，共新增 {sum(v['new_pairs'] for v in search['new_cohorts'].values())} 个此前未查配对。按两态完整主链和 7／9 Å 裕量检查，新增获得或失去接触的配对 {sum(v['full_change_pairs'] for v in search['new_cohorts'].values())} 个。"
            '[整装配检查](../../review/native_model_organism_assemblies_20261120/summary.json) · [同伴蛋白扩查](../../review/native_model_organism_siblings_20261120/summary.json)']
    animals=search['new_cohorts'].get('native_reference_animals_20261121')
    if animals:
        lines+=['',f"另查 8 个模式动物物种的 {animals['source_entries']} 个高分辨率沉积条目，能为两种完全相同的蛋白构建体配出两态的有 {animals['pairs']} 对。"
                '[逐条结构筛查](../../review/native_reference_animals_20261121/summary.json)']
    lines += [
            '','## 100 对开发集的四组训练','',
            '开发集 1,024 题，942 题／17 组用于训练，82 题／4 组作为验证；与固定评测集重合 0。每组使用种子 7、17、27，每种子抽 128 道训练题，64 次更新。每个适配器在同一组 224 个请求上评测，基础模型另有 224 个请求。'
            '[开发集输入核验](../../review/e6_development100_20261120/input_summary.json)',
            '',f"已验收 {adapters} 个训练结束的适配器，其中 {done} 个已完成全部 224 个评测请求。重跑的基础模型与上批同题逐 token 一致 {pool_comparison['identical_base_token_sequences']}/{pool_comparison['matched_base_requests']}。下表只纳入已回齐 224 条的运行，单态联合正确要求同题 A、B 均完整正确。各训练组集齐三个种子时列出均值与样本标准差。",
            '','| 完整运行 | 扩展训练池后双态完整正确 | 原 57 对训练池同种子双态完整正确 | 扩展后单态两态均完整正确 |','|---|---:|---:|---:|']
    for name,v in metrics['verified_full_runs'].items():
        a,b=v['paired'],v['single_both']
        old_score=pool_comparison['complete_run_comparisons'][name]['old_correct']
        lines.append(f"| {name} | {a['success']}/{a['denominator']} | {old_score}/{a['denominator']} | {b['success']}/{b['denominator']} |")
    if metrics['three_seed_metrics'] and 'base' in metrics['verified_full_runs']:
        lines+=['','| 训练组 | 双态完整正确率（三种子均值 ± 样本标准差） | 相对基础模型的完整正确率差，百分点（95% 区间） | 相对基础模型的状态标签正确率差，百分点（95% 区间） |',
                '|---|---:|---:|---:|']
        def interval(data):
            lo,hi=data['paired_group_bootstrap_ci95']
            return f"{100*data['macro_delta']:+.2f}（{100*lo:+.2f} 至 {100*hi:+.2f}）"
        for arm in ('single_state','paired','paired_plus_invariance','paired_plus_evidence'):
            if arm not in metrics['three_seed_metrics']:continue
            v=metrics['three_seed_metrics'][arm];d=v['against_base']
            lines.append(f"| {ARMS[arm]} | {v['mean']*100:.2f}% ± {v['sample_sd']*100:.2f}% | {interval(d['complete_answer_correct'])} | {interval(d['labels_correct'])} |")
        lines+=['','同一题先对三个种子取平均，再用同题基础模型作配对比较。按 32 个保守组重采样 5,000 次得到 95% 区间。区间描述组间取样不确定性，种子间波动另列为标准差。']
    lines+=['','## 独立家族的严格口袋开闭','','| 来源 | 进入配对筛查 | 原子检查位点 | 完整网格 | 严格阳性位点 |','|---|---:|---:|---:|---:|']
    for name, batch in strict['cohorts'].items():
        s=batch['summary']
        lines.append(f"| [{batch['label']}](../../review/{name}/summary.json) | {s['selected_specs']} | {s['fixed_sites']} | {s['complete_grid_sites']} | {s['admitted_strict_sites']} |")
    for name in ('strict_animal_proteomes_20261121','strict_apobind_remainder_20261121','strict_apobind_siblings_20261121','strict_alternate_references_20261121'):
        if name not in strict['cohorts']:continue
        folder=ROOT/'review'/name
        sel=load(folder/'selection.json');s=strict['cohorts'][name]['summary']
        if name.startswith('strict_animal'):
            body=(f"新增七个动物物种的 {sel['reviewed_accessions']:,} 个已审校 accession 中，有 {sel['matched_source_rows']:,} 条来源记录符合预筛，"
                  f"{sel['unused_specs']:,} 个未测规格进入家族检查，{s['qualified_parents']} 个通过。原子检查的 {s['fixed_sites']} 个位点均因局部原子缺失或有歧义而排除。")
        elif name.startswith('strict_apobind_remainder'):
            body=(f"APObind 的固定版本社区索引提供 {sel['source_rows']:,} 条构象配对编号。几何核验使用 RCSB 原始沉积原子。剔除历史配对等后，{sel['unused_directional_pairs']:,} 对进入 ECOD 检查。"
                  f"{sel['novel_matching_ECOD_pairs']} 对具有与已用家族隔离的匹配链，逐一核查了 {sel['metadata_entries_returned']} 个 RCSB 条目。"
                  f"{s['qualified_parents']} 个规格通过全部家族与构建体检查，{s['fixed_sites']} 个关联位点进入原子检查。其中 22 个局部原子不完整或有歧义，6 个配体原子有歧义，4 个无法确定入口的 Cα。"
                  "[APObind 原作者项目](https://github.com/devalab/Apobind) · ")
        elif name.startswith('strict_apobind_siblings'):
            body=(f"对上述两批中通过家族检查的全部参考链和配体，再查 {len(sel['accessions'])} 个 accession 的 {sel['source_entries']} 个 RCSB 条目。"
                  f"固定参考链、配体和已沉积构建体后，{sel['distinct_pairs']} 个此前未取样的物理配对提供 {sel['selected_specs']} 个取样规格。"
                  f"{s['fixed_sites']} 个位点进入原子检查，{s['complete_grid_sites']} 个完成全部网格，{s['admitted_strict_sites']} 个达到严格准入标准。")
        else:
            body=(f"同一批 {sel['source_entries']} 个 RCSB 条目还可交换参考构象。对每个合格结构对穷举两个方向、所有目标链副本，以及仅出现在参考态的配体。"
                  f"剔除 {sel['previously_registered_specs']} 个已登记规格后，另有 {sel['selected_specs']} 个规格，覆盖 {sel['selected_pairs']} 个结构对。"
                  f"其中 {s['fixed_sites']} 个位点通过配体关联检查，{s['admitted_strict_sites']} 个获得严格开闭标签。")
        lines+=['',body+f"[来源和取样分母](../../review/{name}/selection.json) · [逐位点判定](../../review/{name}/geometry_cases.jsonl)"]
    if witnesses:
        reasons=defaultdict(int)
        for cohort in witnesses['cohorts'].values():
            for reason,count in cohort['by_exclusion'].items():reasons[reason]+=count
        lines+=['',f"从原始 mmCIF 坐标独立核验了上述四批的 {witnesses['confirmed_exclusions']}/{witnesses['sites']} 个位点的排除依据。"
                f"{reasons['local_atoms_incomplete_or_ambiguous']} 个可定位到局部缺失或有歧义的蛋白原子，"
                f"{reasons['ValueError:ambiguous_ligand_atoms']} 个存在配体多构象或占有率不足，"
                f"{reasons['ValueError:unresolved_aperture_CA']} 个缺少计算入口所需的可解析 Cα。"
                '[逐位点原子证据](../../review/remaining_units_20261120/new_pocket_exclusion_witnesses.jsonl) · [复核分母](../../review/remaining_units_20261120/new_pocket_exclusion_summary.json)']
    if transfer:
        sel,r=transfer['selection'],transfer['result'];d=transfer['metadata_reasons']
        lines+=['','### 既有接触留出家族上的跨任务评测','',
                f"沿用原先指定的 {sel['previously_declared_CATH']} 个接触留出家族，从 CryptoBench 全部 {sel['source_rows']:,} 条作者标注中寻找新的口袋构象对，保护实际 E6 训练和验证家族，并排除既有结构和已测配对。"
                f"共匹配 {sel['candidate_pairs']} 个结构对、{sel['selected_specs']} 个链与配体规格。{d.get('outside_model_organism_scope',0)} 个超出已登记的模式生物范围，"
                f"{d.get('deposited_construct_or_length',0)} 个未通过两态沉积构建体或长度检查，其中 {d.get('prior_Pfam_or_sequence',0)} 个同时命中已有 Pfam 或序列。"
                f"通过筛查的规格为 {r['qualified_parents']}，新增严格位点为 {r['admitted_strict_sites']}。这些家族有接触任务的历史，单列为跨任务评测。"
                f"[来源与分母](../../review/{transfer_name}/selection.json) · [逐条排除依据](../../review/{transfer_name}/metadata_audit.jsonl)",'','### 累计严格筛查与既有面板']
    if copies in strict['cohorts']:
        s=strict['cohorts'][copies]['summary']; reg=load(ROOT/'review'/copies/'selection.json')
        lines+=['',f"配体和链副本批次穷举了这组构建体的 {reg['all_possible_specs']} 个取样规格。除去已检查或已选的 {reg['previously_selected_or_checked']} 个，新增 {s['selected_specs']} 个规格，覆盖 {reg['unordered_pairs']} 个先前出现过的物理配对。{s['qualified_parents']} 个规格通过家族、构建体和同伴蛋白检查。{s['fixed_sites']} 个关联位点中，{s['complete_grid_sites']} 个完成全部适用网格条件，共 {s['measurements']} 组测量。"
                '[取样分母](../../review/strict_remaining_ligand_copies_20261121/selection.json) · [几何逐位点记录](../../review/strict_remaining_ligand_copies_20261121/geometry_cases.jsonl)']
    if independent_grid:
        g=independent_grid
        lines+=['',f"对这 {g['recomputed_aperture_sites']} 个可测位点，直接从沉积坐标复算入口距离，并用独立 KD 树网格算法核对主条件的 {g['primary_grid_state_comparisons']} 次单态体积与端点集合。方向检查通过 {g['directional_agreement_pass']} 个；同时达到 50 Å³ 和 20% 相对差的位点有 {g['primary_volume_pass']} 个。"
                '[独立坐标及体积复算](../../review/strict_remaining_ligand_copies_20261121/independent_grid_summary.json)']
    if homolog:
        by=homolog['overlap_by_panel']
        display={'continuous/':'连续口袋','historical_strict/':'既有严格开闭','candidate/':'待筛口袋 accession','native/':'酵母四链'}
        lines+=['',f"另以 E6 实际开发池的 {homolog['train_pairs']} 个训练候选对和 {homolog['validation_pairs']} 个验证对核查两态及同伴蛋白。重叠计入共用的 PDB、完全相同或达到 MMseqs2 阈值的序列、CATH 超家族、Pfam 家族或 ECOD H 组。未标注的链只能评价其余可用证据。"
                '[逐家族、逐划分核验](../../review/e6_heldout_family_audit_20261121/by_panel_and_split.jsonl) · [注释覆盖率](../../review/e6_heldout_family_audit_20261121/summary.json)',
                '', '| 核查对象 | 组数或 accession 数 | 与 E6 训练池检出重叠 | 与 E6 验证集检出重叠 |','|---|---:|---:|---:|']
        for prefix,label in display.items():
            subset=[v for name,v in by.items() if name.startswith(prefix)]
            lines.append(f"| {label} | {len(subset)} | {sum('train' in v for v in subset)} | {sum('validation' in v for v in subset)} |")
        historical=[('PLA2','PF00068','review/cluster_execution_20261113/snapshot_all_0313/prefill_v2/scored'),
                    ('TAF1','PF00439','review/cluster_execution_20261113/snapshot_all_0313/prefill_v2/scored'),
                    ('Fab','CATH:2.60.40.10','review/experiments_20261115/scored_complete/fab')]
        lines+=['','既有严格开闭题的逐家族回看如下。三个家族此前已按各自批次筛选和作答，这些历史回答可用于追溯与训练池的关系。两个 TAF1 配对共用 7K1P。',
                '', '| 家族与原评分 | 构象对 | 原子坐标完整正确 | 给定事实完整正确 |','|---|---:|---:|---:|']
        for label,group,folder_name in historical:
            f=ROOT/folder_name
            final_score=load(f/'summary.json')
            assert final_score['complete'] and final_score['actual_responses']==final_score['requests'] and final_score['missing']==0
            rr=[r for r in read_jsonl(f/'per_request.jsonl') if r['group']==group]
            qs=len({r['pair_id'] for r in rr})
            assert qs and len(rr)==6*qs and len({r['request_id'] for r in rr})==len(rr) and not any(r['missing'] for r in rr)
            def correct(condition):
                part=[r for r in rr if r['condition']==condition]
                assert len(part)==qs
                return sum(r['complete_answer_correct'] for r in part)
            lines.append(f"| [{label}]({ref(folder_name+'/per_request.jsonl')}) | {qs} | {correct('full_atoms')}/{qs} | {correct('facts')}/{qs} |")
    blind_status='新增家族盲测仍无合格题目。' if strict['new_admitted_sites']==0 else '新准入位点的独立复算、家族隔离和盲测结果另作核验。'
    lines+=['',f"CryptoBench 作者标注来源共 5,493 条。七个参考蛋白组取自 67,053 个已审校 accession，对 CryptoBank 的 5,989,860 个来源行筛查，预筛得到的 331 个候选对已核完。3K7R／1CC8 的 BEN 位点完成 36 种几何设定，未通过严格联合阈值。各批按实际进入位点几何检查的物理采样键与无序 PDB 对分别去重，累计 {strict['cumulative_geometry_specs']:,} 个规格、{strict['cumulative_unordered_PDB_pairs']:,} 个结构对。表中配体、链副本和不同敏感性条件可来自同一对结构。筛选新家族时沿用已登记的全部历史暴露家族排除表，范围包括原训练集、开发集和既有留出题。新增严格阳性位点 {strict['new_admitted_sites']}。既有严格结果为 4 对、3 家族、24 条问答。{blind_status}"
            '[既有严格面板](POCKET_NATIVE_RESULTS_20261115.md) · [筛查去重与输入哈希](../../review/remaining_units_20261120/latest_verified.json)',
            '','## 原八周验收','','| 周次 | 完成工作与当前范围 |','|---|---|',
            '| 第 1 周 | 先导集、序列与残基映射、来源与排除清单；完成公开来源和模式蛋白组的扩大筛查。 |',
            '| 第 2 周 | 接触、门控、界面和口袋几何独立复算；六家族连续口袋 144 个原始敏感性条件，新增严格候选的几何见上表。 |',
            '| 第 3 周 | 模型输入审计，实跑匹配序列、交换、重编号、匿名化、刚体变换和缺失证据对照。 |',
            '| 第 4 周 | 扩展开发集 100 对、1,024 题、21 组，冻结家族划分、模板和训练抽样。 |',
            f"| 第 5 周 | 接触主集、298 条组合问答及门控基线已评分。六家族连续口袋直接模型和固定流程各 36 条，自主工具已评分 {line_done(roi)}。 |",
            f"| 第 6 周 | 编码探针、重建、42 条位置对照，三个既有复合物的五选一读出已评分 {line_done(native)}，新增四链全长输入已评分 {line_done(four)}。 |",
            f"| 第 7 周 | 原 57 对四组训练已完成。100 对扩展训练已验收 {done}/12 个训练评测单元。新严格阳性家族的迁移估计仍缺。 |",
            '| 第 8 周 | [论文草稿](../eight_week_completion_20261110/MANUSCRIPT.md)、[数据卡](../eight_week_completion_20261110/DATA_CARD.md)、[复现说明](../eight_week_completion_20261110/REPRODUCE.md)及本轮原始输出和逐题评分已归档。 |','']
    if jobs['last_successful_end']:
        lines+=['','## 算力中心作业回执','',
                f"本归档登记 {jobs['registered_jobs']} 个作业。Slurm 记录 {jobs['successful_jobs']} 个以 COMPLETED、退出码 0:0 结束，最后结束时间为 {jobs['last_successful_end'].replace('T',' ')}（北京时间）。已成功结束作业的分配核时合计 {jobs['allocated_cpu_hours_completed_jobs']:.2f} CPU 核时。"
                f"[逐作业记录和逐题分母]({ref(proof['scored_summary'])})",'']
    write(DOC,'\n'.join(lines))
    print(proof['as_of_hpc_local'],strict['cumulative_geometry_specs'],strict['cumulative_unordered_PDB_pairs'],proof['science'])


if __name__=='__main__':report()
