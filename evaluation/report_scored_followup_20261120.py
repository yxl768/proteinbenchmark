"""Publish the current E1–E6 status from the two scored archive receipts."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from conformation_grounding.io import ROOT, load, read_jsonl, sha256

OUT = ROOT/'review/followup_20261120'
DOCS = ROOT/'docs/md_reaudit_20261114'
SEARCH = 'strict_family_search_20261120'
PROMISE = 'strict_promise_20261120'
MOTION = 'strict_motion_search_20261120'
REMAINDER = 'strict_motion_remainder_20261120'
TASKS = {
    'native': ('native_position_ablation_20261119','np19_position_results','20569634',42,419013,59,
               '7055f733215e38e30a3b3dbb71ed2328c3b3df40e87086a3f52c1e16ede40e8a'),
    'roi': ('fixed_roi_blind_qa_20261119','roi19_continuous_results','20570847',36,361985,74,
            'd8e7169da269fd8a0f8668557afe31ee08f08d06fb94e5067aab9ce0ab59d8ec'),
}
CONDITIONS = {'full_atoms':'完整原子坐标','facts':'已给几何事实','swapped_facts':'几何事实交换 A/B',
              'se3_full_atoms':'坐标经刚体变换','sequence':'逐题匹配序列','missing_B_facts':'缺失 B 的几何事实'}


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not isinstance(data,str): data=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    temp=path.with_suffix(path.suffix+'.writing'); temp.write_text(data,encoding='utf8'); temp.replace(path)


def relative(path):return path.relative_to(ROOT).as_posix()


def remote_result(mode):
    name,stem,job,count,size,member_count,expected=TASKS[mode]
    run=ROOT/'review'/name; exp=ROOT/'experiments'/name; archive=run/'received'/(stem+'.zip')
    score=load(run/'scored_summary.json'); per=read_jsonl(run/'per_request.jsonl'); plan=load(exp/'scoring_plan.json')
    assert archive.stat().st_size==size and sha256(archive)==expected==score['archive_sha256']
    assert sha256(ROOT/'evaluation/score_followup_20261119.py')==plan['scorer_sha256']
    assert score['complete'] and score['terminal_requests']==score['raw_outputs_redecoded']==len(per)==count
    with ZipFile(archive) as z:
        assert len(set(z.namelist()))==len(z.namelist())==member_count and z.testzip() is None
        manifest=json.loads(z.read('archive_manifest.json'))['files']; assert set(manifest)|{'archive_manifest.json'}==set(z.namelist())
        for n,v in manifest.items():
            raw=z.read(n); assert len(raw)==v['bytes'] and hashlib.sha256(raw).hexdigest()==v['sha256']
        frozen={json.loads(line)['request_id'] for line in z.read('requests.jsonl').splitlines()}
        answered={Path(n).stem for n in z.namelist() if '/responses/' in n and n.endswith('.json')}
        assert len(frozen)==len(answered)==count and frozen==answered=={r['request_id'] for r in per}
        collection=json.loads(z.read('collection_receipt.json'))
        assert collection['complete'] and collection['response_count']==count and collection['accounting']==score['accounting']
        job_record,=collection['accounting']; assert (job_record['JobIDRaw'],job_record['State'],job_record['ExitCode'])==(job,'COMPLETED','0:0')
    if mode=='native':
        assert sha256(ROOT/'review/native_positive_calibration_20261119/received/nc19_results.zip')==plan['native_old_raw_reference_sha256']
        assert score['position_traces_verified']==42 and len(score['within_run_pairs'])==18
    checks=score['by_condition']
    for c in checks:
        selected=[r for r in per if r['condition']==c['condition'] and r.get('position_policy')==c.get('position_policy') and c.get('kind','all') in ('all',r.get('kind'))]
        assert len(selected)==c['n']
        for field in ['json_valid','schema_valid','complete_correct','at_token_limit']:
            assert sum(r[field] for r in selected)==c[field]
    receipt=dict(job=job,state='COMPLETED',exit_code='0:0',remote_state_last_verified='COMPLETED',
                 local_archive_present=True,local_scored_summary_present=True,remote_requests_completed=count,
                 remote_actual_outputs_currently_verified=count,current_local_retrieved_outputs=count,current_local_scored_outputs=count,
                 archive=relative(archive),remote_archive_sha256=expected,remote_archive_bytes=size,remote_archive_members=member_count,
                 remote_sha_source='HPC collector output verified in the logged-in file/terminal session',
                 scored_summary=relative(run/'scored_summary.json'),scored_summary_sha256=sha256(run/'scored_summary.json'),
                 per_request=relative(run/'per_request.jsonl'),per_request_sha256=sha256(run/'per_request.jsonl'),
                 requests=count,allocated_cpu_hours=score['allocated_cpu_hours'],gpu_hours=0,
                 start=job_record['Start'],end=job_record['End'],accounting=job_record,
                 by_condition=checks,scorer_sha256=plan['scorer_sha256'],collector_sha256=collection['collector_sha256'])
    write(run/'received/transfer_receipt.json',receipt)
    return receipt,score


def strict_search():
    exp=ROOT/'experiments'/SEARCH; out=ROOT/'review'/SEARCH
    if not (out/'summary.json').is_file():return None
    sample=load(exp/'source_sample.json'); metadata=read_jsonl(out/'metadata_audit.jsonl'); parents=load(exp/'ecod_qualified_candidates.json')
    sites=read_jsonl(out/'geometry_cases.jsonl'); admitted=load(exp/'admitted_cases.json'); s=load(out/'summary.json')
    assert s['complete'] and len(metadata)==len(sample)==s['selected_specs']
    assert len(parents)==s['qualified_parents'] and len(sites)==s['fixed_sites'] and len(admitted)==s['admitted_strict_sites']
    assert len({q['physical_sampling_sha256'] for q in sample})==len(sample)
    assert len({q['candidate']['site_sampling_sha256'] for q in sites})==len(sites)
    for p,h in load(exp/'raw_inputs.lock.json')['files'].items():assert sha256(ROOT/p)==h
    old=load(OUT/'strict_and_continuous_reconciliation.json'); oldpairs=set(); oldkeys=set()
    for n,h in old['source_files_sha256'].items():
        if not n.endswith('.jsonl'):continue
        assert sha256(ROOT/n)==h
        for r in read_jsonl(ROOT/n):
            c=r['candidate'];oldpairs.add(tuple(sorted((c['apo'],c['holo']))));oldkeys.add(c.get('parent_physical_sampling_sha256',c['physical_sampling_sha256']))
    assert len(oldpairs)==old['cumulative_unordered_PDB_pairs'] and len(oldkeys)==old['cumulative_geometry_specs']
    pairs={tuple(sorted((s['candidate']['apo'],s['candidate']['holo']))) for s in sites}
    keys={s['candidate']['parent_physical_sampling_sha256'] for s in sites}
    fam=sorted({r['candidate']['conservative_family'] for r in admitted})
    cohorts={}
    for cohort in sorted({q['cohort'] for q in sample}):
        src=[q for q in sample if q['cohort']==cohort]; ids={q['physical_sampling_sha256'] for q in src}
        audited=[a for a in metadata if a['candidate_id'] in ids]
        cohorts[cohort]=dict(source_specs=len(src),accessions=len({q['uniprot_id'] for q in src}),
            metadata_passed=sum(not a['reasons'] for a in audited),family_qualified_parents=sum(q['physical_sampling_sha256'] in ids for q in parents),
            explicit_sites=sum(q['candidate']['parent_physical_sampling_sha256'] in ids for q in sites),
            strict_sites=sum(q['candidate']['parent_physical_sampling_sha256'] in ids for q in admitted),
            metadata_reasons_nonexclusive=dict(sorted(Counter(why for a in audited for why in set(a['reasons'])).items())))
    result=dict(complete=True,cohorts=cohorts,accessions=len({s['uniprot_id'] for s in sample}),
                newly_admitted_domain_sets=fam,new_family_blind_model_questions=0,geometry=s,
                prior_geometry_specs=len(oldkeys),prior_unordered_pairs=len(oldpairs),new_geometry_specs=len(keys-oldkeys),
                new_geometry_unordered_pairs=len(pairs-oldpairs),cumulative_geometry_specs=len(oldkeys|keys),
                cumulative_unordered_pairs=len(oldpairs|pairs),
                technical_domain_errors=load(out/'family_summary.json')['metadata_errors'],
                registry_sha256=sha256(exp/'exclusion_registry.json'),selection_sha256=sha256(exp/'source_sample.json'),
                metadata_audit_sha256=sha256(out/'metadata_audit.jsonl'),geometry_audit_sha256=sha256(out/'geometry_cases.jsonl'))
    write(out/'reconciliation.json',result);return result


def geometry_ids(rows):
    keys, pairs = set(), set()
    for row in rows:
        case = row['candidate']
        keys.add(case.get('parent_physical_sampling_sha256', case['physical_sampling_sha256']))
        pairs.add(tuple(sorted((case['apo'], case['holo']))))
    return keys, pairs


def reconcile_strict_cohorts():
    historical = load(OUT/'strict_and_continuous_reconciliation.json')
    keys, pairs, hashes = set(), set(), {}
    for resource, expected in historical['source_files_sha256'].items():
        if resource.endswith('.jsonl'):
            assert sha256(ROOT/resource) == expected
            batch_keys, batch_pairs = geometry_ids(read_jsonl(ROOT/resource))
            keys.update(batch_keys)
            pairs.update(batch_pairs)
    assert (len(keys), len(pairs)) == (historical['cumulative_geometry_specs'], historical['cumulative_unordered_PDB_pairs'])
    previous = dict(geometry_specifications=len(keys), unordered_PDB_pairs=len(pairs))
    cohorts = {}
    for name in (SEARCH, PROMISE, MOTION, REMAINDER):
        exp, out = ROOT/'experiments'/name, ROOT/'review'/name
        measures = read_jsonl(out/'measurements.jsonl')
        metadata = read_jsonl(out/'metadata_audit.jsonl')
        chemistry = read_jsonl(out/'chemical_admission.jsonl')
        sites = read_jsonl(out/'geometry_cases.jsonl')
        parents = load(exp/'ecod_qualified_candidates.json')
        sample = load(exp/'source_sample.json')
        admitted = load(exp/'admitted_cases.json')
        summary = load(out/'summary.json')
        assert summary['complete'] and summary['strict_thresholds_unchanged']
        for resource, expected in load(exp/'raw_inputs.lock.json')['files'].items():
            assert sha256(ROOT/resource) == expected
        assert sha256(exp/'exclusion_registry.json') == sha256(ROOT/'experiments'/SEARCH/'exclusion_registry.json')
        source_ids = {r['physical_sampling_sha256'] for r in sample}
        parent_ids = {r['physical_sampling_sha256'] for r in parents}
        eligible = {r['candidate_id'] for r in metadata if not r['reasons']}
        assert {r['candidate_id'] for r in metadata} == source_ids
        assert len(source_ids) == len(metadata) == len(sample) == summary['selected_specs']
        assert parent_ids <= eligible and len(parent_ids) == summary['qualified_parents']
        site_ids = {r['candidate']['site_sampling_sha256'] for r in sites}
        assert site_ids == {s['site_sampling_sha256'] for s in load(exp/'fixed_site_candidates.json')}
        assert len(site_ids) == len(sites) == summary['fixed_sites']
        assert len(measures) == summary['measurements'] and all(r['site_id'] in site_ids for r in measures)
        assert len(chemistry) == summary['geometric_positives']
        assert {r['site_id'] for r in chemistry if r['admitted']} == {r['candidate']['site_sampling_sha256'] for r in admitted}
        assert len(admitted) == summary['admitted_strict_sites']
        assert sum(bool(r.get('checks')) for r in sites) == summary['complete_grid_sites']
        new_keys, new_pairs = geometry_ids(sites)
        assert new_keys <= parent_ids
        family = load(out/'family_summary.json')
        cohorts[name] = dict(geometry=summary, metadata_passed=len(eligible), new_geometry_specs=len(new_keys-keys),
            new_unordered_pairs=len(new_pairs-pairs), technical_domain_errors=family['metadata_errors'],
            family_status_counts=family['status_counts'],
            metadata_reasons_nonexclusive=dict(sorted(Counter(reason for r in metadata for reason in set(r['reasons'])).items())))
        keys.update(new_keys)
        pairs.update(new_pairs)
        for path in (exp/'selection_protocol.json', exp/'source_sample.json', exp/'raw_inputs.lock.json',
                     exp/'ecod_qualified_candidates.json', exp/'admitted_cases.json', out/'metadata_audit.jsonl',
                     out/'geometry_cases.jsonl', out/'measurements.jsonl', out/'chemical_admission.jsonl', out/'summary.json'):
            hashes[relative(path)] = sha256(path)
    audit_path = ROOT/'review'/SEARCH/'independent_exclusions.json'
    audit = load(audit_path)
    assert audit['exact_construct_matches'] == sum(r['exact_match'] for r in audit['pairs'])
    assert audit['with_nonunit_occupancy'] == sum(r['nonunit_occupancy_records'] > 0 for r in audit['sites'])
    assert audit['with_alternative_coordinates'] == sum(r['alternate_position_records'] > 0 for r in audit['sites'])
    assert len(audit['sites']) == audit['ambiguous_site_requests_confirmed'] == cohorts[SEARCH]['geometry']['fixed_sites']
    cohorts[SEARCH]['independent_mmcif_review'] = {k: v for k, v in audit.items() if k not in ('sources_sha256', 'pairs', 'sites')}
    promise_path = ROOT/'review'/PROMISE/'source_row_audit.jsonl'
    promise_rows = read_jsonl(promise_path)
    promise = load(promise_path.with_name('selection.json'))
    assert len(promise_rows) == promise['source_rows'] == len({r['source_row'] for r in promise_rows})
    assert dict(Counter(r['decision'] for r in promise_rows)) == promise['per_decision']
    cohorts[PROMISE]['selection'] = promise
    motion_path = ROOT/'review'/MOTION/'current_scope_audit.jsonl'
    motion = load(motion_path.with_name('selection.json'))
    assert motion['ranked_before_current_metadata'] == len(read_jsonl(motion_path))
    assert motion['source_specs'] == cohorts[MOTION]['geometry']['selected_specs']
    cohorts[MOTION]['selection'] = motion
    tail_path = ROOT/'review'/REMAINDER/'current_scope_audit.jsonl'
    remainder = load(tail_path.with_name('selection.json'))
    assert remainder['remaining_source_pairs'] == len(read_jsonl(tail_path))
    assert remainder['prior_ranking_replayed'] == motion['ranked_before_current_metadata']
    assert remainder['unexamined_source_pairs'] == 0
    assert remainder['source_specs'] == cohorts[REMAINDER]['geometry']['selected_specs']
    assert remainder['remaining_source_pairs'] + remainder['prior_ranking_replayed'] == motion['unused_domain_qualified_pairs']
    primary_ids = {r['id'] for r in read_jsonl(motion_path)}
    assert primary_ids.isdisjoint(r['id'] for r in read_jsonl(tail_path))
    cohorts[REMAINDER]['selection'] = remainder
    for path in (audit_path, promise_path, promise_path.with_name('selection.json'), motion_path, motion_path.with_name('selection.json'),
                 tail_path, tail_path.with_name('selection.json'),
                 ROOT/'experiments'/MOTION/'source_reader_amendment.json', ROOT/'experiments'/MOTION/'source_reader_receipt.json'):
        hashes[relative(path)] = sha256(path)
    result = dict(cohorts=cohorts, previous=previous, cumulative_geometry_specs=len(keys),
        cumulative_unordered_PDB_pairs=len(pairs), new_admitted_strict_sites=sum(b['geometry']['admitted_strict_sites'] for b in cohorts.values()),
        new_admitted_robust_sites=sum(b['geometry']['admitted_robust_sites'] for b in cohorts.values()),
        inputs_sha256=hashes)
    write(OUT/'latest_strict_search.json', result)
    return result


def describe_strict_search(first, latest):
    batches = latest['cohorts']
    initial = batches[SEARCH]
    a = initial['independent_mmcif_review']
    p = batches[PROMISE]['selection']
    motion, tail = batches[MOTION], batches[REMAINDER]
    m, t = motion['selection'], tail['selection']
    first_groups = first['cohorts']
    table = []
    for label, n_source, description, batch in (
        ('新来源与官方替代条目', initial['geometry']['selected_specs'], '个配对规格', initial),
        ('ProMiSE 配体诱导类', p['source_rows'], '条作者记录', batches[PROMISE]),
        ('CryptoBank 局部位移首批', m['ranked_before_current_metadata'], '对', motion),
        ('同一局部位移来源的余集', t['remaining_source_pairs'], '对', tail)):
        g = batch['geometry']
        table.append(f"| {label} | {n_source} {description} | {g['qualified_parents']} | {g['fixed_sites']} | {g['complete_grid_sites']} | {g['admitted_strict_sites']} |")
    rows = '\n'.join(table)
    out = f"""| 筛查批次 | 本批起点 | 通过家族与构建体检查的配对规格 | 进入原子检查的位点 | 完整敏感性网格 | 严格阳性位点 |
|---|---:|---:|---:|---:|---:|
{rows}

第一批包括 {first_groups['model_organism_extension']['source_specs']} 个新来源规格和 4 个官方替代条目衍生的 {first_groups['supersessions']['source_specs']} 个配对。独立读取原始 mmCIF 后，替代配对中化学构建体完全一致的有 {a['exact_construct_matches']}/{a['replacement_pairs_checked']} 对。其余来源进入原子检查的 {a['ambiguous_site_requests_confirmed']} 个位点比较涉及 {a['unique_reference_ligand_instances']} 个不同参考配体实例。{a['with_nonunit_occupancy']} 个比较都有占有率不足的配体重原子，其中 {a['with_alternative_coordinates']} 个还存在备选坐标。[逐对筛查](../../review/{SEARCH}/reconciliation.json) · [独立 mmCIF 复核](../../review/{SEARCH}/independent_exclusions.json)

ProMiSE 的 {p['source_rows']} 条记录来自作者定义的 {p['source_clusters']} 个来源簇。其中 {p['per_decision']['exposed_PDB']} 条与既有 PDB 重合，{p['per_decision']['official_ECOD_prior_overlap']} 条与已使用的 ECOD 同源组重合，{p['per_decision']['same_PDB']} 条为同一 PDB，{p['per_decision']['official_ECOD_missing_or_discordant']} 条缺少一致域注释。剩下 {p['per_decision']['metadata_exclusion']} 条的两态构建体及来源条件未通过，均在几何计算前排除。[逐来源判定](../../review/{PROMISE}/source_row_audit.jsonl) · [原作者配对表](https://github.com/seoklab/promise-bench/blob/bfcaac9f63aa58975f9a55b5502d9ffcf4669a2e/data/dataset/ligand-induced.csv)

局部位移批次使用预先选定的模式生物蛋白和双态分辨率 ≤1.8 Å 的来源范围，按作者给出的局部位移 0.5–20 Å 富集候选。固定来源表共 {m['source_archive_rows']:,} 行，去除已测配对等后有 {m['source_specs_before_domain_filter']:,} 个配对规格进入域预筛，得到 {m['unused_domain_qualified_pairs']} 个不同的无序 PDB 对。首批按家族分层取样 {m['ranked_before_current_metadata']} 对，随后核完其余 {t['remaining_source_pairs']} 对。两批有 {m['source_specs']} 和 {t['source_specs']} 对通过物种范围复核。其中 {motion['metadata_reasons_nonexclusive'].get('deposited_sequence_or_length', 0) + tail['metadata_reasons_nonexclusive'].get('deposited_sequence_or_length', 0)} 对因两态序列或构建体长度未达标而排除，1 对与已用 ECOD 同源组重合。进入 CATH 核验的 {motion['metadata_passed'] + tail['metadata_passed']} 对均缺少一致家族注释，核验过程无待重试的服务错误。局部位移用于取样，开闭标签以原始坐标的联合测量为准。[局部位移取样](../../review/{MOTION}/selection.json) · [首批家族核验](../../review/{MOTION}/family_audit.jsonl) · [余集逐对核验](../../review/{REMAINDER}/metadata_audit.jsonl) · [余集家族核验](../../review/{REMAINDER}/family_audit.jsonl)

历次实际进入位点几何或其前置检查的记录，按物理采样键和无序 PDB 对去重，累计为 {latest['cumulative_geometry_specs']:,} 个规格、{latest['cumulative_unordered_PDB_pairs']} 对。本轮严格准入 {latest['new_admitted_strict_sites']} 个位点。"""
    if latest['new_admitted_strict_sites'] == 0:
        out += '既有严格面板仍为 4 对、3 个家族。新增独立阳性家族为 0，新增家族盲测没有合格题目，准确率无分母。'
    errors = {k: b['technical_domain_errors'] for k, b in batches.items() if b['technical_domain_errors']}
    if errors:
        out += f" 另有 {sum(len(v) for v in errors.values())} 项家族信息查询遇到技术错误，明细见汇总。"
    return out + ' [跨批次去重与输入校验](../../review/followup_20261120/latest_strict_search.json)'


def main():
    asof=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    assert sha256(DOCS/'EXPERIMENT_STATUS_20261120_1310.md')=='ab09abf0abc0b42ec4cd707e9ce2bbd8cb27a9d7f2a2076db6993779dd9db8a5'
    assert sha256(DOCS/'EXPERIMENT_STATUS_20261119.md')=='232aaebbe589db4273cac4006df103e6ef25b6efc34c4e6977d1227f93b784e8'
    assert sha256(next(ROOT.glob('*Benchmark研究方案_20261006.md')))=='e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d'
    assert sha256(DOCS/'source_guide_20261116.md')=='911e0c128bbd886ec09168fa1a44109c9e0899b502568d3b4a244bca99223ed4'
    native,ns=remote_result('native'); roi,rs=remote_result('roi'); search=strict_search()
    latest = reconcile_strict_cohorts()
    historical=load(OUT/'before_remote_scoring/completion_summary.json')
    roi.update(questions=rs['questions'],families=rs['independent_families'],technical_pre_generation_failures=historical['ROI_QA']['technical_pre_generation_failures'])
    native.update(independent_control_prompts=ns['independent_control_prompts'],prior_default_exact_token_replays=ns['prior_default_exact_token_replays'],all_within_run_inputs_identical=ns['all_within_run_inputs_identical'])
    status=dict(historical,asof=asof,native_position=native,ROI_QA=roi,browser_block=dict(stopped=False,downloads_verified=2),
                strict_search_first_cohort=search,strict_search_current=latest)
    orig=load(OUT/'before_remote_scoring/obsolete_sources.json')
    if search:
        m={r['candidate_id']:r for r in read_jsonl(ROOT/'review'/SEARCH/'metadata_audit.jsonl')}
        replacement=[r for r in load(ROOT/'experiments'/SEARCH/'source_sample.json') if r['cohort']=='supersessions']
        for d in orig['entries']:
            hits=[r for r in replacement if d['old_PDB'] in r['original_pair']]
            d.update(replacement_screened=bool(hits),screening_cohort=SEARCH,source_specifications=len(hits),
                     replacement_audits=[m[r['physical_sampling_sha256']] for r in hits])
            d['disposition']='Original retired source preserved. The new pair-level decisions are recorded in replacement_audits.'
        orig['replacements_admitted']=search['cohorts']['supersessions']['strict_sites']
        write(OUT/'supersession_followup.json',orig);status['obsolete_source']=orig['entries'][0]
        status['resolved_obsolete_source_PDB']=orig['entries'];status['replacement_acquisition_pending']=[d['superseded_by'] for d in orig['entries'] if not d['replacement_screened']]
    write(OUT/'completion_summary.json',status)
    progress=load(OUT/'before_remote_scoring/progress.json');progress.update(asof=asof,native_position=native,ROI_QA=roi,strict_search_current=latest,
        source_metadata_resolved_obsolete=status['resolved_obsolete_source_PDB']);write(ROOT/'review/followup_20261119/progress.json',progress)
    roi_rows='\n'.join(f"| {CONDITIONS[r['condition']]} | {r['n']} | {r['json_valid']} | {r['schema_valid']} | {r['complete_correct']}/{r['n']} |" for r in rs['by_condition'])
    inputs={'text_only':'纯文本','sequence_pair':'两态序列','native_A':'原生结构 A','native_AB':'原生结构 A/B'}
    policies={'official_default':'默认','prepared_positions':'准备阶段的位置编号'}
    native_rows='\n'.join(f"| {inputs[r['condition']]} | {policies[r['position_policy']]} | {r['json_valid']}/{r['n']} | {r['complete_correct']}/{r['n']} | {r['at_token_limit']} |" for r in ns['by_condition'] if r['kind']=='all')
    prior_strict='已有严格面板为 4 对、3 个家族。此前另有 1,949 个 accession 的 4,158 个来源规格，其中 94 个物理对、129 个明确位点通过家族筛查并进入几何检查，新增严格阳性为 0。'
    new_strict = describe_strict_search(search, latest)
    doc=f'''# 蛋白质 3D 空间理解 Benchmark 实验进展 · 2026-11-20

**新增连续口袋问答 36/36 条、原生位置编号对照 42/42 条均已从中南大学算力中心取回并评分。** 两个任务使用各自冻结的分母和判分程序。上一版的阶段性记录保存在 [13:10 的报告](EXPERIMENT_STATUS_20261120_1310.md)。

## 6 个家族的连续口袋问答

Qwen3.5-9B 在六种输入条件下回答同一组 6 道题，每个家族一题。每题要求模型在指定目标链的固定区域内，报告两态的入口距离、体积、可达端点以及距离差和体积差，共 8 个字段。完整正确要求八项均通过冻结的评分器。

| 输入条件 | 回答 | 合法 JSON | 字段与类型合格 | 完整正确 |
|---|---:|---:|---:|---:|
{roi_rows}

直接读完整重原子坐标时，模型在 6 个家族都没有给出完整正确的测量。给出几何事实后，同一批题的测量与差值全部正确，交换 A/B 后仍全部正确。全部 36 条回答的输出均少于 256 个 token。固定程序在这 36 个请求上为 36/36，刚体变换的 6 对测量均数值一致。新面板的真实 agent 比较仍缺。

作业 `20570847` 的 Slurm 记录为 `COMPLETED / 0:0`，从 11 月 20 日 01:50:53 到 05:13:00，32 核合计 {rs['allocated_cpu_hours']:.2f} CPU 核时。6 个分片各有 6 条回答，12 次分块预填充校验通过。归档 361,985 字节、74 个成员，SHA-256 为 `{roi['remote_archive_sha256']}`。[原始归档](../../{roi['archive']}) · [逐题评分](../../{roi['per_request']}) · [分条件和分字段结果](../../{roi['scored_summary']}) · [同题固定程序](../../review/fixed_roi_tool_20261120_v2/scored_summary.json)

## 原生多链输入的位置编号诊断

EvoLlama 的 6 道合成控制题中，3 道要求逐字复制，3 道要求从可见事实作答。纯文本使用默认编号，其余三种输入各比较两种编号。双构象原生条件接收 CDK2/cyclin A 的两份完整双链结构。这里的独立控制为 6 道，新增蛋白几何题为 0。

| 输入 | 位置编号 | 合法 JSON | 完整正确 | 触及 256 token 上限 |
|---|---|---:|---:|---:|
{native_rows}

纯文本逐字复制 3/3，可见事实 0/3。序列和原生结构输入在两种编号下均未产生合法 JSON。18 对同输入比较的嵌入与输入宽度一致，42 条逐 token 位置轨迹通过校验，24 条默认编号输出均与上次的原始 token 一致。在这 6 个控制上，改变位置编号没有恢复结构化回答。现有数据仍不足以把失败定位到单一编码或读出环节。

作业 `20569634` 的 Slurm 记录为 `COMPLETED / 0:0`，11 月 19 日 18:55:50 至 19:39:23，24 核合计 {ns['allocated_cpu_hours']:.2f} CPU 核时。归档 419,013 字节、59 个成员，SHA-256 为 `{native['remote_archive_sha256']}`。[原始归档](../../{native['archive']}) · [逐题评分](../../{native['per_request']}) · [位置轨迹及分条件结果](../../{native['scored_summary']})

## 独立家族的严格复合开闭

{prior_strict}六个连续量家族有 144 个敏感性条件，均已登记为后续取样应排除的家族。[连续量准入记录](../../experiments/fixed_roi_blind_20261119/qualified_cases.json) · [家族排除表](../../experiments/fixed_roi_blind_qa_20261119/family_exposure.json)

{new_strict}

## E1–E6 实跑记录

| 原实验 | 已完成 | 仍缺或解释范围 |
|---|---|---|
| E1 核心能力 | 接触主集 223 对、2,006 题、132 组，9B 有 4,012 个单态输出，接触 PairAcc 33.89%。接触排序、多条件合取及界面等组合题 298 条已评分。新增 6 家族连续口袋 36 条已评分 | 还需在新增且通过严格标签的留出家族上实测 |
| E2 输入消融 | 既有序列、坐标、事实、替代构象和缺失对照。新增口袋六条件及原生 42 条逐题比较完成 | 当前口袋结论覆盖这 6 个独立家族 |
| E3 必要对照 | 既有重编号、匿名化与 A/A。新增几何事实交换 6/6，刚体变换坐标 0/6，匹配序列 0/6 | 原生结构化输出失效限制了答案一致性的解释 |
| E4 工具作用 | 七道门控题固定程序 7/7，真实 agent 6/7，14 次工具调用。新增口袋同题固定程序与直接 LLM 均已评分 | 新六家族的真实 agent 分支仍缺 |
| E5 表示瓶颈 | ESM3、DPLM2 探针、结构重建、学习曲线，原生 5 家族含 3 个异源面板。既有 CDK2/cyclin A 的 99 条答案均未通过严格 JSON。本轮 42 条位置诊断已评分 | 更多独立复合物上的有效结构化读出仍缺 |
| E6 迁移与改进 | 四个训练组各 3 个种子，共 768 次更新、2,912 条评测。基础 3.13%，单态 1.04±0.90%，配对 2.08±0.90%，配对加不变性 1.56±0.00%，配对加证据 1.56±0.00% | 旧训练用 57 对。扩展开发集 100 对、1,024 题已复算，尚未在该集上重训或验证新严格口袋家族迁移 |

## 原八周工作清单

| 阶段 | 已完成的工作 | 仍缺或覆盖范围 |
|---|---|---|
| 第 1 周，来源与先导 | 先导集、序列映射、来源及排除记录，继续核实替代结构与新配对 | 严格开闭的覆盖范围见本版逐对筛查 |
| 第 2 周，几何与复算 | 接触、门控、界面及口袋标签，连续量新六家族 144 个条件 | 新增严格开闭只计通过联合几何与家族准入的样本 |
| 第 3 周，模型接入与对照 | 原生多链、纯文本校准、逐题匹配序列、缺失、交换及刚体变换已实跑 | 原生读出的适用范围限于已有控制 |
| 第 4 周，扩大与冻结 | 开发集 100 对、1,024 题、21 组，完成家族划分与请求冻结 | 新严格阳性家族上的盲测仍缺 |
| 第 5 周，主评测与工具 | 主接触、298 条组合题、门控基线与 agent，新增口袋 LLM 和固定程序各 36 条 | 新口袋同题 agent 仍缺 |
| 第 6 周，表示诊断 | 表示探针、重建、学习曲线、原生 24 条旧校准及 42 条位置诊断 | 失败尚不能定位为单一机制 |
| 第 7 周，训练与复核 | E6 四组各三种子，独立坐标复算和用户授权的 AI 复核 | 尚缺新增严格家族迁移结果 |
| 第 8 周，复现与归档 | 两个远端原始包、逐题答案、冻结评分和调度记录已落盘，已有开发集和固定程序重放包 | 对外发布和投稿尚未执行 |

[机器可读进度](../../review/followup_20261120/completion_summary.json) · [归档及评分器校验](../../review/followup_20261120/final_verification.json) · [11 月 19 日的 E1–E6 明细](EXPERIMENT_STATUS_20261119.md)
'''
    report=DOCS/'EXPERIMENT_STATUS_20261120.md'; write(report,doc)
    links=[s for s in re.findall(r'\[[^\]]*\]\(([^)]+)\)',doc) if not s.startswith('http')]
    missing=[p for p in links if not (report.parent/p).resolve().is_file()]; assert not missing,missing
    source=ROOT/'evaluation/report_scored_followup_20261120.py'
    write(OUT/'report_receipt.json',dict(report=relative(report),sha256=sha256(report),implementation_sha256=sha256(source),asof=asof))
    verify=dict(complete_remote_scoring=True,report=relative(report),report_sha256=sha256(report),native=42,roi=36,
                links_checked=len(links),missing_links=missing,strict_search_complete=len(latest['cohorts']) == 4,
                strict_search_sha256=sha256(OUT/'latest_strict_search.json'),new_admitted_strict_sites=latest['new_admitted_strict_sites'],
                archive_sha256={k:v[-1] for k,v in TASKS.items()},
                scorer_sha256=roi['scorer_sha256'],source_and_historical_report_locks_passed=True)
    write(OUT/'final_verification.json',verify);print(json.dumps(verify),flush=True)


if __name__=='__main__':main()
