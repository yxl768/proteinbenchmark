"""Build the dated study report from verified site records, raw-model receipts and paired scores."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import re
from zipfile import ZipFile

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.strict_transfer_arm_summary_20261121 import run as compare_arms
from evaluation.native_interface_matched_20261122 import run as matched_interfaces


OUT=ROOT/'review/guide_reaudit_20261121'
DOC=ROOT/'docs/md_reaudit_20261114/EXPERIMENT_STATUS_20261121_REAUDIT.md'
GUIDE=DOC.parent/'source_guide_20261116.md'
PLAN=ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'
NAMES={
    'strict_rcsb_census_20261121':'RCSB 直接检索首批', 'strict_rcsb_census_remainder_20261121':'RCSB 同一候选池余项',
    'strict_plinder_20261121':'PLINDER 已发表配对首批','strict_plinder_remainder_20261121':'PLINDER 同一候选池余项',
    'strict_observed_constructs_20261121':'完整目标链的精确构建体','strict_complete_sites_20261121':'原子完整参考位点的其他构象',
    'strict_near_complete_20261121':'目标链可见残基至少 95% 首批','strict_near_remainder_20261121':'同一 930 个规格的余项',
    'strict_crop_constructs_20261121':'十种作物的沉积构建体','strict_all_reference_states_20261121':'完整参考位点的全部匹配构象',
    'strict_source_recovery_20261121':'取回缺失的结构域注释后重算原登记项',
    'strict_catalog_families_20261121':'由 ATLAS 家族名录定位的独立实验晶体构建体',
    'strict_associated_chemistry_20261121':'家族合格构建体的其他链副本、配体与参照方向',
    'strict_named_conformations_20261121':'沉积作者明确描述开放或闭合的晶体结构',
    'strict_model_enzyme_census_20261121':'额外模式物种中按酶与家族分层的精确构建体',
    'strict_new_reference_siblings_20261121':'新获原子完整配体位点的其余同构建体沉积结构',
    'strict_recent_deposits_20261121':'两种构象均在 2024 年及以后公开的 RCSB 配对',
    'strict_cath_released_20261121':'正式 CATH 4.4 结构域分类恢复后重做的原登记配对',
    'strict_released_siblings_20261121':'三种新恢复注释蛋白及两种文献脂转运蛋白的所有 RCSB 同构建体',
    'strict_cryptosite_curated_20261121':'CryptoSite 作者补充表 S1 与 S5 的逐例重审',
    'strict_green_metabolism_20261121':'其余绿色植物和绿藻的代谢与光合蛋白',
    'strict_ahoj_curated_20261121':'AHoJ-DB 作者登记的完整配体口袋',
    'strict_ahoj_remainder_20261121':'AHoJ-DB 同一候选池的全部余项',
    'strict_ahoj_enzyme_species_20261121':'AHoJ-DB 中其他酵母、发酵和环境物种的酶',
    'strict_enzyme_constructs_20261121':'同批新物种中独立于 AHoJ 登记的全部实验构建体',
    'strict_pscdb_20261121':'PSCDB 全部七类配体相关构象变化',
    'strict_pocketminer_cases_20261121':'PocketMiner 作者的实验结构测试集',
    'strict_food_lipases_20261122':'有开盖结构文献的五种食源及工业脂肪酶',
    'strict_gate_carriers_20261122':'植物与动物配体蛋白、代谢酶及酵母甾醇转运蛋白',
    'strict_cazyme_pairs_20261122':'CAZyme 糖结合实验的作者配对清单',
    'strict_d3pm_archive_20261122':'SBAlign 作者归档的 D3PM 大构象变化实验配对',
    'strict_sugar_siblings_20261122':'从两份清单单列的七种糖代谢酶及全部同蛋白结构',
    'strict_unexposed_complex_sites_20261122':'从新增界面问答中整组留出的代谢复合物',
    'strict_compatible_solutes_20261122':'有配体结合文献的渗透保护溶质及海藻糖转运蛋白',
    'strict_homolog_apertures_20261122':'已有完整入口和网格测量的三种家族，在不同 UniProt 蛋白上重新筛查',
    'strict_metabolic_aperture_homologs_20261122':'保留完整 CATH 结构域组合的代谢和植物配体蛋白同源物',
    'strict_homolog_reference_states_20261122':'两批新同源物中已定位参考配体的自比原子复核',
    'strict_shared_ligand_homologs_20261122':'两态含相同配体的同源蛋白与原子完整参考位点',
    'strict_homolog_clean_siblings_20261122':'两种完整参考蛋白的所有同登录号构建体',
    'strict_elife_matched_pairs_20261122':'Wankowicz 等人按晶型和分辨率匹配的实验配对',
    'strict_moad_ligand_sites_20261122':'Clark 等人的 304 组蛋白中匹配所有游离和结合态',
    'strict_moad_site_siblings_20261122':'通过隔离的两种酶在全部同蛋白沉积中的其余配对',
    'strict_moad_metabolic_homologs_20261122':'这两种酶所属家族中其他 UniProt 蛋白的双态比较',
}


def cohort_table(summary):
    return '\n'.join(f"| [{NAMES[k]}](../../review/{k}/summary.json) | {r['selected']} | {r['qualified']} | {r['sites']} | {r['grids']} | {r['admitted']} |" for k,r in summary['cohorts'].items())


def percent(v):
    return f'{v*100:.2f}%'


def requested_continuation(remote, rows):
    folder=ROOT/'review/strict_transfer_20261121'
    first=folder/'scored/strict_transfer_results_20261121_181823'
    base=load(first/'summary.json')
    first_path=ROOT/base['source_archive']
    final_path=ROOT/remote['source_archive']
    assert sha256(first_path)==base['archive_sha256']=='b400cf4d8d90e893c2d5aa2dcaed9f7e31cef39a20aeefcdebeba471d09da990'
    key=lambda r:(r['run'],r['request_id'])
    earlier={key(r):r for r in read_jsonl(first/'rows.jsonl')}
    now={key(r):r for r in rows}
    assert (base['verified_greedy'],base['verified_sampled'])==(250,24)
    assert len(earlier)==274 and earlier.keys()<=now.keys() and all(now[k]==r for k,r in earlier.items())
    with ZipFile(first_path) as old,ZipFile(final_path) as new:
        common=[k for k in old.namelist() if '/responses/' in k]
        assert len(common)==274 and all(old.read(k)==new.read(k) for k in common)
    extra=[r for r in rows if key(r) not in earlier]
    assert not any(r['seed'] is not None for r in extra) and (len(extra)==62 if remote['complete'] else len(extra)<62)
    conditions={}
    for condition in sorted({r['condition'] for r in extra}):
        rs=[r for r in extra if r['condition']==condition]
        conditions[condition]=dict(n=len(rs),label=sum(r['label_correct'] for r in rs),
            complete=sum(r['complete_answer_correct'] for r in rs))
    outfile=folder/'requested_62_scores.jsonl'
    write_jsonl(outfile,extra)
    result=dict(initial_checked=274,requested=62,verified=len(extra),unchanged_original=len(common),
        complete=remote['complete'],all_fields_correct=sum(r['complete_answer_correct'] for r in extra),
        label_correct=sum(r['label_correct'] for r in extra),json_valid=sum(r['json_valid'] for r in extra),
        schema_valid=sum(r['schema_valid'] for r in extra),at_generation_limit=sum(r['at_token_limit'] for r in extra),
        by_condition=conditions,source_archive_sha256=remote['archive_sha256'],
        initial_archive_sha256=base['archive_sha256'],subset_sha256=sha256(outfile))
    dump(folder/'requested_continuation.json',result)
    return result


def verify_moad_replacements():
    name='strict_moad_ligand_sites_20261122'
    res=ROOT/'resources'/name
    entries={r['rcsb_id']:r for p in (res/'replacements').glob('*.json') if '.source.' not in p.name
             for r in load(p)['data']['entries'] if r}
    coverage={}
    for p in sorted((res/'deposit_status').glob('*.json')):
        if '.source.' in p.name:continue
        source=load(p.with_suffix('.json.source.json'))
        old=load(p);assert old['rcsb_id']==p.stem and sha256(p)==source['sha256']
        info=old['rcsb_repository_holdings_combined'];new=info['id_code_replaced_by_latest']
        assert info['status']=='REMOVED'
        names=[t['rcsb_polymer_entity']['pdbx_description'] for t in entries[new]['polymer_entities']
               if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        assert names==['Peptidoglycan recognition protein 1']
        coverage[p.stem]=dict(current=new,source=source['url'],status_sha256=source['sha256'],deposited_proteins=names,
            screening='Outside the preregistered metabolic, nutrient or carbohydrate protein cohort.')
    misses=[r for r in read_jsonl(ROOT/'review'/name/'author_pairs.jsonl') if r['reason']=='obsolete_or_unavailable']
    assert set(coverage)=={'3UML','4Q9E'} and all(r['apo'] in coverage for r in misses) and len(misses)==6
    path=ROOT/'review'/name/'replacement_entries.json'
    dump(path,dict(entries=coverage,affected_pair_rows=len(misses)))
    return path


def atlas_status():
    root=ROOT/'review/atlas_family_panel_20261121'
    exp=ROOT/'experiments/atlas_family_panel_20261121'
    selected=load(exp/'selected.json');selection=load(root/'selection.json');protocol=sha256(exp/'protocol.json')
    assert len(selected)==selection['selected']==50 and sha256(exp/'selected.json')==selection['selected_sha256']
    by_id={r['id']:r for r in selected}
    measurements=[]
    for p in sorted((root/'individual').glob('*.json')):
        r=load(p)
        assert r['id']==p.stem and p.stem in by_id and r['protocol_sha256']==protocol and len(r['replicates'])==3
        receipt=load(ROOT/'resources/atlas_stress_20261121'/(p.stem+'.source.json'))
        assert r['archive_sha256']==receipt['sha256']
        measurements.append(r)
    qs=[q for r in measurements for q in r['questions']]
    assert len(qs)==len({q['question_id'] for q in qs}) and all(q['fixed_correct'] for q in qs)
    complete=(root/'summary.json').is_file()
    if complete:
        s=load(root/'summary.json')
        assert len(measurements)==50==s['completed_proteins'] and len(qs)==s['questions']==s['fixed_correct']
        assert all(sha256(root/'individual'/(i+'.json'))==h for i,h in s['member_receipts'].items())
    return dict(proteins=len(measurements),trajectories=3*len(measurements),questions=len(qs),complete=complete,
        by_truth=Counter(q['change'] for q in qs))


def run():
    assert sha256(GUIDE)=='911e0c128bbd886ec09168fa1a44109c9e0899b502568d3b4a244bca99223ed4'
    assert sha256(PLAN)=='e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d'
    strict=load(OUT/'strict_screen_summary.json'); base=load(ROOT/'review/remaining_units_20261120/latest_verified.json')
    metrics=load(OUT/'summary.json'); remote_path=ROOT/'review/strict_transfer_20261121/latest_verified.json'; remote=load(remote_path)
    assert sha256(ROOT/remote['source_archive'])==remote['archive_sha256'] and sha256(ROOT/remote['scored_rows'])==remote['rows_sha256']
    assert metrics['archive_sha256']==base['archive_sha256'] and len(metrics['e6'])==13
    assert len(read_jsonl(OUT/'e6_invariance_pairs.jsonl'))==416 and len(read_jsonl(OUT/'native_probability_rows.jsonl'))==208
    for p,h in strict['source_files_sha256'].items():assert sha256(ROOT/p)==h
    exclusions=read_jsonl(OUT/'strict_exclusion_witnesses.jsonl'); reasons=Counter(r['reason'] for r in exclusions)
    assert len(exclusions)==strict['independently_confirmed_exclusions'] and sha256(OUT/'strict_exclusion_witnesses.jsonl')==strict['witnesses_sha256']
    grid=sum(r['grids'] for r in strict['cohorts'].values()); measures=sum(r['measurements'] for r in strict['cohorts'].values())
    assert strict['total_admitted']==0, 'Newly admitted sites require a frozen blinded generation and an updated analysis before reporting.'
    atlas=load(ROOT/'review/atlas_stress_20261121/summary.json'); native=load(ROOT/'review/native_plinder_constructs_20261121/summary.json')
    assert atlas['proteins']==7 and atlas['fixed_correct']==217 and native['new_physical_pairs']==8
    snap=Path(remote['source_archive']).stem.rsplit('_',2);when=datetime.strptime(''.join(snap[-2:]),'%Y%m%d%H%M%S').strftime('%Y-%m-%d %H:%M:%S')
    fixed, sampled = remote['verified_greedy'],remote['verified_sampled']; rows=read_jsonl(ROOT/remote['scored_rows']);assert len(rows)==fixed+sampled
    requested=requested_continuation(remote,rows)
    sampling=remote['stochastic_repetitions'];ncomplete=sum(x['all_three_complete'] for x in sampling.values())
    same_label=sum(x['three_valid_same_label'] for x in sampling.values())
    dated=load(ROOT/'review/contact_release_dates_20261121/summary.json');epochs=dated['epochs']
    assert dated['overall']['correct']==659 and dated['overall']['questions']==2006 and dated['overall']['groups']==132
    epoch_labels={'before_2015':'2015 年以前','2015_to_2019':'2015–2019 年','2020_to_2023':'2020–2023 年',
        '2024_onwards':'2024 年起','both_2024_onwards':'两态均于 2024 年起公开（前行子集）'}
    datelines=[]
    for key,label in epoch_labels.items():
        e=epochs[key];v=e['paired_classification'];lo,hi=v['group_bootstrap_ci95']
        datelines.append(f"| {label} | {e['pairs']} | {e['groups']} | {e['correct']}/{e['questions']} | {percent(v['conditional_group_macro'])}（{percent(lo)}–{percent(hi)}） |")
    audit=load(ROOT/'review/guide_additional_families_20261121/summary.json')
    assert (audit['FVIIa_geometry_positive_pairs'],audit['FVIIa_target_chemistry_match'],audit['FVIIa_matching_deposited_partners'])==(6,6,0)
    assert len(audit['atlas_no_detected_E6_overlap'])==7 and len(audit['atlas_no_overlap_with_CATH_and_ECOD'])==6
    md=atlas_status()
    sim_group_path=ROOT/'review/atlas_family_panel_20261121/group_audit.json'
    sim_groups=load(sim_group_path); assert sim_groups['operational_groups']==50 and not sim_groups['edges']
    sim_dir=ROOT/'review/atlas_contact_qa_20261121'
    sim=load(sim_dir/'latest_verified.json'); sim_stats=load(sim_dir/'paired_group_results.json')
    assert sim['complete'] and sim['responses']==150 and sha256(ROOT/sim['archive'])==sim['archive_sha256']
    assert sha256(ROOT/sim['rows'])==sim['rows_sha256']==sim_stats['response_scores_sha256'] and sha256(sim_group_path)==sim_stats['group_audit_sha256']
    gap=sim_stats['distances_minus_coordinates']; sim_scores=sim['by_condition']
    native_extra=load(ROOT/'review/native_model_partner_pairs_20261121/summary.json')
    native_pairs=read_jsonl(ROOT/'review/native_model_partner_pairs_20261121/pairs.jsonl')
    assert len(native_pairs)==native_extra['registered_pairs'] and native_extra['changed_geometry_pairs']==0
    cal=load(OUT/'native_calibration.json'); assert cal['raw_scored_sha256']==sha256(OUT/'native_probability_rows.jsonl')
    change_dir=ROOT/'review/contact_change_metrics_20261121'
    changes=load(change_dir/'summary.json')
    for file,h in changes['response_files_sha256'].items():assert sha256(change_dir/file)==h
    main_change=changes['main_derived']; truth_change=main_change['per_class']; direct_change=changes['E6_explicit']['base']
    assert (main_change['questions'],main_change['correct'],direct_change['questions'])==(2006,659,64)
    changed_n=sum(truth_change[k]['true'] for k in ('gained','lost'));changed_ok=sum(truth_change[k]['correct'] for k in ('gained','lost'))
    recovered=load(ROOT/'review/cath_released_domain_audit_20261121/summary.json')
    release_cohort=load(ROOT/'review/strict_cath_released_20261121/summary.json')
    inspected=load(ROOT/'review/strict_released_siblings_20261121/selection.json')
    curated=load(ROOT/'review/strict_cryptosite_curated_20261121/selection.json')
    plant_dir=ROOT/'review/strict_green_metabolism_20261121'
    plants=load(plant_dir/'source_summary.json');plant_geometry=load(plant_dir/'summary.json')
    ahoj_dir=ROOT/'review/strict_ahoj_curated_20261121'
    ahoj=load(ahoj_dir/'selection.json');ahgeom=load(ahoj_dir/'summary.json')
    ahrest=load(ROOT/'review/strict_ahoj_remainder_20261121/selection.json')
    assert ahoj['selected_references']+ahrest['selected_references']==ahoj['metabolic_pool'] and ahrest['unselected_references']==0
    enzymes=load(ROOT/'review/strict_ahoj_enzyme_species_20261121/scope_summary.json')
    en_refs=load(ROOT/'review/strict_ahoj_enzyme_species_20261121/selection.json')
    en_pairs=load(ROOT/'review/strict_enzyme_constructs_20261121/selection.json')
    en_geo=load(ROOT/'review/strict_enzyme_constructs_20261121/summary.json')
    assembly=load(ROOT/'review/native_assembly_partners_20261121/summary.json')
    psc=load(ROOT/'review/strict_pscdb_20261121/selection.json')
    miner=load(ROOT/'review/strict_pocketminer_cases_20261121/selection.json')
    lipase_dir=ROOT/'review/strict_food_lipases_20261122'
    lipases=load(lipase_dir/'selection.json');lipase_reasons=Counter(r['reason'] for r in read_jsonl(lipase_dir/'ecod_witnesses.jsonl'))
    assert sum(lipase_reasons.values())==lipases['chain_decisions']['unresolved_or_historical_ECOD']
    carrier_dir=ROOT/'review/strict_gate_carriers_20261122';carriers=load(carrier_dir/'selection.json');carrier_geometry=load(carrier_dir/'summary.json')
    sugar=load(ROOT/'review/strict_cazyme_pairs_20261122/selection.json')
    dynamics=load(ROOT/'review/strict_d3pm_archive_20261122/selection.json')
    dynamics_sites=load(ROOT/'review/strict_d3pm_archive_20261122/summary.json')
    sugar_siblings=load(ROOT/'review/strict_sugar_siblings_20261122/selection.json')
    held_dir=ROOT/'review/strict_unexposed_complex_sites_20261122'
    held=load(held_dir/'selection.json')
    held_ecod=sum(r['reasons']==['previous_partner_or_target_ECOD'] for r in read_jsonl(held_dir/'metadata_audit.jsonl'))
    assert held_ecod==held['registered_specs'] and not load(held_dir/'summary.json')['admitted_strict_sites']
    osm=load(ROOT/'review/strict_compatible_solutes_20261122/selection.json')
    hom_dir=ROOT/'review/strict_homolog_apertures_20261122'
    hom=load(hom_dir/'homolog_census.json');hom_out=load(hom_dir/'summary.json')
    replacement=load(hom_dir/'replacement_entries.json')
    assert len(replacement)==hom['released_entries']-hom['fetched'] and all(v['already_enumerated'] for v in replacement if v['current'])
    extra_hom=ROOT/'review/strict_metabolic_aperture_homologs_20261122'
    other_hom=load(extra_hom/'homolog_census.json');other_sites=load(extra_hom/'summary.json');other_replacements=load(extra_hom/'replacement_summary.json')
    self_qc=load(ROOT/'review/strict_homolog_reference_states_20261122/selection.json')
    shared_dir=ROOT/'review/strict_shared_ligand_homologs_20261122'
    shared=load(shared_dir/'selection.json');shared_grid=load(shared_dir/'independent_grid_summary.json')
    shared_site,=[v for v in read_jsonl(shared_dir/'geometry_cases.jsonl') if v.get('checks')]
    shared_siblings=load(ROOT/'review/strict_homolog_clean_siblings_20261122/selection.json')
    elife_selection=load(ROOT/'review/strict_elife_matched_pairs_20261122/selection.json')
    match_import=load(ROOT/'experiments/strict_elife_matched_pairs_20261122/supplement_import.json')
    assert match_import['unique_directed_pairs']==elife_selection['physical_source_pairs']
    moad_dir=ROOT/'review/strict_moad_ligand_sites_20261122'
    moad_source=load(ROOT/'experiments/strict_moad_ligand_sites_20261122/supplement_import.json')
    moad_site=load(moad_dir/'summary.json');moad_families=load(moad_dir/'family_summary.json')
    moad_sub=ROOT/'review/strict_moad_site_siblings_20261122';moad_more=load(moad_sub/'summary.json');moad_sub_source=load(moad_sub/'selection.json')
    moad_hom=ROOT/'review/strict_moad_metabolic_homologs_20261122';mh_source=load(moad_hom/'homolog_census.json');mh_res=load(moad_hom/'summary.json')
    verify_moad_replacements()
    assert shared_site['checks']['aperture'] and not shared_site['checks']['directions_all'] and not shared_site['checks']['primary_volume']
    assert shared_grid['parameter_comparisons']==24 and not shared_grid['primary_volume_pass']
    assert not other_replacements['additional_current']
    met_dir=ROOT/'review/native_metabolic_common_20261122'
    met=load(met_dir/'summary.json')
    hb_input=ROOT/'review/native_multichain_20261115/evolllama/input_audit.json'
    hb_run=ROOT/'review/experiments_20261115/audit_complete/run_audit.json'
    hb_states=[r for r in load(hb_input)['rows'] if r['group']=='human_hemoglobin' and r['scope']=='complete_native_assembly']
    assert len(hb_states)==2 and all(r['observed_complete_backbone']==r['chemical_residues']==574 and r['native_chains']==4 for r in hb_states)
    assert all(sha256(ROOT/r['source'])==r['source_sha256'] and sha256(ROOT/r['input'])==r['input_sha256'] for r in hb_states)
    hb=load(hb_run);assert hb['questions']==9 and hb['requests']==72
    gly_dir=ROOT/'review/native_glycine_assembly_20261122'
    cry=load(gly_dir/'provenance.json');gly_packet=load(gly_dir/'packet_receipt.json')
    assert cry['independent_datasets_from_crystal_forms'] and cry['family_clear'] and cry['earlier_shared_hkl_verdict']['decision']=='unresolved'
    assert sha256(ROOT/gly_packet['archive'])==gly_packet['sha256'] and gly_packet['requests']==126
    gly=load(gly_dir/'latest_verified.json') if (gly_dir/'latest_verified.json').exists() else None
    gly_n=gly['requests'] if gly else 0
    metabolic_chem=load(met_dir/'query_chemistry_summary.json')
    gly_chem=metabolic_chem['summary'][cry['system']+'/'+'_'.join(cry['primary'])]
    assert sha256(met_dir/'query_chemistry.jsonl')==metabolic_chem['rows_sha256'] and gly_chem['complete_all_query_sidechains']==9
    assert not gly_chem['directly_covalent_queries'] and not gly_chem['local_8A_sensitivity']
    bran_dir=ROOT/'review/native_branched_acid_20261122'
    bran_proof=load(bran_dir/'provenance.json')
    bran_packet=load(bran_dir/'packet_receipt.json')
    assert bran_proof['distinct_beamline_measurements'] and bran_proof['family_clear'] and bran_proof['same_crystal_form']
    assert not bran_proof['independently_grown_specimens_verified'] and sha256(ROOT/bran_packet['archive'])==bran_packet['sha256']
    bran=load(bran_dir/'latest_verified.json') if (bran_dir/'latest_verified.json').is_file() else None
    bran_n=bran['requests'] if bran else 0
    matched_native=matched_interfaces()
    native_controls_table='\n'.join(
        f"| {name} | {s['native_correct']}/18 | {s['sequence_correct_abstentions']}/18 | {s['facts_correct']}/18 | "
        f"{s['only_native']}／{s['only_facts']} | {s['changed_same_answer_after_swap']}/6 | {s['changed_native_and_swap_correct']}/6 |"
        for name,s in matched_native.items())
    bran_text='已冻结 54 条自由问答、72 条五选一读出。'
    if bran:
        assert bran['complete'] and bran_n==126 and bran['observed_positions']==1368
        assert sha256(ROOT/bran['source_archive'])==bran['archive_sha256'] and all(sha256(bran_dir/f)==h for f,h in bran['scores'].items())
        qa=bran['json_by_condition'];opt=bran['choice_by_condition']
        bran_text=(f"作业 {', '.join(bran['jobs'].values())} 已取回并评分 {bran_n}/126 条。原生、交换、重编号、匿名化、匹配序列及给定事实的自由 JSON 全字段正确数依次为 "
            f"{'、'.join(str(qa[c]['complete_answer_correct']) for c in ('paired','swapped','renumber','anonymous','sequence','facts'))}，每种条件各 9 条。"
            f"原生五选一自由单字母正确 {opt['native_AB']['greedy']}/18，限定五类正确 {opt['native_AB']['restricted']}/18，两种顺序均正确 {opt['native_AB']['both_restricted']}/9。"
            f"交换、序列、事实三种条件的限定五类正确数为 {opt['swapped']['restricted']}/18、{opt['sequence']['restricted']}/18、{opt['text_facts']['restricted']}/18。"
            f"固定选项后，原生、交换和序列读出的类别在 {bran['fixed_order_native_swap_sequence_same']}/18 次相同。累计分配 {bran['allocated_cpu_core_hours']:.2f} CPU 核小时。"
            "[自由问答评分](../../review/native_branched_acid_20261122/free_scores.jsonl) · [五选一评分](../../review/native_branched_acid_20261122/choice_scores.jsonl) · [独立核验回执](../../review/native_branched_acid_20261122/latest_verified.json)")
    gly_result='已冻结 9 道题的 54 条自由回答和 72 条五选一读取。'
    if gly:
        assert gly['complete'] and gly_n==126 and gly['observed_positions']==gly_packet['common']
        assert sha256(ROOT/gly['source_archive'])==gly['archive_sha256'] and all(sha256(gly_dir/f)==h for f,h in gly['scores'].items())
        qa=gly['json_by_condition'];opts=gly['choice_by_condition']
        gly_result=(f"三个 Slurm 作业 {', '.join(gly['jobs'].values())} 已取回 **{gly_n}/126** 条。"
            f"自由问答 54 条，原生双态、交换、重编号、匿名化、匹配序列、给定实测距离及证据各 9 条，全字段正确数分别为 "
            f"{'、'.join(str(qa[c]['complete_answer_correct']) for c in ('paired','swapped','renumber','anonymous','sequence','facts'))}。"
            f"五选一 72 条。原生双态的自由单字母命中 {opts['native_AB']['greedy']}/18，限定五类读出 {opts['native_AB']['restricted']}/18，"
            f"两个选项顺序都正确 {opts['native_AB']['both_restricted']}/9。交换、匹配序列和给定距离的限定读出依次为 "
            f"{opts['swapped']['restricted']}/18、{opts['sequence']['restricted']}/18、{opts['text_facts']['restricted']}/18。"
            f"固定同一道题和选项顺序后，原生双态、交换、纯序列三条件在 {gly['fixed_order_native_swap_sequence_same']}/18 次选中同一类别。"
            f"官方编码器的跨伙伴近邻边最少为 {gly['min_cross_partner_edges']:,} 条，交换、重编号及匿名化的最大投影误差为 {gly['max_invariance_error']:.2g}。"
            f"累计分配 {gly['allocated_cpu_core_hours']:.2f} CPU 核小时。"
            "[自由回答逐题评分](../../review/native_glycine_assembly_20261122/free_scores.jsonl) · [五选一逐题评分](../../review/native_glycine_assembly_20261122/choice_scores.jsonl) · [模型与作业回执](../../review/native_glycine_assembly_20261122/latest_verified.json)")
    assert miner['workbook_sha256']==sha256(ROOT/'resources/strict_pocketminer_cases_20261121/41467_2023_36699_MOESM3_ESM.xlsx')
    psc_domain,=read_jsonl(ROOT/'review/strict_pscdb_20261121/domain_completeness_audit.jsonl')
    published=load(ROOT/'review/native_published_interfaces_20261121/summary.json')
    sameprot=load(ROOT/'review/native_published_sameprot_20261121/summary.json')
    whole=load(ROOT/'review/native_complete_metabolism_20261121/summary.json')
    siblings=load(ROOT/'review/native_rearranged_siblings_20261121/summary.json')
    cellular=load(ROOT/'review/native_cellular_partners_20261122/summary.json')
    digestive=load(ROOT/'review/native_digestive_partners_20261122/summary.json')
    milk_dir=ROOT/'review/native_digestive_observed_20261122';milk=load(milk_dir/'summary.json')
    assert digestive['new_pairs']==milk['pairs'] and all(sha256(milk_dir/f)==h for f,h in milk['results_sha256'].items())
    observed=load(ROOT/'review/native_partial_geometry_20261121/summary.json')
    interface=load(ROOT/'review/native_rearranged_evidence_20261121/summary.json')
    interface_rows=ROOT/'review/native_rearranged_evidence_20261121/pair_evidence.jsonl'
    assert sha256(interface_rows)==interface['rows_sha256']
    idh,=[r for r in read_jsonl(interface_rows) if r['family_clear'] and r['diffraction']['decision']=='distinct']
    assert idh['A']=='5GRI' and idh['B']=='5YVT' and interface['qualified_full_native_pairs']==0
    for f,h in observed['results_sha256'].items():assert sha256(ROOT/'review/native_partial_geometry_20261121'/f)==h
    core_dir=ROOT/'review/native_idh_core_qa_20261121'
    core_packet=load(core_dir/'packet_receipt.json');core_map=load(core_dir/'residue_mapping.json')
    assert sha256(ROOT/core_packet['archive'])==core_packet['sha256'] and len(core_map['queries'])==9
    core=load(core_dir/'latest_verified.json') if (core_dir/'latest_verified.json').is_file() else None
    core_n=core['responses'] if core else 0
    if core:
        assert sha256(ROOT/core['archive'])==core['archive_sha256'] and sha256(ROOT/core['rows'])==core['rows_sha256']
        core_lines=['| 条件 | 已评分 | 全字段正确 | JSON 可解析 | 距离正确 | 证据正确 |','|---|---:|---:|---:|---:|---:|']
        labels={'paired':'原生双态','single_A':'单态 A','single_B':'单态 B','sequence':'逐题匹配序列','facts':'已给几何事实','missing':'缺失一态',
            'swapped':'交换两态','identical_A':'A／A','se3':'刚体变换','renumber':'重编号','anonymous':'匿名链名'}
        for condition,label in labels.items():
            stat=core['by_condition'].get(condition)
            if stat:core_lines.append(f"| {label} | {stat['n']} | {stat['complete_answer_correct']} | {stat['json_valid']} | {stat['distances_correct']} | {stat['witnesses_correct']} |")
        core_result=(f"三个分片共取回 **{core_n}/99 条**。其中 {core['projection_fused_responses']} 条实际通过结构编码器和语言模型融合，覆盖 "
            f"{core['questions']} 道不同界面题。评分要求答案、距离、变化和证据均符合冻结格式。[原始归档](../../{core['archive']}) · [逐题评分](../../{core['rows']})"
            +'\n\n'+'\n'.join(core_lines))
    else:
        core_result="三个分片已提交。已取回评分 0/99 条。[输入适用性与独立坐标复算](../../review/native_idh_core_qa_20261121/qa_preflight.json)"
    choice_dir=ROOT/'review/native_idh_choice_20261122'
    choice_path=choice_dir/'latest_verified.json'
    choice=load(choice_path) if choice_path.is_file() else None
    choice_n=0
    choice_result='同一批 9 道题的五选一实验已冻结。每题有四种输入和两种选项顺序，共 72 个请求。[预登记与解码规则](../../experiments/native_idh_choice_20261122/plan.json)'
    if choice:
        choice_n=choice['responses']
        assert choice['complete'] and choice_n==72 and choice['questions']==9
        assert sha256(ROOT/choice['archive'])==choice['archive_sha256'] and sha256(choice_dir/'scores.jsonl')==choice['scores_sha256']
        choice_rows=read_jsonl(choice_dir/'scores.jsonl')
        menus={r['request_id']:r['options'] for r in read_jsonl(ROOT/'experiments/native_idh_choice_20261122/requests.jsonl')}
        matched={}
        for row in choice_rows:
            matched.setdefault((row['question_id'],row['permutation']),{})[row['condition']]=row
        comparisons=[]
        for (qid,order),cells in sorted(matched.items()):
            assert set(cells)=={'native_AB','swapped','sequence','text_facts'}
            assert all(menus[c['request_id']]==menus[cells['native_AB']['request_id']] for c in cells.values())
            primary=cells['native_AB']
            comparisons.append(dict(question_id=qid,option_order=order,options=menus[primary['request_id']],
                rows={k:r['request_id'] for k,r in cells.items()},expected={k:r['expected'] for k,r in cells.items()},
                restricted_predictions={k:r['restricted_category'] for k,r in cells.items()},first_tokens={k:r['raw'] for k,r in cells.items()}))
        assert len(comparisons)==18
        write_jsonl(choice_dir/'matched_conditions.jsonl',comparisons)
        identical=sum(len({v['restricted_predictions'][c] for c in ('native_AB','swapped','sequence')})==1 for v in comparisons)
        changed_key=sum(v['expected']['native_AB']!=v['expected']['swapped'] for v in comparisons)
        preambles=sum(all(v['first_tokens'][c]=='The' for c in ('native_AB','swapped','sequence')) for v in comparisons)
        headings=['| 输入 | 自由输出答对／18 | 选项内最高概率答对／18 | 两种顺序自由输出均正确／9 | 两种顺序选项内均正确／9 |',
                  '|---|---:|---:|---:|---:|']
        for key,label in [('native_AB','原生双态'),('swapped','交换两态'),('sequence','逐题匹配序列'),('text_facts','给定几何事实')]:
            sub=[r for r in choice_rows if r['condition']==key];v=choice['conditions'][key]
            assert len(sub)==v['n']==18 and len({r['question_id'] for r in sub})==v['questions']==9
            headings.append(f"| {label} | {v['greedy']}/18 | {v['restricted']}/18 | {v['both_orders_greedy']}/9 | {v['both_orders_restricted']}/9 |")
        choice_result=(f"对同一批 9 道题另做五选一。每道题在四种输入下分别运行两种选项顺序。作业 {choice['job']} 的 **{choice_n}/72 条**回答已逐题核验。自由输出按模型实际生成的第一个 token 评分。选项内评分按 A–E 各自两种写法的概率之和取最大值。仅在两个顺序都答对时，才计入表中最后两列。"
            f"[冻结方案](../../experiments/native_idh_choice_20261122/plan.json) · [原始输出及首 token 分数](../../{choice['archive']}) · [逐题评分](../../review/native_idh_choice_20261122/scores.jsonl)\n\n"+'\n'.join(headings))
        choice_result+=(f"\n\n固定题目和选项顺序后，原生双态、交换两态和纯序列三种输入在 **{identical}/18** 个比较中选出了相同的最高概率类别。交换两态本应让其中 {changed_key} 个比较的正确类别改变。自由生成在三种输入下均以 `The` 开头的比较有 {preambles}/18 个。原生双态平均分配给五个选项的总概率为 {percent(choice['conditions']['native_AB']['mean_option_mass'])}，给定事实后为 {percent(choice['conditions']['text_facts']['mean_option_mass'])}。这些数字来自同一套 9 道题、同一个异源系统。"
            "[同题同选项顺序逐项对照](../../review/native_idh_choice_20261122/matched_conditions.jsonl)")
    masked_dir=ROOT/'review/native_idh_seqres_20261122';masked_path=masked_dir/'latest_verified.json'
    support=load(masked_dir/'coordinate_support.json');control=load(masked_dir/'parser_control.json')
    assert support['observed_rows']+support['masked_rows']==support['full_rows']==693 and control['identical_features']
    masked=load(masked_path) if masked_path.is_file() else None
    masked_n=masked['free']+masked['choices'] if masked else 0
    masked_text=(f"原方案要求查询所需的局部原子足够完整。对这 9 道跨链 Cα 接触题，两个状态的查询原子均已实测。本项保留两条链的全部 **{support['full_rows']} 个序列位置**和装配 1 的相对位姿，并将两态可见范围匹配。"
        f"{support['observed_rows']} 个位置在两态都具有唯一、全占有率的 N／Cα／C／O，其中两条链分别有 {support['chains']['X']['common']}/{support['chains']['X']['length']} 和 {support['chains']['Y']['common']}/{support['chains']['Y']['length']} 个位置。另 {support['masked_rows']} 个位置保留真实氨基酸，两态同时关闭其结构特征。"
        f"新增读取器结合 PDB 的 SEQRES 与原位 ATOM 编号，将这些位置交给官方 ProteinMPNN 的缺失坐标掩码。全部实测的 {control['rows']} 位对照在原读取器和新读取器下产生逐值相同的结构表示。"
        "[逐位点可见范围](../../review/native_idh_seqres_20261122/coordinate_support.json) · [读取器数值对照](../../review/native_idh_seqres_20261122/parser_control.json) · [冻结方案](../../experiments/native_idh_seqres_20261122/eligibility.json)")
    if masked:
        assert masked['complete'] and masked_n==171 and masked['observed_backbone_rows']==support['observed_rows']
        assert sha256(ROOT/masked['source_archive'])==masked['archive_sha256']
        assert sha256(masked_dir/'free_scores.jsonl')==masked['free_scores_sha256'] and sha256(masked_dir/'choice_scores.jsonl')==masked['choice_scores_sha256']
        assert sha256(masked_dir/'paired_with_contiguous_regions.jsonl')==masked['matched_with_contiguous_regions_sha256']
        free_stat=masked['json_by_condition'];mc=masked['choice_by_condition'];table=['| 同题输入 | 自由 JSON 全字段正确／9 | 五选一自由答对／18 | 选项内最高概率答对／18 | 两种顺序选项内均正确／9 |','|---|---:|---:|---:|---:|']
        for j,k,label in [('paired','native_AB','原生双态'),('swapped','swapped','交换两态'),('sequence','sequence','逐题匹配序列'),('facts','text_facts','给定几何事实')]:
            m=mc[k];table.append(f"| {label} | {free_stat[j]['complete_answer_correct']}/9 | {m['greedy']}/18 | {m['restricted']}/18 | {m['both_restricted']}/9 |")
        masked_text+=(f"\n\n该条件已完成 **{masked['free']}/99 条自由回答和 {masked['choices']}/72 条五选一**。三份运行回执都核验了跨链邻居、缺失处结构表示为零、两态该处融合表示一致、同态对照、交换、刚体变换、重编号和匿名链名。"
            f"这些对照的融合表示最大绝对误差为 {masked['max_invariance_error']:.6f}。按同题、同选项顺序比较，原生双态、交换和纯序列在 {masked['unchanged_native_swapped_sequence']}/18 次比较中给出了同一最高概率类别。"
            f"将两种坐标覆盖范围在同题、同选项顺序下配对，原生双态的最高概率类别有 {masked['native_category_unchanged_after_extending_input']}/18 次保持一致。"
            f"作业号为 {'、'.join(masked['shard_jobs'].values())}，Slurm 分配合计 {masked['allocated_cpu_core_hours']:.2f} 核小时，均在 CPU 队列正常退出。"
            f"[原始回答与分片输入审计](../../{masked['source_archive']}) · [自由回答逐题评分](../../review/native_idh_seqres_20261122/free_scores.jsonl) · [五选一逐题评分](../../review/native_idh_seqres_20261122/choice_scores.jsonl) · [两种坐标覆盖范围的逐题对照](../../review/native_idh_seqres_20261122/paired_with_contiguous_regions.jsonl)\n\n"+'\n'.join(table))
    else:masked_text+='\n\n同题自由回答 99 条和五选一 72 条已冻结，已取回评分 0/171 条。'
    frequency_dir=ROOT/'review/contact_frequency_reference_20261121'
    frequency=load(frequency_dir/'summary.json');freq=frequency['scores']
    assert frequency['complete'] and frequency['main_questions']==2006 and sha256(frequency_dir/'paired_scores.jsonl')==frequency['paired_scores_sha256']
    assay_dir=ROOT/'review/strict_pocket_assay_controls_20261121'
    assay=load(assay_dir/'summary.json')
    assert assay['complete'] and sha256(assay_dir/'scored_controls.jsonl')==assay['scores_sha256']
    lid=load(ROOT/'review/tocopherol_gate_20261121/summary.json')
    lid_dir=ROOT/'review/tocopherol_gate_qa_20261121'
    assert lid['physical_pairs']==1 and lid['primary_questions']==1 and lid['sensitivity_direction_agrees']
    lid_primary,lid_copy=lid['primary'],lid['sensitivity']
    lid_result=load(lid_dir/'latest_verified.json') if (lid_dir/'latest_verified.json').is_file() else None
    if lid_result:
        assert lid_result['complete'] and lid_result['responses']==23 and sha256(ROOT/lid_result['archive'])==lid_result['archive_sha256']
        assert sha256(lid_dir/'scores.jsonl')==lid_result['scored_rows_sha256']
        lid_models=lid_result['by_arm']
        format_check=load(lid_dir/'outer_fence_summary.json')
        assert format_check['primary_scores_sha256']==lid_result['scored_rows_sha256'] and format_check['newly_passing']==[['qwen35_9b','facts']]
        lid_status=(f"作业 {lid_result['job']} 已回收 23/23 条回答。直接给配对坐标时，Qwen3.5-9B 完整正确 {int(lid_models['qwen35_9b']['paired']['full'])}/1，Fold2Reason 为 {int(lid_models['fold2reason']['paired']['full'])}/1。"
                    f"给定几何事实时分别为 {int(lid_models['qwen35_9b']['facts']['full'])}/1 和 {int(lid_models['fold2reason']['facts']['full'])}/1。允许自主调用的配对题完整正确 {int(lid_models['qwen35_9b_agent']['paired']['full'])}/1，"
                    f"实际工具调用 {lid_result['tool_calls']} 次。在事后的格式复核中，只移除包围整份回答的 Markdown 代码围栏，Qwen 给定事实这一条随即通过全部几何和证据检查。主表沿用原先的严格 JSON 评分。"
                    f"[逐题评分](../../review/tocopherol_gate_qa_20261121/scores.jsonl) · [格式复核](../../review/tocopherol_gate_qa_20261121/outer_fence_audit.jsonl) · [门控作业回执](../../review/tocopherol_gate_qa_20261121/slurm_completed_20580034.jpg)")
    else:lid_status="Qwen3.5-9B 与 Fold2Reason 的 11 种同题条件及 1 条自主工具条件已冻结，仍待推理回收与评分。[请求登记](../../review/tocopherol_gate_qa_20261121/packet_receipt.json)"
    flavin=read_jsonl(ROOT/'review/native_flavin_siblings_20261121/pair_audit.jsonl')[0]
    fguard=load(ROOT/'review/native_flavin_family_20261121/summary.json')
    assert flavin['diffraction']=='distinct' and fguard['stable_questions_with_coordinates']==6
    md_link='[扩展面板全部逐题答案](../../review/atlas_family_panel_20261121/questions_and_fixed_answers.jsonl)' if md['complete'] else '[已冻结的 50 个蛋白](../../experiments/atlas_family_panel_20261121/selected.json)'
    effects=compare_arms()
    assert effects['scored_rows_sha256']==remote['rows_sha256']
    inv=metrics['e6']['base']; nat=metrics['native']; tgt=lambda cond,m:inv[cond][m]['success']
    views={'full_atoms':'完整原子坐标','se3_full_atoms':'刚体变换后的原子坐标','facts':'给定几何事实','swapped_facts':'交换两态的几何事实','sequence':'逐题匹配序列','missing_B_facts':'缺失 B 的几何事实'}
    baseline=remote['by_run'].get('base',{}); btable=[]
    for k,title in views.items():
        v=baseline.get(k); scored=0 if not v else v['n']
        correct='待评分' if not v else f"{v['complete']}/{scored}"
        macro=percent(v['family_macro']) if v and v['n']==4 and v['family_n']==3 else '待回齐'
        btable.append(f'| {title} | {scored}/4 | {correct} | {macro} |')
    all_contrasts=all('paired_family_macro_change' in v for cond in effects['conditions'].values() for v in cond.values())
    contrast_coverage=('六种输入与四种训练方法的 24 项比较均已集齐三个种子。' if all_contrasts else '表中标出尚未收齐三个种子的比较。')
    acct_path=remote_path.parent/'cluster_accounting.json'
    accounting=load(acct_path) if acct_path.is_file() else None
    accounting_text=''
    slurm_image=next((p for p in sorted(remote_path.parent.glob('slurm_completed_20577797.*')) if p.suffix.lower() in {'.jpg','.png'}),None)
    if accounting:
        assert accounting['archive_sha256']==remote['archive_sha256'] and remote['complete']
        hours=accounting['allocated_core_hours'];assert set(hours)=={'transfer','gate','native','native_options'}
        accounting_text=(f"Slurm 分配记录已与各条回答的作业号核对。严格口袋原阵列及续跑合计 {hours['transfer']:.2f} 核小时，新增门控 {hours['gate']:.2f} 核小时，IDH3 原生自由回答 {hours['native']:.2f} 核小时，五选一 {hours['native_options']:.2f} 核小时。四项均在免费 CPU 队列运行，GPU 用量为 0。严格口袋的分配用时包含此前超时或节点故障的原分片。"
            "[逐作业 Slurm 记录](../../review/strict_transfer_20261121/cluster_accounting.json)")
        if slurm_image:
            accounting_text+=f" · [算力中心终端完成回执](../../{slurm_image.relative_to(ROOT).as_posix()})"
    arms={'single_state':'单态训练','paired':'配对训练','paired_plus_invariance':'配对加不变性','paired_plus_evidence':'配对加证据'}
    etable=[]
    for condition,title in views.items():
        cells=[]
        for k in arms:
            s=effects['conditions'][condition][k]
            cells.append(f"{100*s['paired_family_macro_change']:+.2f}" if 'paired_family_macro_change' in s else f"已齐 {len(s['complete_seeds'])}/3 种子")
        etable.append('| '+title+' | '+' | '.join(cells)+' |')
    ntable='\n'.join(f"| {label} | {round(52*nat[k]['micro']['restricted_correct'])}/52 | {percent(nat[k]['micro']['option_mass'])} | {nat[k]['micro']['conditional_brier']:.3f} | {nat[k]['micro']['six_class_brier']:.3f} | {cal['conditions'][k]['pooled']['ECE']:.4f} |" for k,label in [('native_AB','原生双态'),('sequence','序列'),('swapped','交换双态'),('text_facts','文本事实')])
    reproduce=''
    if remote['complete'] and lid_result and masked and gly and bran:
        archives=[];commands=[]
        for title,scorer,receipt in [
                ('严格口袋迁移','evaluation.score_strict_transfer_20261121',remote),
                ('天然门控','evaluation.tocopherol_gate_qa_20261121 score',lid_result),
                ('IDH3 全长双链','evaluation.score_native_idh_seqres_20261122',masked),
                ('甘氨酸脱羧酶全长四链','evaluation.score_native_glycine_20261122',gly),
                ('支链酮酸脱氢酶全长四链','evaluation.native_branched_acid_20261122 score',bran)]:
            path=ROOT/(receipt.get('source_archive') or receipt['archive'])
            digest=receipt['archive_sha256'];size=path.stat().st_size
            assert sha256(path)==digest
            commands.append(f"python -m {scorer} {path.name} {size} {digest}")
            archives.append(dict(experiment=title,file=path.relative_to(ROOT).as_posix(),bytes=size,sha256=digest,
                scorer_module_sha256=sha256(ROOT/(scorer.split()[0].replace('.','/')+'.py')),score_command=commands[-1]))
        commands.extend('python -m evaluation.'+stage for stage in ('strict_reaudit_evidence_20261121','cluster_accounting_reaudit_20261121','report_guide_reaudit_20261121'))
        dump(OUT/'reproduce_latest.json',dict(archives=archives,commands=commands,strict_screen_hash=sha256(OUT/'strict_screen_summary.json'),
            historical_274_archive_sha256=requested['initial_archive_sha256']))
        reproduce=('\n## 本轮原始输出与本地复算\n\n在已配置评测依赖的项目根目录，可用下列命令从本地保存的原始输出复算五个批次。'
            '这些归档保留推理输入指纹、实际模型输出和运行回执。严格口袋的筛查复算另使用项目中已保存的公开坐标与逐文件校验值。'
            '[归档路径、字节数、SHA-256 和评分器指纹](../../review/guide_reaudit_20261121/reproduce_latest.json)\n\n'
            + '\n'.join(f"- [{r['experiment']}的原始归档](../../{r['file']})" for r in archives)
            +'\n\n```sh\n'+'\n'.join(commands)+'\n```\n')
    report=f'''# 第 5–7 周补做实验与八周验收

严格口袋作业 **{remote['job']}** 及其续跑共已评分 **{len(rows)}/336 条**，其中固定解码 {fixed}/312 条，重复采样 {sampled}/24 条。最近一次通过本地校验的归档时间为 **{when}（北京时间）**。这项迁移实验使用三个与 E6 训练、验证集隔离的既有口袋家族。新增天然门控已评分 **23/23 条**，对应一个独立功能问题。三个新增重排体系的全长原生多链问答已评分 **{masked_n+gly_n+bran_n}/423 条**，每个体系各有 9 道几何问题。[严格口袋逐检查点评分](../../review/strict_transfer_20261121/latest_verified.json) · [门控作业回执](../../review/tocopherol_gate_qa_20261121/latest_verified.json) · [原生多链逐题对照](../../review/guide_reaudit_20261121/full_native_matched_summary.json)

本版逐项对应 10 月 6 日研究方案和用户所附讲解。讲解第 17.1 节将 E1–E4 列为最小实验，E5、E6 为扩展。表中的分母分别为构象对、独立组、独立题或回答次数。[原研究方案](../../同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md) · [与本次附件逐字节相同的讲解](source_guide_20261116.md) · [前一批实验原始归档与评分](EXPERIMENT_STATUS_20261120_CONTINUATION.md)

以此前已取回的 274 条为起点，逐条比较原始回答，{requested['unchanged_original']} 条的内容逐字节一致。指定续跑的 62 条中已取回并评分 **{requested['verified']}/62**。输出能解析为 JSON 的有 {requested['json_valid']} 条，符合冻结字段要求的有 {requested['schema_valid']} 条，触及输出长度上限的有 {requested['at_generation_limit']} 条。开闭标签正确 **{requested['label_correct']}/{requested['verified']}**，含入口、体积与可达性证据的全字段正确 **{requested['all_fields_correct']}/{requested['verified']}**。这批分母由各检查点在当时尚未写出的请求决定。[62 条续跑的逐题评分](../../review/strict_transfer_20261121/requested_62_scores.jsonl) · [按输入条件统计与归档校验](../../review/strict_transfer_20261121/requested_continuation.json)

## E1–E6 逐项核验

| 原实验 | 实跑结果 | 仍缺或解释范围 |
|---|---|---|
| E1 核心能力 | 接触主集 223 对、2,006 题、132 个保守组，9B 单态回答 4,012 条。双态都判对 659/2,006（32.85%），按保守组等权为 33.89%（95% 区间 32.72%–35.06%），完整证据正确 13/2,006。确定性程序答对 2,006/2,006。27B 直接回答子集为 23/64，Prot2Chat 三种结构条件各 0/146，主要失败在输出格式。接触变化排序、多条件合取和界面角度等已评分 298 条。门控七题的 Fold2Reason 双态完整正确 0/7，给定事实 6/7。 | 严格开闭新家族没有合格题目。功能性门控的独立家族覆盖有限。[原基线分母及评分](../eight_week_completion_20261110/REPORT.md) |
| E2 输入消融 | 六个连续口袋家族共 36 条直接回答，给定几何事实完整正确 6/6，全原子坐标 0/6。原生多链五选一的四种输入均已评分。 | 全原子和事实输入反映不同能力。见下表的选项概率和固定分母。 |
| E3 必要对照 | 同题序列、交换、刚体变换、重编号、匿名化、A/A 和证据缺失已有实际输出。本轮从 13 个 E6 检查点补算 416 组变换前后配对。 | 新家族盲测尚无可施加这些对照的阳性样本。 |
| E4 工具作用 | 门控固定程序 7/7，自主工具 6/7，实际调用 14 次。连续口袋固定程序 36/36，直接模型 17/36，允许自主调用时 24/36，实际调用 0 次。 | 六家族这批的分数差无法归因于实际几何工具调用。 |
| E5 表示瓶颈 | ESM3、DPLM2 的表示探针和重建已有记录。3 个异源复合物、26 题共 208 条原生五选一读出。酵母四链 6 道自然稳定题已评分 66 条。另有界面重排原生问答，IDH3 双链全长已评分 {masked_n}/171 条，甘氨酸脱羧酶四链全长 {gly_n}/126 条。同晶型异束线的支链酮酸脱氢酶补充组 {bran_n}/126 条。 | 既有血红蛋白两态各 574/574 位主链实测。新增重排体系仍有非查询位置缺实测主链。 |
| E6 迁移改进 | 100 对开发池中 92 对训练、8 对验证。四组各三种子，768 次更新、2,912 条回答均已验收。32 个保守组的 64 道接触诊断题中，基础模型全字段正确 2/64，四组的三种子等权正确率依次为 2.08%、2.08%、2.08%、2.60%。另实测接触训练到严格口袋的迁移。 | 全项目首次纳入的严格阳性家族为 0。既有三家族的回顾性评测见下节。 |

[门控及 Fold2Reason 同题评测](EXPERIMENT_STATUS_20261118.md) · [排序、合取和界面组合题](COMPOSITIONAL_RESULTS_20261115.md) · [原生多链结构适用性与逐对审计](../../review/native_plinder_constructs_20261121/summary.json)

## 接触主集按实验结构公开日期分层

使用原始 mmCIF 首次公开日期和原作业的 4,012 条回答。每对按两态中较晚的公开日期进入四个互斥时段，另列两态均较新的子集。组间不确定性以 5,000 次保守组 bootstrap 计算。模型的训练资料截止日期未知，因此这些数字描述公开时间分层的表现。[逐对发布日期和原始文件校验](../../review/contact_release_dates_20261121/pair_release_dates.jsonl) · [分层正确率、证据和区间](../../review/contact_release_dates_20261121/summary.json)

| 首次可获得配对的时间 | 构象对 | 保守组 | 双态答对／总题 | 保守组等权正确率（95% 区间） |
|---|---:|---:|---:|---:|
{chr(10).join(datelines)}

讲解第 9.3 节的简单频率基线也已补算。只用 E6 的 {frequency['training_pairs']} 个训练构象对，{frequency['training_questions']} 道题的两态共出现接触和无接触各 {frequency['training_state_counts']['contact']} 次。用这个频率独立预测两态，主集保守组等权期望正确率为 {percent(freq['expected_isolated']['group_macro'])}。按训练中的四类变化频率成对预测，期望为 {percent(freq['expected_pair']['group_macro'])}。始终答接触和始终答无接触分别为 {percent(freq['always_contact']['group_macro'])} 和 {percent(freq['always_no_contact']['group_macro'])}。在相同分母上，Qwen3.5-9B 为 {percent(freq['qwen']['group_macro'])}，相对始终答无接触低 {-100*freq['always_no_contact']['qwen_minus_control']:.2f} 个百分点（成组配对 95% 区间 {100*freq['always_no_contact']['paired_group_CI95'][0]:.2f} 至 {100*freq['always_no_contact']['paired_group_CI95'][1]:.2f}）。这是对已冻结主集的事后基线分析。[基线逐题结果](../../review/contact_frequency_reference_20261121/paired_scores.jsonl) · [全部基线及分组区间](../../review/contact_frequency_reference_20261121/summary.json)

## 新严格口袋家族的筛选

本轮去重登记 {strict['unique_selected_specs']:,} 个配对、链与配体规格。明确位点后实际核验 {strict['sites']:,} 条位点比较记录，按配体在原始 PDB 中的链与位置去重涉及 **{strict['unique_deposited_reference_ligand_instances']:,} 个实测配体实例**。同一个实例可以与不同结构或链副本比较。{grid} 条位点比较完成全部适用网格，共 {measures} 组测量。与既有几何记录逐键去重后，本轮增加 **{strict['added_geometry_specs']} 个实际检查规格、{strict['added_unordered_pairs']} 对不同 PDB 结构**。累计达到 **{strict['cumulative_geometry_specs']:,} 个规格、{strict['cumulative_unordered_pairs']} 对结构**。表中重取域注释的规格已计入其原登记批次。

| 候选来源 | 登记规格 | 通过家族与构建体检查 | 明确位点 | 完整网格位点 | 严格准入位点 |
|---|---:|---:|---:|---:|---:|
{cohort_table(strict)}

Wankowicz 等人比较了按序列、晶型和分辨率匹配的游离及结合态晶体结构。论文概述的初始匹配数为 1,205。作者当前发布的补表 2 有 {match_import['source_rows']:,} 条数据记录，核对编号并去重后得到 {elife_selection['physical_source_pairs']:,} 对可定位的结构。按本轮天然代谢及营养相关蛋白取样范围，再查构建体、历史数据和家族隔离后，未增加可进入原子比较的配对。这 {elife_selection['physical_source_pairs']:,} 对计入文献候选数，实际几何分母见上表。[原论文与补表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC9084896/) · [编号及行数审计](../../experiments/strict_elife_matched_pairs_20261122/supplement_import.json) · [逐对筛查](../../review/strict_elife_matched_pairs_20261122/author_pairs.jsonl)

Clark 等人的补表含 {moad_source['source_families']} 个蛋白组、{moad_source['apo_memberships']:,} 个游离态和 {moad_source['holo_memberships']:,} 个结合态。组内逐一配对产生 {moad_source['distinct_directions']:,} 个候选。按构建体和家族隔离筛查后，两种代谢酶共 {moad_site['distinct_PDB_pairs']} 对结构、{moad_site['qualified_parents']} 种定向链与配体组合进入几何复核。在 {moad_site['fixed_sites']} 次位点比较中，{moad_site['reasons']['local_atoms_incomplete_or_ambiguous']} 次因局部原子不完整或有歧义被排除，{moad_site['reasons']['ValueError:unresolved_aperture_CA']} 次缺入口测量所需的 Cα。两条已撤换 PDB 的正式替代条目均属于这批代谢蛋白取样范围之外。[原论文及补表](https://pmc.ncbi.nlm.nih.gov/articles/PMC7522209/) · [全部候选配对](../../review/strict_moad_ligand_sites_20261122/author_pairs.jsonl) · [逐位点原子判定](../../review/strict_moad_ligand_sites_20261122/geometry_cases.jsonl) · [撤换记录](../../review/strict_moad_ligand_sites_20261122/replacement_entries.json)

对两种入选蛋白又回查全部 {moad_sub_source['deposits']} 份同登录号沉积，覆盖新配体、共同配体、链副本及两个方向。去掉已登记的组合后，{moad_more['qualified_parents']} 个规格通过隔离，{moad_more['fixed_sites']} 次位点比较中严格阳性为 {moad_more['admitted_strict_sites']}。另外排除这两个原登录号，遍查 CATH 中这两个超家族的 {mh_source['released_entries']} 份沉积，找到其他 {len(mh_source['other_accessions'])} 个合格登录号。{mh_res['fixed_sites']} 次位点比较均有配体原子歧义。[其他同蛋白构象](../../review/strict_moad_site_siblings_20261122/summary.json) · [不同登录号的家族覆盖](../../review/strict_moad_metabolic_homologs_20261122/homolog_census.json) · [不同蛋白的逐位点证据](../../review/strict_moad_metabolic_homologs_20261122/geometry_cases.jsonl)

按冻结规则核查完整化学序列、目标链及长伙伴的家族注释与同源、局部重原子与占有率，再在同一位点复算两种对齐、链与生物学装配、网格和探针变化。严格标签要求入口变化超过 0.5 Å、主条件的体积差同时达到 50 Å³ 和 20%，并通过方向一致性检查。每个位点都保留了独立坐标证据，共 {len(exclusions)}/{strict['sites']}。其中 {reasons['local_atoms_incomplete_or_ambiguous']} 个有局部蛋白原子缺失或歧义，{reasons['aperture_below_frozen_margin']} 个入口变化不足，{reasons['full_grid_failed_strict_joint_rule']} 个走完整套网格后未过联合判据。[逐位点独立证据](../../review/guide_reaudit_20261121/strict_exclusion_witnesses.jsonl) · [双实现网格复算](../../review/strict_near_complete_20261121/independent_grid_summary.json)

RCSB 初筛包含 9,395 个沉积条目。PLINDER 的 1,003,667 个公开配对链接中，140,613 条进入目标范围，17,625 条匹配来源链和构建体，62 个新配对规格已全部判定。进一步直接使用链归档，在 58,937 个高分辨率条目中形成含 930 个规格的候选池，首批和余项均已完成。数据库配对仅用来寻找结构；问答真值取自对应原始原子坐标。[RCSB 来源与取样](../../review/strict_rcsb_census_20261121/selection.json) · [PLINDER 来源与取样](../../review/strict_plinder_20261121/selection.json) · [930 个候选的来源](../../review/strict_near_complete_20261121/selection.json) · [PLINDER 官方数据说明](https://plinder-org.github.io/plinder/dataset.html)

另用 ATLAS 目录中通过家族隔离的 141 条链、140 个不同 UniProt 号检索实验晶体结构。在有候选的 16 个 UniProt 号上得到 99 个配对规格，33 个通过家族及构建体检查，定位到 7 个配体位点，0 个通过严格开闭判定。这批的原子来自实验晶体结构。[候选池与逐位点判定](../../review/strict_catalog_families_20261121/summary.json)

对 309 对已通过家族核验的结构调换参考方向、检查其他链和配体，4,288 个可能组合中有 59 个未经检查且参考位点合格的规格，已全部复算。对沉积作者在标题中明确写为开放或闭合的候选，也核完 11 个规格。另有 21 个通过原子检查的新参考配体位点，从 9 个 UniProt 号找到 92 个沉积条目，余下 9 个规格都未通过联合判据。把来源扩展到两态都在 2024 年起公开的结构后，9,192 个条目中登记了 82 个新规格，均未通过完整家族隔离。[替代链和配体的筛查](../../review/strict_associated_chemistry_20261121/selection.json) · [作者标注开闭的结构](../../review/strict_named_conformations_20261121/summary.json) · [新参考位点的其他结构](../../review/strict_new_reference_siblings_20261121/selection.json) · [近期结构的家族门槛](../../review/strict_recent_deposits_20261121/family_summary.json)

正式发布的 CATH 4.4 列出了实验结构域及其在完整序列上的边界。重新检查 {recovered['candidate_cohorts']} 批中 {recovered['checked_PDBs']} 个 PDB 对应的 {recovered['unique_unresolved_specs']} 个未决配对规格，{recovered['qualifying_for_recheck']} 个恢复了足够注释，最终 {release_cohort['qualified_parents']} 对通过全部家族和构建体检查。逐位点复算中，37 个配体重原子不全或有重复，19 个局部蛋白原子不全或有歧义，6 个缺入口 Cα，5 个配体有备选构象，2 个缺对齐锚点。再检索三种恢复注释的蛋白及人维生素 E 转运蛋白、酵母 Sfh1 的全部 {inspected['distinct_PDB']} 个沉积条目，{inspected['new_possible_specs']:,} 种潜在搭配对应 {inspected['new_reference_chain_CCD']} 个新参照链与配体组合，逐一核查得到 {inspected['unique_reference_instances']} 个实际配体实例，均未通过完整参照位点要求。[正式分类来源](https://www.cathdb.info/download) · [逐链复核](../../review/cath_released_domain_audit_20261121/summary.json) · [69 对的几何结果](../../review/strict_cath_released_20261121/summary.json) · [全部参照实例及原因](../../review/strict_released_siblings_20261121/reference_quality.jsonl)

另从 CryptoSite 作者补充表 S1、S5 提取并逐行核查 {curated['author_rows']} 个实例，已取回全部 {curated['retrieved_PDB']} 个不同 PDB 的元数据。{curated['eligible_reference_CCDs']} 个通过本项目未见家族与参照纳入条件。因序列／Pfam 已见排除 21 条，因 ECOD 已见或缺注释排除 29 条，其余受物种、分辨率、复合配体或构建体条件限制。[作者论文及补充表](https://salilab.org/pdf/Cimermancic_JMolBiol_2016.pdf) · [逐例核验](../../review/strict_cryptosite_curated_20261121/author_row_review.jsonl)

向此前物种清单以外的绿色植物、绿藻扩展，在 RCSB 核对 {plants['scope']['rcsb_polymer_entities']:,} 个聚合物实体。与 PLINDER 核对后，初筛覆盖 {plants['scope']['archive_source_taxa']} 个来源分类单元。只对代谢与光合蛋白继续复算，登记 {plants['selected']} 个规格，{plant_geometry['fixed_sites']} 个明确位点完成原子核验。{plant_geometry['reasons']['local_atoms_incomplete_or_ambiguous']} 个位点局部原子不全或有歧义，所有位点均未取得严格开闭标签。[筛查范围和冻结名单](../../experiments/strict_green_metabolism_20261121/scope_audit.json) · [逐位点判定](../../review/strict_green_metabolism_20261121/geometry_cases.jsonl)

用本次筛查的同一套程序重测全部 4 对既有阳性，并为每对构造一次参考坐标与自身的对照。**{assay['recovered_positives']}/4 个既有阳性的方向和入口距离均复现，{assay['equal_state_controls']}/4 个同坐标对照均未触发开闭标签**。共重测 {assay['parameter_settings']} 组参数，用第二种算法重算 {assay['independent_primary_comparisons']} 个主网格状态读数。这里的独立家族数仍为原有 3 个。[阳性和同坐标对照逐例评分](../../review/strict_pocket_assay_controls_20261121/scored_controls.jsonl) · [第二种网格算法复核](../../review/strict_pocket_assay_controls_20261121/independent_grid_summary.json)

复核历史几何阳性的 FVIIa。6 对均与 8QQ6 共享一个状态，254 个残基的目标链化学序列逐位相同，但 6 对的其他沉积蛋白链组成均有差异。该候选的两个 Pfam 已在全项目历史中出现，按实际 E6 划分还检出训练集 ECOD H 组重合，故新增严格家族仍为 0。[六对的逐链化学核验](../../review/guide_additional_families_20261121/fviia_constructs.jsonl) · [与实际训练、验证清单的比对](../../review/guide_additional_families_20261121/summary.json)

AHoJ-DB 作者的完整口袋子集含 {ahoj['public_rows']:,} 条公开记录。在原先限定的物种中，{ahoj['repeated_exact_chain_annotations']:,} 条具有同构建体的其他结构，{ahoj['family_eligible_references']} 条通过初步家族检查。规定的代谢蛋白范围有 {ahoj['metabolic_pool']} 个参考位点，全部核查完毕。{ahoj['complete_references']} 个参考位点原子完整，进入 {ahgeom['fixed_sites']} 个两态比较。{ahgeom['reasons']['aperture_below_frozen_margin']} 个入口变化不足，{ahgeom['reasons']['ValueError:deposited_chemical_sequences_differ']} 个在原始 mmCIF 中发现完整化学序列有差异。新增严格阳性为 0。[AHoJ-DB 作者数据](https://apoholo.cz/db/archive) · [首批参考位点](../../review/strict_ahoj_curated_20261121/reference_qc.jsonl) · [余项](../../review/strict_ahoj_remainder_20261121/reference_qc.jsonl) · [逐位点几何与化学核验](../../review/strict_ahoj_curated_20261121/geometry_cases.jsonl)

进一步从此前 AHoJ 队列未包括的 {enzymes['taxa']} 个来源分类单元中筛选，覆盖 {enzymes['archive_entries']:,} 个归档条目。作者数据给出的 {en_refs['selected_references']} 个合格初筛位点均因原子、占有率或配体实例条件排除。另外直接枚举相同来源的沉积构建体，覆盖 {en_pairs['source_entries']:,} 个高分辨率实验条目。登记 {en_pairs['selected_specs']} 个配对与配体规格，{en_geo['qualified_parents']} 个通过家族与构建体核验，{en_geo['distinct_PDB_pairs']} 对结构的 {en_geo['fixed_sites']} 个位点完成几何前置核验。{en_geo['reasons']['local_atoms_incomplete_or_ambiguous']} 处局部原子不全或有歧义，其余 {en_geo['fixed_sites']-en_geo['reasons']['local_atoms_incomplete_or_ambiguous']} 处配体原子不全、占有率或构象有歧义。[作者参考位点核查](../../review/strict_ahoj_enzyme_species_20261121/reference_qc.jsonl) · [独立枚举的逐位点原子记录](../../review/strict_enzyme_constructs_20261121/geometry_cases.jsonl)

PSCDB 的 {psc['author_records']:,} 条运动记录对应 {psc['author_pairs']} 对配体结合与游离结构。按两态分辨率、完整化学构建体、来源和排重规则，剩下 {psc['registered_specs']} 个规格。2HV6／2HV7 的两态可分类结构域各覆盖 {psc_domain['checks'][0]['coverage']*100:.1f}% 的全序列，未通过预注册的结构域覆盖要求。[PSCDB 原始论文](https://doi.org/10.1093/nar/gkr966) · [839 对逐项判定](../../review/strict_pscdb_20261121/author_pairs.jsonl) · [两态结构域核验](../../review/strict_pscdb_20261121/domain_completeness_audit.jsonl)

另重审 PocketMiner 论文补充数据 1 的 {miner['author_pairs']} 对实验结构，{miner['retrieved_metadata']} 个 PDB 均取回了元数据。其中 19 对超出本轮已登记的来源或蛋白功能范围，9 对已使用过沉积结构或测量，6 对为缓冲物或复合配体，其余 4 对涉及历史家族、未解析结构域或不一致的化学构建体。本批新增严格家族为 0。论文给出的运动分类只用于定位原实验。[PocketMiner 原始论文及补充表](https://doi.org/10.1038/s41467-023-36699-3) · [逐行筛查记录](../../review/strict_pocketminer_cases_20261121/source_rows.jsonl)

又从五种已有开盖或口袋结构报道的脂肪酶出发，找齐 {lipases['deposits']} 个含对应 UniProt 号的沉积结构。符合来源和衍射要求的 {lipases['entry_reasons']['domain_gate']} 个条目中，{lipase_reasons['historical_ECOD']} 条链的 ECOD H 组曾在本项目出现，{lipase_reasons['unclassified']} 条链缺少分类。此次没有新增可登记的盲测家族。[脂肪酶 B 开闭态原论文](https://pubmed.ncbi.nlm.nih.gov/26447231/) · [全部来源条目](../../experiments/strict_food_lipases_20261122/source_entries.json) · [逐链家族证据](../../review/strict_food_lipases_20261122/ecod_witnesses.jsonl)

从 {carriers['seed_count']} 个额外的天然配体蛋白及代谢酶出发，检查了含对应登录号的 {carriers['deposits']} 个结构。其中 {carriers['selected_pairs']} 对结构产生 {carriers['selected_specs']} 个未测过的结构方向、链和配体组合。{carrier_geometry['fixed_sites']} 个确实定位到配体的位点均发现局部原子缺失或坐标有歧义，另 {carrier_geometry['nomination_reasons']['no_associated_instance']} 个组合在指定链上无法定位相应实例。文献给出的开盖或配体结合描述没有作为开闭标签。[全部候选与来源](../../experiments/strict_gate_carriers_20261122/selection_protocol.json) · [逐位点结构判定](../../review/strict_gate_carriers_20261122/geometry_cases.jsonl)

Alonso-Gil 的糖结合酶清单中有 {sugar['physical_source_pairs']} 对不同的实验结构。两态共 {sugar['fetched_metadata']} 个条目均已取回元数据。其中 {sugar['reasons']['source_or_function']} 对不在已登记的来源和功能范围，{sugar['reasons']['method_or_resolution']} 对未满足衍射条件，{sugar['reasons']['unequal_protein_constructs']} 对构建体不同，{sugar['reasons']['no_bound_specific_single_CCD']} 对缺少可单独定义的结合态配体。该清单没有合格盲测位点。[作者数据](https://github.com/drsalonsogil/Apo-holo) · [39 对逐项筛查](../../review/strict_cazyme_pairs_20261122/author_pairs.jsonl)

另在 SBAlign 作者保存的 D3PM 实验清单中核对了 {dynamics['author_chain_pairs']:,} 个有方向的链对，对应 {dynamics['physical_source_pairs']:,} 对不同沉积结构。按原归档标识核对两态作者链，其中 {dynamics['reasons']['unclassified_historical_or_distinct_ECOD']:,} 个链对受 ECOD 分类、既有家族或两态结构域不一致限制，{dynamics['reasons']['same_or_historical_deposit']} 个链对使用同一或历史沉积。其余链对涉及的 {dynamics['fetched_metadata']} 个条目均已核对原始 RCSB 元数据，{dynamics['reasons']['method_or_resolution']} 对未过衍射条件，{dynamics['reasons']['source_or_function']} 对未过本批来源与功能筛查。进入位点几何复算的为 {dynamics_sites['fixed_sites']} 个。[D3PM 论文](https://doi.org/10.1186/s12859-022-04595-0) · [SBAlign 作者归档](https://doi.org/10.5281/zenodo.8066711) · [逐个链对的判定](../../review/strict_d3pm_archive_20261122/author_pairs.jsonl)

考虑到原方案并未限定物种，另为这两份清单里的七种明确参与糖代谢的酶扩展来源。根据原始结构标题确认了水稻 β-葡糖苷酶及嗜热菌 GH63 糖苷水解酶，并取回七种蛋白的全部 {sugar_siblings['deposits']} 个沉积条目。这批有 {sugar_siblings['entry_reasons']['domain_gate']} 个条目在酶、序列及衍射初筛后到达逐链结构域核验，{sugar_siblings['chain_decisions']['unresolved_or_historical_ECOD']} 条链受 ECOD 分类或既有家族限制，另 {sugar_siblings['chain_decisions']['unresolved_conflicting_or_historical_CATH']} 条链受 CATH 分类、覆盖或既有家族限制。新的独立候选配对为 {sugar_siblings['selected_pairs']}。[水稻酶的沉积记录](https://www.rcsb.org/structure/3GNP) · [GH63 的沉积记录](https://www.rcsb.org/structure/4WVB) · [全部 33 个条目的逐链复核](../../review/strict_sugar_siblings_20261122/entry_audit.jsonl)

用同批代谢复合物单独寻找严格口袋时，先整组移出产生新界面问答的两个系统。其余 {held['physical_source_pairs']} 对结构按两个参照方向检查，共 {held['author_chain_pairs']} 项。{held['registered_physical_pairs']} 个物理配对得到 {held['registered_specs']} 个不同链或配体规格，其中 {held_ecod} 个都在目标或伙伴上检出历史 ECOD 家族重合。独立性门槛后进入局部口袋几何复算的位点为 0。[选样与方向](../../experiments/strict_unexposed_complex_sites_20261122/cohort.json) · [250 项的逐条排除记录](../../review/strict_unexposed_complex_sites_20261122/metadata_audit.jsonl)

又核查了 {osm['seed_count']} 种有依克多因、甜菜碱、胆碱或海藻糖结合实验的天然蛋白，覆盖 {osm['deposits']} 个沉积条目。{osm['entry_reasons']['domain_gate']} 个条目通过初筛后进入逐链家族复核，{osm['chain_decisions']['unresolved_or_historical_ECOD']} 条链的 ECOD 分类缺失或与历史家族重合；最后可进入局部筛查的独立配对为 {osm['selected_pairs']}。例如，TeaA 的公开研究确实提供了含配体和未结合结构，但在本项目既有家族面板下仍需通过同样的隔离要求。[TeaA 原始实验](https://doi.org/10.1073/pnas.1112534108) · [八种蛋白逐条筛查](../../review/strict_compatible_solutes_20261122/entry_audit.jsonl)

以前有 11 个位点达到入口变化条件并做完整网格复算，涉及 3 类结构域。将这 3 种原蛋白的 UniProt 号全部排除，再在相同 CATH、Pfam 家族中寻找其他蛋白。CATH 4.4 的 {hom['released_entries']} 个沉积条目中，{hom['fetched']} 个现行，另有 {len(replacement)} 个已撤换，其 {len({v['current'] for v in replacement if v['current']})} 个不同的正式替代条目均已包含。{len(hom['new_accessions'])} 种其他蛋白共有 {hom['eligible_entries']} 个条目通过同源来源初筛。{hom_out['qualified_parents']} 个位点规格通过家族复核，实际逐一定位并核查了 **{hom_out['fixed_sites']} 个配体位点**。其中 {hom_out['reasons']['local_atoms_incomplete_or_ambiguous']} 个有邻近蛋白原子缺失或歧义，{hom_out['reasons']['ValueError:ambiguous_ligand_atoms']} 个配体原子有歧义，{hom_out['reasons']['ValueError:unresolved_aperture_CA']} 个缺所需入口 Cα，{hom_out['reasons']['ValueError:ligand_heavy_atoms_incomplete_or_duplicated']} 个配体重原子不完整或重复。严格阳性为 {hom_out['admitted_strict_sites']}。[跨登录号选样](../../experiments/strict_homolog_apertures_20261122/homolog_rule.json) · [175 个位点的原子判定](../../review/strict_homolog_apertures_20261122/geometry_cases.jsonl) · [替代条目核查](../../review/strict_homolog_apertures_20261122/replacement_entries.json)

再沿 7 个原位点所在的代谢与植物配体蛋白追查，要求其他 UniProt 蛋白具有相同的整条链 CATH 结构域组合。{other_hom['released_entries']} 个条目对应 {other_hom['fetched']} 个现行沉积，10 个撤换条目的继任者均已覆盖。{len(other_hom['new_accessions'])} 种其他蛋白的 {other_hom['eligible_entries']} 个沉积通过初筛，{other_sites['qualified_parents']} 个规格通过完整家族门槛。新定位的 {other_sites['fixed_sites']} 个位点中，{other_sites['reasons']['local_atoms_incomplete_or_ambiguous']} 个局部原子缺失或有歧义，{other_sites['reasons']['ValueError:insufficient_lining_residues']} 个缺少足够的口袋内壁残基。合并两批同源筛查后再去重，把其中 {self_qc['reference_instances']} 个此前未单独自比的参考配体实例逐一与自身坐标比较，达到参照质量要求的有 {self_qc['clean_references']} 个。[整链家族选样](../../review/strict_metabolic_aperture_homologs_20261122/homolog_census.json) · [位点排除证据](../../review/strict_metabolic_aperture_homologs_20261122/geometry_cases.jsonl) · [参考位点自比](../../review/strict_homolog_reference_states_20261122/self_reference_quality.jsonl)

在这两批同源蛋白的 {shared['eligible_entries']} 份沉积中，又筛了两态含相同配体的 {shared['directed_specs']} 种链与配体组合，涉及 {shared['candidate_physical_pairs']} 对结构。{shared['reference_instances']} 个实测参照位点中有 {shared['clean_references']} 个局部原子完整。与其他构象配对后，3 个通过家族隔离的位点中有 2 个在另一态缺原子。余下的酵母金属伴侣蛋白 1CC8／1CC7 在同一配体位置的入口由 {shared_site['aperture']['R']:.2f} 变为 {shared_site['aperture']['T']:.2f} Å。独立重算 {shared_grid['parameter_comparisons']} 组参数，主条件体积和方向一致性均未通过。回查两种参照蛋白的全部 {shared_siblings['source_deposits']} 份沉积，余下可测新组合为 {shared_siblings['selected_specs']}。[参照位点原子审查](../../review/strict_shared_ligand_homologs_20261122/reference_quality.jsonl) · [双实现网格结果](../../review/strict_shared_ligand_homologs_20261122/independent_grid_summary.json) · [相同蛋白的其他沉积](../../review/strict_homolog_clean_siblings_20261122/selection.json)

## 文献标注的功能门控

既有配体入口距离面板有 15 道题、10 个保守分组，其中 10 道天然稳定、4 道距离减小、1 道距离增大。它们依据固定入口片段的几何距离分类。下述 23 条推理考查原始文献指定的功能盖部，来自 1 个系统的 1 道独立题。[入口面板的真值与实际基线](EXPERIMENT_STATUS_20261118.md)

在人 α-生育酚转运蛋白的 1OIP 和 1OIZ 中，原始化学序列逐位相同，共 {lid_primary['full_deposited_residues']} 个残基。作者在维生素 E 与去垢剂晶体中分别观察到盖合和盖开。本次取文献指定的盖部 4 个残基和口袋底部 3 个残基，各取 Cα 质心，两种解析方法独立计算两质心间距。主链配对得到 **{lid_primary['distance_A']:.2f} → {lid_primary['distance_B']:.2f} Å**，增加 **{lid_primary['delta_Angstrom']:.2f} Å**。换用开放结构的 B 链副本，增加 {lid_copy['delta_Angstrom']:.2f} Å。两次开态测量共用同一衍射条目。该对可测功能盖部运动，严格口袋盲测还要求同一位点的完整体积和可达性证据，且两态在已发布的 CATH 分类中存在差异。{lid_status} [原始结构论文](https://doi.org/10.1016/S0022-2836(03)00724-1) · [两次独立原子核验](../../review/tocopherol_gate_20261121/geometry.jsonl)

## 接触变化分类

按讲解第 14.3 节，把同题的两个独立单态判定合成接触获得、失去、保持接触、保持不接触四类。全部 2,006 题中有 **{changed_ok}/{changed_n}** 道变化题、**{main_change['correct']-changed_ok}/{2006-changed_n}** 道稳定题得出正确类别。模型给出 {truth_change['retained']['predicted']:,} 次“保持接触”，实际该类只有 {truth_change['retained']['true']} 题。四类平衡准确率为 **{percent(main_change['question_pooled']['balanced_accuracy'])}**，宏 F1 为 **{main_change['question_pooled']['macro_F1']:.4f}**。以 132 个保守组重采样 5,000 次，对应 95% 区间为 {percent(main_change['group_resampling']['balanced_accuracy']['CI95'][0])}–{percent(main_change['group_resampling']['balanced_accuracy']['CI95'][1])} 和 {main_change['group_resampling']['macro_F1']['CI95'][0]:.4f}–{main_change['group_resampling']['macro_F1']['CI95'][1]:.4f}。另在 E6 的 64 道配对题中直接读取模型生成的变化字段，基础模型答对 {direct_change['correct']}/64，平衡准确率 {percent(direct_change['question_pooled']['balanced_accuracy'])}，宏 F1 {direct_change['question_pooled']['macro_F1']:.4f}。两种分母和答题接口各自计算。[主集逐题推导](../../review/contact_change_metrics_20261121/main_derived_changes.jsonl) · [13 个检查点的直接变化回答](../../review/contact_change_metrics_20261121/explicit_E6_changes.jsonl) · [混淆矩阵、逐类分数及分组区间](../../review/contact_change_metrics_20261121/summary.json)

## 三个训练外既有家族的严格口袋迁移

PLA2、TAF1、Fab 共 4 个构象对，其中 TAF1 的两对共享一个结构。按可得注释，与 E6 的实际训练、验证池均未检出 PDB、序列、MMseqs2、Pfam、CATH 或 ECOD H 组重合。这 4 道题在历史实验中已使用。冻结的 24 个请求涵盖每题的六种输入；基础模型和 12 个训练检查点接受原提示。另对基础模型在事实和序列条件下使用三个固定随机种子。已评分 {len(rows)}/336 条，已回齐三次采样的 {len(sampling)}/8 个题目条件中，{ncomplete} 个三次均完整答对。[训练隔离核验](../../review/e6_heldout_family_audit_20261121/summary.json) · [冻结协议](../../experiments/strict_transfer_20261121/protocol.json) · [本次归档逐题评分](../../{remote['scored_rows']})

| 基础模型的同题输入 | 已取回 | 完整正确／已取回 | 三家族等权完整正确率 |
|---|---:|---:|---:|
{chr(10).join(btable)}

纯序列和缺失证据条件按各自冻结的可回答字段及拒答要求评分。家族等权结果在该条件四个构象对集齐后报告。源答案、提示、模型版本、适配器哈希、解码 token 及逐题评分可从归档回查。输入每增加一个版本，独立家族数仍为 3。[本次算力中心原始归档](../../{remote['source_archive']}) · [各训练检查点相对基础模型的同题差值](../../review/strict_transfer_20261121/latest_verified.json)

下表为相对基础模型的完整回答正确率差值，单位为百分点。每个种子先做同题比较，每家族等权，再对 7、17、27 三个训练种子取均值。{contrast_coverage}三家族的效应按描述性结果报告。基础模型的 {same_label}/{len(sampling)} 个完整重复采样题目条件在三次生成中给出了同一个有效标签，{ncomplete}/{len(sampling)} 个三次均满足全部字段要求。此次已核验推理消耗 {int(remote['totals']['input_tokens']):,} 个输入 token、{int(remote['totals']['output_tokens']):,} 个输出 token，各题记录的生成耗时合计 {remote['totals']['elapsed_seconds']/3600:.2f} 小时（并行作业按题累计）。[逐种子、逐家族配对差值](../../review/strict_transfer_20261121/training_arm_effects.json)

{accounting_text}

| 同题输入 | 单态训练 | 配对训练 | 配对加不变性 | 配对加证据 |
|---|---:|---:|---:|---:|
{chr(10).join(etable)}

## 变换正确性与原生多链概率

对原 E6 归档逐条重算 2,912 个分数。基础模型在原始输入和刚体变换两次都答对 A 态、B 态及变化标签的有 {tgt('se3','both_triplets_correct')}/16，连同距离和证据全部正确的有 {tgt('se3','both_complete')}/16。重编号分别为 {tgt('renumber','both_triplets_correct')}/16 和 {tgt('renumber','both_complete')}/16，每组 16 题属于 8 个保守组。另对 13 个检查点的 832 个双态输出按自然变化和稳定分层，基础模型的距离变化绝对误差分别为 {inv['by_truth']['changed']['delta_absolute_error_A']:.2f} Å（32 题）和 {inv['by_truth']['stable']['delta_absolute_error_A']:.2f} Å（32 题）。[逐题变换对照](../../review/guide_reaudit_20261121/e6_invariance_pairs.jsonl) · [逐题双态距离](../../review/guide_reaudit_20261121/e6_paired_distances.jsonl) · [分组区间与全部检查点](../../review/guide_reaudit_20261121/summary.json)

| 原生五选一条件 | 限定选项正确 | 五个有效选项的平均首 token 概率质量 | 五类条件 Brier | 含其他首 token 的六类 Brier | 五类条件 ECE |
|---|---:|---:|---:|---:|---:|
{ntable}

每行来自 26 题、两种选项顺序、3 个复合物。Brier 采用各类概率误差平方和，越小越好。原生双态自由贪心选对 0/52，限定五选一时有 9/52 选对，兼顾两种选项顺序的有 0/26。条件 Brier 只计算给定五个选项的概率分布；六类另计落到其他 token 的概率。从原始首 token 概率同时计算了总体和逐家族的覆盖率—风险曲线。[逐题概率与答案](../../review/guide_reaudit_20261121/native_probability_rows.jsonl) · [风险曲线及家族宏平均](../../review/guide_reaudit_20261121/summary.json)

ECE 使用五个固定等宽置信度区间，基于五个有效选项归一化后的概率。另对新增类群筛选的 {native_extra['raw_structures']} 个实验结构逐链审查。{native_extra['state_reasons']['incomplete_or_ambiguous_backbone']} 个主链不全或有歧义，{native_extra['state_reasons']['noncanonical_polymer']} 个含非标准聚合物，另有装配、长度或多模型问题。通过者为一对天然黄素电子传递复合物结构。两态的 7/9 Å 安全边界内没有接触获得或丢失。[逐题校准](../../review/guide_reaudit_20261121/native_calibration.json) · [89 对完整装配核验](../../review/native_model_partner_pairs_20261121/pairs.jsonl)

对两条伙伴的 UniProt 号取全部 RCSB 沉积交集，仅有 4YLF、4YRY。{flavin['common_hkl']:,} 个共用反射的实测振幅相关系数为 {flavin['amplitude_r']:.3f}，最大晶胞边长差为 {percent(flavin['relative_length_change'])}，通过既定的独立衍射数据判据。按两份原始 mmCIF 重算了 6 道稳定界面题。两个状态共 4 条伙伴链记录，涉及两种序列。4 条记录在已发布的 CATH 4.4 中均缺足够覆盖，故该对未进入新增已确认家族的原生 LLM 推理。[RCSB 的 4YLF](https://www.rcsb.org/structure/4YLF) · [RCSB 的 4YRY](https://www.rcsb.org/structure/4YRY) · [衍射对账](../../review/native_flavin_siblings_20261121/pair_audit.jsonl) · [逐链独立性](../../review/native_flavin_family_20261121/family_audit.jsonl) · [正式版 CATH 复核](../../review/cath_released_domain_audit_20261121/native_release_checks.json)

直接从 RCSB 提取植物及具名代谢、肌肉调节和电子传递系统的两蛋白沉积结构，在 {assembly['selection']['source_entries']} 个条目中登记了 {assembly['selection']['new_pairs']} 对此前未测的异源复合物。对涉及的 {assembly['selection']['raw_structures']} 个 PDB 逐个展开生物学装配 1，均有主链原子缺失或歧义。新登记原生问答数为 0。[来源与构建体](../../review/native_assembly_partners_20261121/selection.json) · [完整装配逐项核验](../../review/native_assembly_partners_20261121/states.jsonl)

另从 Hamp 与 Rost 的原始补充数据检查相同序列组及相同蛋白组。两组分别有 {published['stratum_rows']:,} 和 {sameprot['stratum_rows']:,} 条作者记录。在从未测试的生物学装配 1 配对中，分别有 {published['registered_pairs']} 对和 {sameprot['registered_pairs']} 对通过本项目的伙伴身份、构建体及初步家族筛查。另检索 RCSB 声明没有未建模残基的 {whole['source_entries']:,} 个条目，新增 {whole['registered_pairs']} 对，两态实际各有部分主链原子占据多个位置。[原始界面论文](https://doi.org/10.1371/journal.pcbi.1002623) · [相同序列组](../../review/native_published_interfaces_20261121/summary.json) · [相同蛋白组](../../review/native_published_sameprot_20261121/summary.json) · [零未建模残基条目](../../review/native_complete_metabolism_20261121/summary.json)

将上述来源的候选合计去重，得到 {observed['pairs']} 对、{observed['structures']} 个结构。两套距离实现确认 {observed['rearranged_pairs']} 对的可见残基中有跨链接触重排，涉及 {len(observed['rearranged_systems'])} 个不同伙伴组合。只有人异柠檬酸脱氢酶 IDH3 的 α／γ 异二聚体 5GRI／5YVT 同时满足相对既有原生面板的双伙伴家族隔离和衍射独立性。共同实测反射 {idh['diffraction']['common_hkl']:,} 个，振幅相关为 {idh['diffraction']['pearson_amplitude']:.3f}。另 4 对的衍射数据不可用或未达到独立性判据。5GRI／5YVT 的 9 道题含 3 道接触形成、3 道保持接触和 3 道保持不接触。例如，跨链第 173、238 位残基的最小 Cα 距离由 13.46 Å 变为 6.92 Å。[5GRI](https://www.rcsb.org/structure/5GRI) · [5YVT](https://www.rcsb.org/structure/5YVT) · [19 个结构逐原子核验](../../review/native_partial_geometry_20261121/observed_atoms.jsonl) · [家族与衍射记录](../../review/native_rearranged_evidence_20261121/pair_evidence.jsonl) · [逐题坐标及距离](../../review/native_partial_geometry_20261121/observed_contact_questions.jsonl)

### IDH3 两条共同解析区段的原生问答

另对上述三个发生真实重排的系统穷举当前含双方 UniProt 登录号的 {siblings['source_entries']} 个 RCSB 条目。{siblings['raw_structures']} 个结构通过来源、实验及伙伴前置条件，只有 {siblings['complete_states']} 个通过完整原生输入要求。{siblings['exact_construct_pairs']} 对精确构建体配对中，两态同时具有可完整编码主链的配对数为 {siblings['fully_observed_pairs']}。[同伙伴全部沉积条目](../../experiments/native_rearranged_siblings_20261121/source_entries.json) · [完整链复算](../../review/native_rearranged_siblings_20261121/summary.json)

另查哺乳动物消化、乳糖合成和食源调节蛋白的 {digestive['entries']} 个结构。在两种蛋白的身份、序列和化学构建体逐一匹配后，新增乳糖合酶复合物的 {digestive['new_pairs']} 对、{digestive['raw_structures']} 个不同沉积结构。在这 {milk['pairs']} 对的全部共同可见 Cα 上，达到 7／9 Å 跨链接触形成或消失判据的为 **{milk['observed_changed']} 对**。六个沉积结构的完整双链主链均有缺失或占有率歧义。[全体来源与排除原因](../../review/native_digestive_partners_20261122/entry_audit.jsonl) · [逐对接触几何复算](../../review/native_digestive_observed_20261122/pair_geometry.jsonl) · [逐原子复核](../../review/native_digestive_observed_20261122/observed_atoms.jsonl)

进一步核验着丝粒蛋白、钙调节、消化或糖代谢范围内 {len(cellular['systems'])} 个重复双伙伴组合的 {cellular['shared_entries']} 个公开条目。与既有配对去重后再登记 {cellular['new_exact_construct_pairs']} 对；所涉 {cellular['raw_structures']} 个结构均有主链原子缺失或歧义。[补充的完整装配核查](../../review/native_cellular_partners_20261122/summary.json)

两态的完整链长分别为 339 和 354 个残基。按预先登记的规则，为每条链选择两态都具有唯一、全占有率 N／Cα／C／O 的最长连续区段，得到第 81–318 位和第 15–347 位。两态各保留 571/693 个残基和原始两链相对位姿。9/9 道题的查询位置都保留，已逐一映射到原编号。官方 EvoLlama 的 ProteinMPNN、ESM2、融合层和语言模型用于这项区段条件。两份沉积结构均有残基缺乏完整实测主链，因此无法进行所有位置均有实测坐标的对照。[原编号映射](../../review/native_idh_core_qa_20261121/residue_mapping.json) · [冻结协议及权重校验](../../experiments/native_idh_core_qa_20261121/protocol.json)

{core_result}

{choice_result}

### IDH3 完整双链序列与共同实测坐标的原生问答

{masked_text}

### 具有不同实验晶型的四链甘氨酸脱羧酶

另查氨基酸代谢来源的 70 个条目，再按 7 组明确的营养代谢伙伴检索。后者有 25 个共现条目，其中 19 个符合衍射初筛，15 个含来源和功能均匹配的两种伙伴。4 对同构建体结构以前只查过整链主链完整性。追溯该来源后，对 17 个已登记的代谢伙伴组合逐一检查两态共同可见的坐标，覆盖 {met['pairs']} 对、{met['structures']} 个结构。两套距离计算确认 {met['observed_changed']} 对有跨链接触重排，共 {met['questions']} 道几何题。4 对归属两个系统，按旧的同指标反射重合判据均未通过。支链酮酸脱氢酶的两对同晶型结构仍保留在衍射判据未定组。[来源和逐条筛查](../../review/native_nutrient_accessions_20261122/entry_audit.jsonl) · [坐标复算](../../review/native_metabolic_common_20261122/pair_geometry.jsonl) · [原衍射判据记录](../../review/native_metabolic_evidence_20261122/pair_evidence.jsonl)

甘氨酸脱羧酶的补充证据来自原作者的晶体实验。1WYT 是未结合辅因子的晶型 I，空间群 P 3₂ 2 1，2002-03-05 采集；1WYU 是结合辅因子的晶型 II，空间群 P 2₁ 2₁ 2₁，2004-06-12 采集。两套原始沉积有不同的结构因子、晶胞和采集记录。两态蛋白化学序列逐位相同，生物学装配均为 α₂β₂，两个伙伴之间没有共价桥。两条伙伴链都通过相对既有原生面板及 IDH3 的序列、Pfam 和 CATH 隔离。1WYV 共用同一个未结合态及家族，作为同系统复核。配体和晶格条件同时变化，几何问答只能支持所列晶体结构之间的差异。[原作者论文](https://link.springer.com/article/10.1038/sj.emboj.7600632) · [1WYT](https://www.rcsb.org/structure/1WYT) · [1WYU](https://www.rcsb.org/structure/1WYU) · [化学、晶型及家族核验](../../review/native_glycine_assembly_20261122/provenance.json)

原生模型输入保留四条链、每态 {gly_packet['positions']:,} 个序列位置和相对位姿。两态四个拷贝按伙伴分别取共同完整主链，共 {gly_packet['common']:,} 个位置同时有坐标，8 个位置使用相同缺失掩码。9 道问题中，接触形成、保持接触、保持无接触各 3 道，全部查询位置均有完整结构证据。每道取两种伙伴所有拷贝间的最小 Cα 距离。例如两类伙伴的 315 与 171 位残基由 12.08 Å 变为 5.85 Å。全词表贪心、限定五类读出与自由 JSON 分别报告。[坐标覆盖](../../review/native_glycine_assembly_20261122/coordinate_support.json) · [逐题几何验证](../../review/native_glycine_assembly_20261122/geometry_validation.json) · [推理与评分协议](../../experiments/native_glycine_assembly_20261122/protocol.json)

{gly_result}

进一步逐残基核查发现，甘氨酸脱羧酶主比较的 9 道题在两态的全部副本都具备查询残基的全部侧链重原子。结合态辅因子 PLP 连在 β 链第 266 位赖氨酸上。所有查询残基重原子到该修饰残基的最近距离为 {gly_chem['closest_to_covalently_modified_residue']:.2f} Å。9 题均未直接查询被修饰位置。[36 道题的化学核验与实测距离](../../review/native_metabolic_common_20261122/query_chemistry.jsonl)

### 同晶型异束线的支链酮酸脱氢酶补充问答

1UMC／1UMD 的蛋白构建体和 α₂β₂ 化学计量相同，两个伙伴均与既有原生问答、IDH3 和甘氨酸脱羧酶通过序列及结构域隔离。这个体系以前已有几何筛查。本次选择两条记录中采集日期、同步辐射束线和波长都不同的比较。两次采集相隔 {bran_proof['days_between']} 天，分别使用 BL44B2 的 1.0000 Å 和 BL45XU 的 1.0718 Å。两份结构因子中有 {bran_proof['common_positive_measured_amplitudes_with_sigma']:,} 个共同的正振幅及其不确定度，分十个分辨率区间独立校正尺度后，有 {sum(s['above_five_sigma'] for s in bran_proof['normalized_shells']):,} 个差值超过合并测量不确定度的五倍。两结构的空间群相同，原晶胞变化判据仍为未定。沉积记录证实两套独立采集，单独生长的晶体个数未获证实。[原作者论文](https://pubmed.ncbi.nlm.nih.gov/15033367/) · [1UMC 的实验记录](https://www.rcsb.org/experimental/1UMC) · [1UMD 的实验记录](https://www.rcsb.org/experimental/1UMD) · [两套衍射及家族核验](../../review/native_branched_acid_20261122/provenance.json)

原生模型每态保留四链的 {bran_packet['positions']:,} 个氨基酸位置，其中 {bran_packet['common']:,} 个位置在两态都有完整主链，14 个位置使用相同掩码。9 道题含 3 道接触消失、3 道保持接触、3 道保持无接触。所有查询残基的侧链重原子均在两态实测，两个状态都没有蛋白链的共价修饰记录。[坐标覆盖](../../review/native_branched_acid_20261122/coordinate_support.json) · [冻结推理协议](../../experiments/native_branched_acid_20261122/protocol.json)

{bran_text}

### 全长原生模型在同题对照中是否响应结构变化

作为历史参照，血红蛋白 1HHO／1HGC 的两个四链装配每态均有 574/574 个实测主链位置，9 道题的 72 条生成已评分。血红蛋白家族早已进入基准。对本次新纳入的独立重排体系，“每个序列位置的主链都实测”仍是一项尚缺的额外对照。[历史血红蛋白的逐链原子覆盖](../../review/native_multichain_20261115/evolllama/input_audit.json) · [72 条原生问答的运行核验](../../review/experiments_20261115/audit_complete/run_audit.json)

每个系统固定同样的 9 道题，每题使用两套选项顺序。下表使用限定五类的读出。原生、交换和纯序列三条件的氨基酸序列完全相同。纯序列条件的正确答案为“证据不足”，给定实测距离条件与原生输入共享几何真值。最后两列只统计要求方向反转的 3 道变化题，每题有两个顺序。[逐题逐选项配对](../../review/guide_reaudit_20261121/full_native_matched_controls.jsonl) · [按体系计数与源文件指纹](../../review/guide_reaudit_20261121/full_native_matched_summary.json)

| 体系 | 原生分类正确 | 序列正确拒答 | 给定距离分类正确 | 仅原生正确／仅给距离正确 | 交换前后仍选同类 | 交换前后两个方向均正确 |
|---|---:|---:|---:|---:|---:|---:|
{native_controls_table}

## 可选的分子动力学压力测试

先导组的 7 条不同蛋白链各含 3 条独立模拟，共 21 条轨迹。每条轨迹在预先固定的 5 个时间位置取 4 个间隔。两种距离算法核验了固定程序答对的 217/217 题，其中获得接触 25 题、失去接触 24 题、保持接触和保持不接触各 84 题。7/7 的模拟序列与实验记录一致，均未检出与 E6 训练或验证的重合。6 个有完整的 CATH 和 ECOD 注释，6L34 缺 CATH 注释。该批 LLM 回答数为 0。[ATLAS 原始论文](https://doi.org/10.1093/nar/gkad1084) · [逐轨迹复算](../../review/atlas_stress_20261121/replicates.jsonl) · [217 道题及固定程序答案](../../review/atlas_stress_20261121/questions_and_fixed_answers.jsonl) · [先导组的实际训练隔离核验](../../review/guide_additional_families_20261121/summary.json)

讲解第 11.2 节将可选扩展定为 50–100 个蛋白。另从官方目录 1,938 条来源记录中预先选定 50 个不同 UniProt 蛋白。50 个蛋白均有 CATH 和 ECOD 注释，45 个有 Pfam 注释，按冻结的分类和 MMseqs2 阈值得到 50 个不同保守组。每个蛋白使用 3 条独立轨迹，每条取预先指定的一对帧。两种距离算法复核了 **{md['proteins']} 个蛋白、{md['trajectories']} 条轨迹、{md['questions']} 道接触题**。获得、失去、保持接触、保持不接触分别为 {md['by_truth']['gained']}、{md['by_truth']['lost']}、{md['by_truth']['retained']}、{md['by_truth']['absent']} 道。[冻结选样](../../experiments/atlas_family_panel_20261121/protocol.json) · [同源与结构域核查](../../review/atlas_family_panel_20261121/group_audit.json) · {md_link}

从这 50 个蛋白中各按冻结哈希选一题。每题的残基位置、序列、选项顺序都相同。Qwen3.5-9B 作业 {sim['job']} 已取回并评分 150/150 条。自由贪心回答中，直接给两态的两个 Cα 坐标答对 **{sim_scores['coordinates']['free_correct']}/50**，给定两态距离答对 **{sim_scores['distances']['free_correct']}/50**，仅有序列时正确拒答 **{sim_scores['sequence']['free_correct']}/50**。给定距离的配对提升为 **{gap['mean']*100:.0f} 个百分点**（50 个保守组同步重采样 5,000 次，95% 区间 {gap['CI95'][0]*100:.0f} 至 {gap['CI95'][1]*100:.0f} 个百分点）。{sim_stats['both_correct']} 题两种输入都答对，{sim_stats['distances_only']} 题仅给距离答对，{sim_stats['coordinates_only']} 题仅给坐标答对。这项诊断针对模拟轨迹中指定残基的接触变化。[盲化协议](../../experiments/atlas_contact_qa_20261121/protocol.json) · [全部实际回答及评分](../../{sim['rows']}) · [逐组配对区间](../../review/atlas_contact_qa_20261121/paired_group_results.json)

该作业使用算力中心 CPU，累计输入 {sim['input_tokens']:,} 个 token，输出 {sim['output_tokens']:,} 个 token，逐题推理合计 {sim['elapsed_seconds']:.1f} 秒。Slurm 记录墙钟耗时 15 分 05 秒，32 个分配核心合计 8.04 核小时，GPU 用量为 0。模型在算力中心本地运行。中心最终结算金额未核实。[计算回执](../../review/atlas_contact_qa_20261121/slurm_completed_20578535.jpg) · [原始模型归档](../../{sim['archive']})

## 八周工作与尚缺结果

| 周次 | 已完成的工作 | 待补或适用范围 |
|---|---|---|
| 1 | 127 对候选中排除 97 对。留下的 30 对先导覆盖 30 条不同序列、30 个保守组，共 327 题，已达到先导规模。 | [先导清单](../../data_manifest/pilot_manifest.jsonl) · [分组审计](../../splits/pilot_family_v1/summary.json)。 |
| 2 | 接触、入口距离、口袋和界面标签独立复算；本轮再核验候选原子和网格。 | 科学复核采用用户授权的 AI 审查与独立计算，人工专家签署为 0。 |
| 3 | 接入通用、专用与原生模型，审计匹配序列、交换、刚体变换、重编号、匿名化和证据缺失。 | 原生自由生成的格式和有效几何证据仍然薄弱。 |
| 4 | 接触冻结主集 223 对／132 个保守组，开发池 100 对／1,024 题／21 组，划分、模板、真值和哈希已冻结。 | 保守组用于隔离和统计，主集未逐一确证 132 个生物学家族。全项目新严格阳性家族的盲测清单仍为空。 |
| 5 | 主接触、298 条组合问答及连续口袋的直接、固定及自主工具实验已评分；新增天然门控 1 道独立题的 23 条模型输出已评分。 | 新严格口袋盲测尚无推理分母。 |
| 6 | 表示探针、重建与学习曲线、42 个原生位置对照、208 个既有五选一读出已核对。IDH3 共同连续区段已评分 {core_n}/99 条自由回答、{choice_n}/72 条五选一，双链全长已评分 {masked_n}/171。四链全长的甘氨酸脱羧酶已评分 {gly_n}/126 条，同晶型异束线的支链酮酸脱氢酶补充组已评分 {bran_n}/126 条。 | 原共有反射判据通过 1 个系统，不同晶型的原作者实验另证实 1 个。同晶型补充组的独立晶体数待证。两态全主链实测已有历史血红蛋白对照，新增独立重排体系的这项对照仍缺。 |
| 7 | E6 四组各三种子实训，完成逐题变换前后联合正确性及变化、稳定分层，三既有家族迁移已评分 {len(rows)}/336。 | 新严格阳性家族迁移的准确率、增益及区间均不可估。 |
| 8 | [论文草稿](../eight_week_completion_20261110/MANUSCRIPT.md)、[数据卡](../eight_week_completion_20261110/DATA_CARD.md)、[复现说明](../eight_week_completion_20261110/REPRODUCE.md)及本轮原始归档、冻结协议、逐题评分和审计表均已保留。 | 本版更新内部实验记录。 |

### 仍需补齐的科学证据

- **严格阳性口袋的新家族盲测。** 本轮新增 {strict['added_unordered_pairs']} 对实际检查的结构，达到全部冻结准入条件的新家族为 0。新家族上的模型准确率、训练增益与置信区间因此均无法估计。[候选、排除原因与网格复算](../../review/guide_reaudit_20261121/strict_screen_summary.json)
- **功能门控的跨家族重复。** 本批 23 次回答覆盖同一对 α-生育酚转运蛋白结构。跨蛋白的入口距离题已有实测，具有独立功能证据的门控仍需更多家族。[功能门控几何真值](../../review/tocopherol_gate_20261121/geometry.jsonl)
- **新增重排体系的全主链实测对照。** 三个新增体系均保留全长序列，查询残基在两态有坐标，仍有部分非查询位置需要缺失掩码。支链酮酸脱氢酶的两次衍射采集可核实，是否使用两枚独立晶体仍待证。[三体系的同题原生读出](../../review/guide_reaudit_20261121/full_native_matched_summary.json) · [支链酮酸脱氢酶的衍射来源](../../review/native_branched_acid_20261122/provenance.json)
{reproduce}
'''
    DOC.write_text(report,encoding='utf-8')
    for target in re.findall(r'\]\(([^)]+)\)',report):
        if not target.startswith('https://'):assert (DOC.parent/target).is_file(),target
    dump(OUT/'status.json',dict(original_plan_sha256=sha256(PLAN),attached_guide_sha256=sha256(GUIDE),
        report=DOC.relative_to(ROOT).as_posix(),report_sha256=sha256(DOC),historical_archive_sha256=base['archive_sha256'],
        as_of_cluster_local=when,strict_summary_sha256=sha256(OUT/'strict_screen_summary.json'),
        new_strict_positive_families=0,new_family_model_accuracy=None,new_family_transfer_effect=None,new_family_transfer_interval=None,
        strict_evaluated_PDB_pairs=strict['cumulative_unordered_pairs'],strict_new_ligand_sites=strict['sites'],existing_strict_families=3,
        functional_gate_question_count=lid['primary_questions'],functional_gate_delta_A=lid_primary['delta_Angstrom'],
        functional_gate_model_outputs=lid_result['responses'] if lid_result else 0,
        functional_gate_coordinates_sha256=sha256(ROOT/'review/tocopherol_gate_20261121/geometry.jsonl'),
        functional_gate_packet_sha256=load(lid_dir/'packet_receipt.json')['sha256'],
        functional_gate_scores_sha256=lid_result['scored_rows_sha256'] if lid_result else None,
        contact_change_metrics_sha256=sha256(change_dir/'summary.json'),
        contact_frequency_sha256=sha256(frequency_dir/'summary.json'),
        AHoJ_reference_sites=ahoj['metabolic_pool'],AHoJ_full_reference_sites=ahoj['complete_references'],
        extended_AHoJ_references=en_refs['selected_references'],extended_enzyme_site_checks=en_geo['fixed_sites'],
        direct_native_additional_pairs=assembly['selection']['new_pairs'],
        PSCDB_source_pairs=psc['author_pairs'],PSCDB_geometry_sites=0,PocketMiner_author_pairs=miner['author_pairs'],
        lipase_source_deposits=lipases['deposits'],lipase_ECOD_chain_results=dict(lipase_reasons),
        natural_carrier_deposits=carriers['deposits'],natural_carrier_rechecked_sites=carrier_geometry['fixed_sites'],
        cazyme_published_pairs=sugar['physical_source_pairs'],d3pm_archived_chain_pairs=dynamics['author_chain_pairs'],
        d3pm_sites_checked=dynamics_sites['fixed_sites'],d3pm_admitted=dynamics_sites['admitted_strict_sites'],
        public_sugar_sibling_deposits=sugar_siblings['deposits'],strict_unexposed_complex_physical_pairs=held['physical_source_pairs'],
        strict_unexposed_complex_registrations=held['registered_specs'],strict_unexposed_complex_previous_ECOD=held_ecod,
        compatible_solute_source_deposits=osm['deposits'],compatible_solute_selected_pairs=osm['selected_pairs'],
        grid_family_homolog_accessions=len(hom['new_accessions']),grid_family_homolog_sites=hom_out['fixed_sites'],
        metabolic_domain_homolog_accessions=len(other_hom['new_accessions']),metabolic_domain_homolog_sites=other_sites['fixed_sites'],
        homolog_self_reference_instances=self_qc['reference_instances'],homolog_clean_self_references=self_qc['clean_references'],
        shared_ligand_homolog_reference_instances=shared['reference_instances'],shared_ligand_clean_references=shared['clean_references'],
        shared_ligand_verified_grid_settings=shared_grid['parameter_comparisons'],clean_homolog_sibling_deposits=shared_siblings['source_deposits'],
        elife_source_pairs=elife_selection['physical_source_pairs'],moad_published_families=moad_source['source_families'],
        moad_pairs_considered=moad_source['distinct_directions'],moad_qualified_domain_combinations=moad_families['conservative_family_count'],
        moad_site_comparisons=moad_site['fixed_sites'],moad_sibling_site_comparisons=moad_more['fixed_sites'],moad_ortholog_site_comparisons=mh_res['fixed_sites'],
        strict_unique_reference_ligand_instances=strict['unique_deposited_reference_ligand_instances'],
        strict_unique_directed_site_comparisons=strict['unique_directed_site_comparisons'],
        metabolic_interface_geometry_pairs=met['pairs'],metabolic_interface_changed_pairs=met['observed_changed'],
        additional_interface_system_independent_by_published_crystal_forms=cry['system'],four_chain_glycine_responses=gly_n,
        four_chain_glycine_result=gly,
        four_chain_isomorphous_branched_acid_scored=bran_n,four_chain_isomorphous_branched_acid_result=bran,
        independent_collection_distinct_crystal_specimens_unverified=bran_proof['system'],
        new_native_interface_all_heavy_atom_support_sha256=metabolic_chem['rows_sha256'],
        native_sibling_entry_count=siblings['source_entries'],native_sibling_fully_observed_pairs=siblings['fully_observed_pairs'],
        additional_cellular_deposits=cellular['shared_entries'],additional_cellular_pairs=cellular['new_exact_construct_pairs'],
        digestive_source_entries=digestive['entries'],digestive_new_pairs=milk['pairs'],digestive_new_changed_pairs=milk['observed_changed'],
        published_identical_registered=published['registered_pairs'],
        published_same_protein_registered=sameprot['registered_pairs'],observed_rearranged_pairs=observed['rearranged_pairs'],
        new_rearranged_systems_family_and_diffraction=interface['systems_passing_both'],full_native_new_rearrangement_answers=0,
        full_native_new_rearrangement_condition='Every residue in each deposited partner has an experimentally observed unambiguous backbone in both states.',
        full_sequence_rearrangement_scored_responses=masked_n+gly_n+bran_n,
        full_sequence_rearrangement_by_system={
            'IDH3':dict(scored=masked_n,questions=9,observed_backbone=655,sequence_positions=693,independence='shared HKL and unit cell criterion'),
            'glycine_decarboxylase':dict(scored=gly_n,questions=9,observed_backbone=gly_packet['common'],sequence_positions=gly_packet['positions'],
                independence='two crystallization forms independently documented by the original authors'),
            'branched_chain_oxoacid_dehydrogenase':dict(scored=bran_n,questions=9,observed_backbone=bran_packet['common'],sequence_positions=bran_packet['positions'],
                independence='distinct beamline observations in the same crystal form, with separate crystal specimens unverified')},
        historical_hemoglobin_fully_observed_positions_per_state=574,historical_hemoglobin_verified_generations=hb['requests'],
        native_rearrangement_regions_scored=core_n,native_rearrangement_regions_result=core,
        native_rearrangement_choices_scored=choice_n,native_rearrangement_choices_result=choice,
        full_sequences_common_mask_scored=masked_n,full_sequences_common_mask_result=masked,
        full_native_matched_controls_sha256=sha256(OUT/'full_native_matched_summary.json'),
        native_rearrangement_matched_conditions_sha256=sha256(choice_dir/'matched_conditions.jsonl') if choice else None,
        slurm_accounting_sha256=sha256(acct_path) if accounting else None,
        final_slurm_image_sha256=sha256(slurm_image) if slurm_image else None,
        historical_assay_recovery=assay['recovered_positives'],historical_assay_equal_controls=assay['equal_state_controls'],
        historical_assay_checks_sha256=sha256(assay_dir/'summary.json'),
        historical_cross_task_greedy=fixed,historical_cross_task_sampled=sampled,historical_cross_task_complete=remote['complete'],
        requested_62=requested,
        scored_transfer_receipt_sha256=sha256(remote_path),source_response_hash=remote['archive_sha256'],
        E6_transform_pairs=416,E6_paired_distances=832,native_scored_probabilities=208,ATLAS_pilot_fixed_answers=217,
        ATLAS_extension=md,ATLAS_model_responses=sim['responses'],ATLAS_model_job=sim['job'],ATLAS_model_scores_sha256=sha256(sim_dir/'latest_verified.json'),
        ATLAS_paired_stats_sha256=sha256(sim_dir/'paired_group_results.json'),native_new_pairs=native_extra['registered_pairs'],native_calibration_sha256=sha256(OUT/'native_calibration.json'),
        strict_transfer_arms_sha256=sha256(ROOT/'review/strict_transfer_20261121/training_arm_effects.json'),
        contact_release_strata_sha256=sha256(ROOT/'review/contact_release_dates_20261121/summary.json'),
        additional_family_review_sha256=sha256(ROOT/'review/guide_additional_families_20261121/summary.json')))
    print('REPORT',DOC,when,'greedy',fixed,'sampled',sampled,'strict_sites',strict['sites'])


if __name__=='__main__':run()
