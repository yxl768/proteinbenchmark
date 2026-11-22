"""Reconcile frozen development data, strict discovery and completed native calibration."""
from collections import Counter,defaultdict
import json
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze

OUT=ROOT/'review/completion_20261119'
DEV=ROOT/'review/development_anchor_extension_20261119'
NATIVE=ROOT/'review/native_positive_calibration_20261119'
SCREEN_NAMES=['strict_broad_taxa_20261119','strict_broad_remaining_20261119','strict_independent_siblings_20261119']


def verify_locks():
    totals={}
    for p in [ROOT/'review/development_extension_20261118/admission.lock.json',ROOT/'review/development_remaining_admission_20261118/admission.lock.json',DEV/'admission.lock.json']:
        files=load(p)['files']
        for name,h in files.items():assert sha256(ROOT/name)==h,name
        totals[p.relative_to(ROOT).as_posix()]=len(files)
    return totals


def development_index():
    target=ROOT/'datasets/development100_20261119'
    index=[];questions=[];sources={}
    members={r['dataset_root']+'::'+r['pair_id']:r for r in read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl')}
    e6path=ROOT/'experiments/e6_adapter_20261111/development.jsonl'
    e6=read_jsonl(e6path);by_pair=defaultdict(list)
    for r in e6:by_pair[r['pair_id']].append(r)
    anchors={r['anchor']:r for r in load(ROOT/'experiments/development_anchor_extension_20261119/anchors.json')}
    source_manifest={};raw_questions={}
    def add(ds,pid,group,qq,anchor=None,previously_exposed=False):
        d=ROOT/ds;mfile=d/'data_manifest/pilot_manifest.jsonl';sources[mfile.relative_to(ROOT).as_posix()]=sha256(mfile)
        if ds not in source_manifest:source_manifest[ds]={r['pair_id']:r for r in read_jsonl(mfile)}
        m=source_manifest[ds][pid];globalid=ds+'::'+pid
        normalized=d/'structures/normalized'/(pid+'.json');assert sha256(normalized)==m['normalized_sha256']
        seq=m.get('sequence') or load(normalized)['sequence']
        raw={s:dict(path=(d/m['raw_'+s]).relative_to(ROOT).as_posix(),sha256=m['raw_sha256_'+s]) for s in 'AB'}
        for f in raw.values():assert sha256(ROOT/f['path'])==f['sha256']
        qids=[]
        for q in qq:
            local_qid=q['question_id'].split('::')[-1];qid=ds+'::'+local_qid
            positions=q.get('query_residues') or q.get('residues')
            assert len(positions)==2
            questions.append(dict(question_id=qid,pair_id=globalid,group=group,split='development_only',task='ca_contact_change',
                query_chain='chain_1',query_residues=positions,atom='CA',cutoff_angstrom=8.,sequence=seq,
                normalized_structure=normalized.relative_to(ROOT).as_posix(),normalized_sha256=sha256(normalized),
                historical_internal_role=q.get('historical_internal_role'),source_question_id=q['question_id']))
            qids.append(qid)
        index.append(dict(pair_id=globalid,dataset_root=ds,source_pair_id=pid,group=group,split='development_only',source_group=m['source_group'],
            sequence_sha256=__import__('hashlib').sha256(seq.encode()).hexdigest(),raw=raw,normalized=normalized.relative_to(ROOT).as_posix(),
            normalized_sha256=sha256(normalized),questions=len(qq),question_ids=qids,development_anchor=anchor,
            historical_model_exposure=previously_exposed,new_training_updates=0))
    for key,rr in sorted(by_pair.items()):
        ds,pid=key.split('::');group=members[key]['homology_component_id']
        assert members[key]['recommended_partition']=='development'
        qfile=ROOT/ds/'labels_private/pilot_labels.jsonl';sources[qfile.relative_to(ROOT).as_posix()]=sha256(qfile)
        if ds not in raw_questions:raw_questions[ds]={q['question_id']:q for q in read_jsonl(qfile)}
        qq=[dict(raw_questions[ds][r['question_id'].split('::')[-1]],historical_internal_role=r['split']) for r in rr]
        add(ds,pid,group,qq,previously_exposed=True)
    for name,qpath,spath in [
        ('development_extension_20261118','datasets/development_extension_20261118/questions/development_questions_20261118.jsonl','datasets/development_extension_20261118/splits/development_admission_20261118.jsonl'),
        ('development_remaining_20261118','review/development_remaining_admission_20261118/development_questions.jsonl','review/development_remaining_admission_20261118/development_admission.jsonl'),
        ('development_anchor_extension_20261119','review/development_anchor_extension_20261119/development_questions.jsonl','review/development_anchor_extension_20261119/development_admission.jsonl')]:
        ds='datasets/'+name;qq=read_jsonl(ROOT/qpath)
        for r in read_jsonl(ROOT/spath):
            add(ds,r['pair_id'],r['group'],[q for q in qq if q['pair_id']==r['pair_id']],anchor=r.get('development_anchor'))
        sources[qpath]=sha256(ROOT/qpath);sources[spath]=sha256(ROOT/spath)
    assert len(index)==len({r['pair_id'] for r in index})==100
    assert len(questions)==len({q['question_id'] for q in questions})==1024
    assert len({r['group'] for r in index})==21
    physical={tuple(sorted((ROOT/v['path']).stem.upper() for v in r['raw'].values())) for r in index}
    assert len(physical)==100
    write_jsonl(target/'members.jsonl',index);write_jsonl(target/'questions.jsonl',questions)
    sources[e6path.relative_to(ROOT).as_posix()]=sha256(e6path)
    freeze(target/'dataset.lock.json',dict(files={'members.jsonl':sha256(target/'members.jsonl'),'questions.jsonl':sha256(target/'questions.jsonl')},
        sources=sources,pairs=100,questions=1024,conservative_groups=21,development_only=True,no_new_training=True,original_test_changed=False))
    frozen=load(ROOT/'experiments/development_anchor_extension_20261119/candidates.json')
    audited=read_jsonl(ROOT/'datasets/development_anchor_extension_20261119/data_manifest/audit.jsonl')
    last=next(i for i,r in enumerate(frozen) if r['candidate_id']==audited[-1]['candidate_id'])
    counts=dict(frozen_candidates=len(frozen),audited=len(audited),accepted=37,
        rejected=len(audited)-37,skipped_before_global_cap_due_to_per_anchor_cap=last+1-len(audited),not_reached_after_global_target_cap=len(frozen)-last-1)
    assert sum(counts[k] for k in ['audited','skipped_before_global_cap_due_to_per_anchor_cap','not_reached_after_global_target_cap'])==len(frozen)
    dump(OUT/'development_curation_queue_reconciliation.json',dict(**counts,
        correction='The earlier frozen admission_summary field unmeasured_after_target_cap=191 combines80per-anchor skips and111specifications not reached after the37pair global cap. Retain the old file; use the explicitly separated counters here. No source data, label, admitted pair or quality criterion changes.'))
    return dict(pairs=100,questions=1024,groups=21,new_pairs=37,new_questions=361,new_families=0,
        source_proteins_with_new_pairs=23,index=(target/'members.jsonl').relative_to(ROOT).as_posix(),
        public_questions=(target/'questions.jsonl').relative_to(ROOT).as_posix(),lock_sha256=sha256(target/'dataset.lock.json'),curation_counts=counts)


def strict_summary():
    previous=load(ROOT/'review/completion_20261118/strict_screen_latest.json');files=dict(previous['source_sha256'])
    for name in SCREEN_NAMES:
        p=ROOT/'review'/name/'geometry_cases.jsonl';files[p.relative_to(ROOT).as_posix()]=sha256(p)
    specs={};rows=[];newrows=[];batches=[]
    for path,h in files.items():
        assert sha256(ROOT/path)==h
        rr=read_jsonl(ROOT/path);rows+=rr
        if any(name in path for name in SCREEN_NAMES):newrows+=rr
        for r in rr:
            c=r['candidate'];key=c['physical_sampling_sha256']
            if key in specs:assert all(specs[key]['candidate'][k]==c[k] for k in ['apo','holo','apo_chain','holo_chain','ligand'])
            specs[key]=r
    for name in SCREEN_NAMES:
        s=load(ROOT/'review'/name/'summary.json');sel=load(ROOT/'review'/name/'selection.json')
        batches.append(dict(name=name,selection=sel,screen=s))
    newkeys={r['candidate']['physical_sampling_sha256'] for r in newrows}
    oldkeys={r['candidate']['physical_sampling_sha256'] for p in previous['source_sha256'] for r in read_jsonl(ROOT/p)}
    pairs={tuple(sorted([r['candidate']['apo'],r['candidate']['holo']])) for r in specs.values()}
    oldunresolved=previous['unresolved_source_PDB']
    if isinstance(oldunresolved,str):oldunresolved=[oldunresolved]
    recovery=load(ROOT/'review/strict_broad_remaining_20261119/technical_recovery/recovered_domain_case.json')
    unresolved=load(ROOT/'review/strict_broad_remaining_20261119/technical_recovery/source_resolution_summary.json')
    assert recovery['recovered'] and recovery['reason']=='prior_benchmark_CATH'
    result=dict(complete_bounded_screens=True,blind_QA_completed=False,batches=batches,
        selected_new_source_specs=sum(b['screen']['selected'] for b in batches),metadata_eligible=sum(b['screen']['metadata_eligible'] for b in batches),
        reached_geometry_records=len(newrows),new_distinct_physical_specs=len(newkeys-oldkeys),overlap_with_previous_geometry=len(newkeys&oldkeys),
        unique_physical_specs_in_defined_cumulative_cohorts=len(specs),unique_unordered_PDB_pairs=len(pairs),
        new_positive_geometry=0,new_final_admitted=0,new_blind_questions=0,new_model_generations=0,
        new_full_grid_measurements=sum(b['screen']['sensitivity_measurements'] for b in batches),
        new_preflight_reasons=dict(Counter(r.get('reason','measured') for r in newrows)),
        domain_transport_recovery=recovery,unresolved_source_PDB=sorted(set(oldunresolved+unresolved['unresolved_source_PDB'])),
        new_unresolved_source_specs=unresolved['affected_specs'],source_files_sha256=files,
        source_accession_scope='293accessions newly selected relative to the76earlier CryptoBank acquisition keys; this is not a claim that all293had never appeared in every historical source inventory. The later71specifications reuse isolated discovery accessions and add no independent-family claim.',
        geometry_protocol_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),thresholds_unchanged=True)
    assert not any(r['classification']!='evidence_insufficient' for r in newrows)
    dump(OUT/'strict_screen_latest.json',result);return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md')=='e337320e36460e75cf049ba05ec9ab85dd10e293063874336241b364787f3e2d'
    assert sha256(ROOT/'docs/md_reaudit_20261114/source_guide_20261116.md')=='911e0c128bbd886ec09168fa1a44109c9e0899b502568d3b4a244bca99223ed4'
    locks=verify_locks();dev=development_index();strict=strict_summary()
    native=load(NATIVE/'scored_summary.json');assert native['complete'] and native['terminal_requests']==native['raw_outputs_redecoded']==24
    assert sha256(NATIVE/'received/nc19_results.zip')==native['archive_sha256']
    for c in ['native_A','native_AB','sequence_pair','text_only']:
        assert len([r for r in read_jsonl(NATIVE/'per_request.jsonl') if r['condition']==c])==6
    rows=read_jsonl(NATIVE/'per_request.jsonl')
    dump(NATIVE/'diagnostics.json',dict(
        synthetic_controls_only=True,geometry_questions_added=0,all_old_native_scores_unchanged=True,
        text_only_literal_JSON_copy=dict(correct=3,n=3),with_sequence_or_native_prefix_literal_copy=dict(correct=0,n=9),
        visible_fact_strict_JSON=dict(correct=0,n=12),generation_at_limit=sum(r['at_token_limit'] for r in rows),
        qualitative_raw_review={'fact_stable_text_only':'Correct stable label and distances appear inside a code fence with preceding explanation; frozen strict score remains failure.',
            'fact_missing_text_only':'Correct insufficient_evidence/null object appears inside a code fence with a preceding line; frozen strict score remains failure.',
            'fact_contact_text_only':'Reports retained/true/true despite4A/12A facts; explanation also contradicts those fields. Both formatting and semantic errors.',
            'encoded_prefix':'Often produces generic protein annotation unrelated to the requested JSON copy. No output extraction, correction or scoring repair is applied.'},
        interpretation='This small diagnostic demonstrates format/instruction-readout limitations under the frozen checkpoint and official input preparation. Prefix length and modality are confounded; it neither proves geometric information loss in the encoder nor uniquely identifies a causal implementation component.'))
    result=dict(date='2026-11-19',all_original_scientific_goals_complete=False,bounded_new_work_complete=True,development=dev,strict_screen=strict,
        native_calibration=native,verified_development_locks=locks,new_training_updates=0,new_accepted_strict_families=0,
        human_expert_signatures=0,original_test_membership_changed=False,original_E6_results_unchanged=True,
        original_eight_week_scope='Progress against the proposed work sequence, not a claim of eight elapsed weeks or completion of every scientific target.')
    dump(OUT/'completion_summary.json',result)
    print(json.dumps(dict(development=dev,strict_distinct_specs=strict['unique_physical_specs_in_defined_cumulative_cohorts'],strict_pairs=strict['unique_unordered_PDB_pairs'],new_strict_questions=0,native_calibration_complete=True,new_native_outputs=24,old_scores_unchanged=True)),flush=True)


if __name__=='__main__':main()
