"""Join frozen coordinate quality with publication partitions, offline and fail-closed."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

BASE = 'review/publication_candidate_20261025'
CONTACT = BASE + '/contact_v2'
SPLITS = BASE + '/splits'
WEEK2 = 'review/week2_20261025'
LOCKS = {
 CONTACT+'/manifest.lock.json':'08842718acb488f0c60530a57c3f36bf7be509d408fdea723c96bdacfc275b8d',
 SPLITS+'/splits.lock.json':'234d71076e12dd22b0bc3e457af388c7a7fe382b3205b30e938a94a1447e02f5',
 WEEK2+'/contact_gate/manifest.lock.json':'49d3be9e26e25c3f08ea5fa0a82ad7bdcfbd5dc2239e9d6c6b8ef32c6d094739',
 WEEK2+'/interface/results.lock.json':'9520aa1c154b2f1699632576788b41698db16c7993dfd8670ea8b07bbff2c3d7',
 WEEK2+'/pocket/results.lock.json':'2bac4960d47196d2543285ee5bc7a5114d8926e4e372953c0913c703a49be188',
}

def unique_index(rows, key):
    result={}
    for row in rows:
        if row[key] in result: raise ValueError('Duplicate '+key+': '+row[key])
        result[row[key]]=row
    return result

def canonical(dataset, local):
    return dataset.replace('\\','/')+':'+local

def validate_dependencies(question, member, dependency):
    if dependency['member_id'] != member['member_id']:
        raise ValueError('Dependency member mismatch: '+question)
    for key in ('recommended_partition','dependency_group_id','homology_component_id'):
        if dependency[key] != member[key]: raise ValueError('Dependency '+key+' mismatch: '+question)
    if member.get('evaluation_authorized') or dependency.get('formal_test_evaluation_authorized'):
        raise ValueError('Unexpected formal authorization')

def quality_tier(qualified, pair_labels):
    if not qualified: return 'quality_quarantine'
    changed=bool(set(pair_labels)&{'gained','lost'})
    stable=bool(set(pair_labels)&{'retained','absent'})
    if changed and stable: return 'paired_core'
    if stable: return 'stable_only_auxiliary'
    if changed: return 'changed_only_auxiliary'
    raise ValueError('Qualified question without valid pair labels')

def join_contacts(questions, pairs, members, dependencies):
    members=unique_index(members,'member_id'); dependencies=unique_index(dependencies,'question_id')
    pair_inputs=unique_index(pairs,'pair_id'); unique_index(questions,'question_id')
    grouped=defaultdict(list)
    for q in questions:
        if q['pair_id'] not in pair_inputs: raise ValueError('Missing pair inventory')
        grouped[q['pair_id']].append(q)
    if set(grouped)!=set(pair_inputs): raise ValueError('Pair without questions')
    result=[]; pair_result=[]
    for source_pid,p in sorted(pair_inputs.items()):
        mid=canonical(p['dataset_root'],p['local_pair_id']); member=members[mid]
        if p['frozen_split']!=member['historical_split']: raise ValueError('Historical role mismatch')
        qs=grouped[source_pid]
        labels=[q['primary_label']['change'] for q in qs if q['quality_qualified']]
        if any(x not in {'gained','lost','retained','absent'} for x in labels): raise ValueError('Unknown contact label')
        if len(qs)!=p['total_questions'] or len(labels)!=p['qualified_questions']: raise ValueError('Pair counts mismatch')
        closure=bool(set(labels)&{'gained','lost'}) and bool(set(labels)&{'retained','absent'})
        if closure!=p['has_qualified_changed_and_stable']: raise ValueError('Pair closure mismatch')
        pair_record=dict(p)
        pair_record.update(source_pair_id=source_pid,member_id=mid, historical_split=member['historical_split'],
            recommended_partition=member['recommended_partition'],partition_reasons=member['partition_reasons'],
            dependency_group_id=member['dependency_group_id'],homology_component_id=member['homology_component_id'],
            quality_tier=quality_tier(bool(labels),labels),formal_test_authorized=False,
            model_exposure=member.get('model_exposure',[]),model_exposure_status=member.get('model_exposure_status'))
        pair_result.append(pair_record)
        for q in qs:
            qid=canonical(q['dataset_root'],q['local_question_id']); dep=dependencies[qid]
            validate_dependencies(qid,member,dep)
            if q['dataset_root']!=p['dataset_root'] or q['local_pair_id']!=p['local_pair_id']:
                raise ValueError('Question identity mismatch')
            if q['quality_qualified'] and (q['quarantine_reasons'] or p['pair_quarantine_reasons']):
                raise ValueError('Qualified question has quarantine reasons')
            if q['sequence_group_id'] not in member['sequence_group_ids']: raise ValueError('Sequence join mismatch')
            tier=quality_tier(q['quality_qualified'],labels)
            partition=member['recommended_partition']
            role=('development_core' if tier=='paired_core' else 'development_auxiliary') if partition=='development' and q['quality_qualified'] else (
                'heldout_candidate_not_authorized' if partition=='heldout_candidate_not_authorized' and q['quality_qualified'] else 'quarantine')
            record=dict(q)
            record.update(question_id=qid, source_question_id=q['question_id'],member_id=mid,
                historical_split=member['historical_split'],recommended_partition=partition,
                partition_reasons=member['partition_reasons'],dependency_group_id=member['dependency_group_id'],
                homology_component_id=member['homology_component_id'],quality_tier=tier,admission_role=role,
                pair_quarantine_reasons=p['pair_quarantine_reasons'],
                pair_restrictions_source=CONTACT+'/pair_inventory.jsonl',
                formal_test_authorized=False,evaluator_only_truth=True)
            result.append(record)
    return sorted(result,key=lambda r:r['question_id']),pair_result

def summarize_contacts(questions, pairs):
    summaries={}
    for role in sorted({r['recommended_partition'] for r in questions}):
        rows=[r for r in questions if r['recommended_partition']==role]
        subset=[r for r in pairs if r['recommended_partition']==role]
        tiers={}
        for tier in sorted({r['quality_tier'] for r in rows}):
            tr=[r for r in rows if r['quality_tier']==tier]
            tiers[tier]={'questions':len(tr),'pairs':len({r['member_id'] for r in tr}),
                'dependency_groups':len({r['dependency_group_id'] for r in tr}),
                'homology_components':len({r['homology_component_id'] for r in tr}),
                'label_counts':dict(Counter(r['primary_label']['change'] for r in tr))}
        summaries[role]={'pairs':len(subset),'questions':len(rows),
            'historical_pair_roles':dict(Counter(r['historical_split'] for r in subset)),
            'tiers':tiers,'formal_test_authorized':False}
    return {'pairs':len(pairs),'questions':len(questions),
        'quality_qualified_questions':sum(r['quality_qualified'] for r in questions),
        'quality_quarantined_questions':sum(not r['quality_qualified'] for r in questions),
        'paired_core_questions':sum(r['quality_tier']=='paired_core' for r in questions),
        'paired_core_pairs':sum(r['quality_tier']=='paired_core' for r in pairs),
        'auxiliary_questions':sum(r['quality_tier'].endswith('_auxiliary') for r in questions),
        'admission_role_counts':dict(Counter(r['admission_role'] for r in questions)),
        'by_recommended_partition':summaries}

def supplemental_track(rows, dependencies, members, task, source, strict=False):
    records=[]
    for row in rows:
        qid=row['question_id']; dep=dependencies[qid]; member=members[dep['member_id']]
        validate_dependencies(qid,member,dep)
        if dep['task']!=task: raise ValueError('Wrong task dependency')
        if strict and dep['source_eligibility_status']!='included_strict': raise ValueError('Non-strict gate')
        records.append({'question_id':qid,'task':task,'member_id':member['member_id'],
            'source':source,'source_status':row.get('status'),
            'historical_split':member['historical_split'],'recommended_partition':member['recommended_partition'],
            'partition_reasons':member['partition_reasons'],
            'dependency_group_id':member['dependency_group_id'],'homology_component_id':member['homology_component_id'],
            'formal_test_authorized':False,'evaluator_only_truth':True})
    unique_index(records,'question_id')
    return sorted(records,key=lambda r:r['question_id'])

def track_summary(records):
    return {'questions':len(records),'structure_pairs':len({r['member_id'] for r in records}),
        'dependency_groups':len({r['dependency_group_id'] for r in records}),
        'homology_components':len({r['homology_component_id'] for r in records}),
        'formal_test_authorized':False}

def verified_inputs():
    result={}
    for rel,expected in LOCKS.items():
        path=ROOT/rel
        if sha256(path)!=expected: raise ValueError('Pinned input lock changed: '+rel)
        result[rel]=expected
        for name,digest in load(path)['files'].items():
            file=path.parent/name
            if not file.resolve().is_relative_to(path.parent.resolve()): raise ValueError('Unsafe lock path')
            if sha256(file)!=digest: raise ValueError('Input mismatch: '+str(file))
            result[file.relative_to(ROOT).as_posix()]=digest
    return result

def build(out):
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise ValueError('Output must be new or empty; frozen outputs cannot be overwritten')
    before=verified_inputs()
    members=read_jsonl(ROOT/SPLITS/'members.jsonl'); deps=read_jsonl(ROOT/SPLITS/'question_dependencies.jsonl')
    questions,pairs=join_contacts(read_jsonl(ROOT/CONTACT/'questions_evaluator_only.jsonl'),
        read_jsonl(ROOT/CONTACT/'pair_inventory.jsonl'),members,deps)
    member_index=unique_index(members,'member_id'); dep_index=unique_index(deps,'question_id')
    gate_source=WEEK2+'/contact_gate/labels_and_independent_evidence.jsonl'
    gates=supplemental_track([r for r in read_jsonl(ROOT/gate_source) if r['task']=='gate'],dep_index,member_index,'gate',gate_source,True)
    interfaces={}
    for metric in ('ca','heavy'):
        source=WEEK2+'/interface/'+metric+'_eligible_labels.jsonl'
        interfaces[metric]=supplemental_track(read_jsonl(ROOT/source),dep_index,member_index,'interface_'+metric,source)
    pocket=[]
    source=WEEK2+'/pocket/measurements.jsonl'
    for row in read_jsonl(ROOT/source):
        qid='pocket:'+row['pair_id']+':'+row['protocol_id']; dep=dep_index[qid]; member=member_index[dep['member_id']]
        validate_dependencies(qid,member,dep)
        if row.get('benchmark_admission',row.get('status'))!='quarantine': raise ValueError('Unexpected pocket approval')
        pocket.append(dict(row,question_id=qid,member_id=member['member_id'],
            dependency_group_id=member['dependency_group_id'],homology_component_id=member['homology_component_id'],
            recommended_partition=member['recommended_partition'],historical_split=member['historical_split'],
            partition_reasons=member['partition_reasons'],strict_pocket_admitted=False,formal_test_authorized=False,source=source))
    if len(questions)!=2540 or len(pairs)!=246 or len(gates)!=7 or len(interfaces['ca'])!=390 or len(interfaces['heavy'])!=160 or len(pocket)!=64:
        raise ValueError('Pinned release counts disagree')
    if before!=verified_inputs(): raise ValueError('Input changed during join')
    summary={'created_at_utc':stamp(),'status':'offline_admission_join_complete','contact':summarize_contacts(questions,pairs),
        'gate':track_summary(gates),'interface_ca':track_summary(interfaces['ca']),
        'interface_heavy':track_summary(interfaces['heavy']),
        'pocket':{'protocols':len(pocket),'candidate_pairs':len({r['member_id'] for r in pocket}),
            'strict_opening_labels':0,'quarantined_protocols':len(pocket)},
        'source_locks_verified':len(LOCKS),'source_files_verified':len(before),
        'formal_test_authorized':False,'no_cross_task_independent_sample_total':True,
        'limitations':['Quality tier and partition eligibility are distinct; a core-quality question may remain partition-quarantined.',
            'Dependency groups are operational correlation blocks, not proof of biological independence.',
            'Core requires both changed and stable quality-qualified questions within the same pair.',
            'Gate and interface tracks reuse structures; do not sum tracks as independent samples.',
            'Truth files are evaluator-only; human approvals and public redistribution rights are not granted.']}
    out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/'contact_questions_evaluator_only.jsonl',questions)
    write_jsonl(out/'contact_pairs.jsonl',pairs)
    for name,rows in [('strict_gate_index',gates),('interface_ca_index',interfaces['ca']),('interface_heavy_index',interfaces['heavy']),('pocket_quarantine',pocket)]:
        write_jsonl(out/(name+'.jsonl'),rows)
    index={role:{tier:[r['question_id'] for r in questions if r['recommended_partition']==role and r['quality_tier']==tier]
        for tier in sorted({r['quality_tier'] for r in questions if r['recommended_partition']==role})}
        for role in sorted({r['recommended_partition'] for r in questions})}
    dump(out/'contact_index.json',{'evaluator_only':True,'formal_test_authorized':False,'question_ids_by_partition_and_quality':index})
    dump(out/'protocol.json',{'scope':'Join final frozen contact_v2 quality and publication splits without recomputing geometry or altering original roles',
        'source_locks':LOCKS,'canonical_question_id':'dataset_root:local_question_id; source audit double-colon IDs retained separately',
        'paired_core':'quality qualified and at least one gained/lost plus one retained/absent qualified question in pair',
        'auxiliary':'stable-only or changed-only qualified pairs retained separately',
        'formal_test_authorized':False,'cross_task_counts':'separate tracks only','network_required':False})
    dump(out/'input_files.sha256.json',before); dump(out/'summary.json',summary)
    dump(out/'admission.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}})
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/BASE/'admission'); args=parser.parse_args()
    import json
    print(json.dumps(build(args.out),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
