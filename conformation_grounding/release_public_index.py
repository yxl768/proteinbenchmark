"""Authoritative public question eligibility and task-stratified split coverage.

Reads frozen public exports without changing historical pending split fields.
No model inference, authorization or human approval is created.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from .io import dump,load,read_jsonl,sha256,stamp,write_jsonl
from .verify_public_split import verify_records

HELDOUT='heldout_candidate_not_authorized'
CHANGED={'gained','lost','increased','decreased'}
STABLE={'absent','retained','stable'}


def unique_index(rows,key):
    result={}
    for row in rows:
        value=row[key]
        if value in result:raise ValueError('Duplicate source table identity: '+key+'='+str(value))
        result[value]=row
    return result


def verify_files(root,files):
    root=Path(root).resolve()
    for name,digest in files.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Unsafe locked input path')
        if sha256(path)!=digest:raise ValueError('Frozen input changed: '+str(path))


def task_member_id(pair,explicit_mapping=None):
    pid=pair['pair_id']
    if explicit_mapping and pid in explicit_mapping:return explicit_mapping[pid]['member_id']
    if '::' in pid:return pid.replace('::',':')
    if pid.startswith('literature_PotF_'):return 'gate_supplement:'+pid.removeprefix('literature_PotF_')
    if pid=='literature_HIV_1HHP_1HSG':return 'interface_supplement:w1_interface_001'
    if pid.startswith(('literature_AdK_','literature_CYP3A4_','literature_MglB_GBP_')):return 'gate_completion:'+pid
    raise ValueError('Unregistered public task identity: '+pid)


def check_identity(member,states,assembly=False):
    expected=Counter((r['pdb'].upper(),r['label_chain']) for r in member['references'])
    actual=[]
    for state in ('A','B'):
        r=states[state]
        if assembly:actual.extend((r['pdb_id'].upper(),c['label_chain']) for c in r['chains'])
        else:actual.append((r['pdb_id'].upper(),r['label_chain']))
    if assembly:
        if set(x[0] for x in expected)!=set(x[0] for x in actual) or not set(expected)<=set(actual):
            raise ValueError('Graph target chain absent from task assembly: '+member['member_id'])
    elif expected!=Counter(actual):raise ValueError('PDB/label-chain pair identity mismatch: '+member['member_id'])


def coverage(rows):
    pairs=defaultdict(list)
    for row in rows:pairs[row['pair_id']].append(row)
    closed={pid for pid,qs in pairs.items() if any(q['changed'] for q in qs) and any(q['stable'] for q in qs)}
    ids={q['member_id'] for q in rows}
    return {'pairs':len(pairs),'questions':len(rows),'graph_members':len(ids),
        'exact_sequences':len({s for q in rows for s in q['sequence_group_ids']}),
        'dependency_groups':len({q['dependency_group_id'] for q in rows}),
        'homology_components':len({q['homology_component_id'] for q in rows}),
        'changed_questions':sum(q['changed'] for q in rows),'stable_questions':sum(q['stable'] for q in rows),
        'changed_and_stable_pairs':len(closed),'changed_and_stable_questions':sum(len(pairs[p]) for p in closed),
        'changed_and_stable_exact_sequences':len({s for p in closed for q in pairs[p] for s in q['sequence_group_ids']}),
        'changed_and_stable_dependency_groups':len({q['dependency_group_id'] for p in closed for q in pairs[p]}),
        'changed_and_stable_homology_components':len({q['homology_component_id'] for p in closed for q in pairs[p]}),
        'stable_only_pairs':sum(all(q['stable'] for q in qs) for qs in pairs.values()),
        'changed_only_pairs':sum(all(q['changed'] for q in qs) for qs in pairs.values())}


def build(contact,tasks,graph,output):
    contact,tasks,graph,output=[Path(x).resolve() for x in (contact,tasks,graph,output)]
    if (contact/'contact/manifest.jsonl').exists():contact=contact/'contact'
    if output.exists() and any(output.iterdir()):raise ValueError('Use a new index directory')
    verify_files(contact,load(contact/'export.lock.json')['files'])
    verify_files(tasks,load(tasks/'manifest.sha256.json'))
    verify_files(graph,load(graph/'public_split.lock.json')['files'])
    graph_members=read_jsonl(graph/'members.jsonl');members=unique_index(graph_members,'member_id')
    explicit_mapping=unique_index(read_jsonl(graph/'assembly_member_mapping.jsonl'),'public_pair_id')
    for pid,evidence in explicit_mapping.items():
        member=members[evidence['member_id']]
        if (member['member_kind']!='assembly_interface_derivative' or
            member['parent_member_id']!=evidence['parent_member_id'] or
            member['parent_member_id']!=pid.replace('::',':') or
            member['references']!=evidence['references'] or
            member['identity_audit_status']!=evidence['status']):raise ValueError('Explicit assembly identity mapping mismatch')
    verify_records(graph_members+read_jsonl(graph/'external_constraints.jsonl'),read_jsonl(graph/'edges.jsonl'),read_jsonl(graph/'version_constraints.jsonl'))
    rows=[];pair_links=[];contact_pairs=unique_index(read_jsonl(contact/'manifest.jsonl'),'pair_id')
    task_pairs=unique_index(read_jsonl(tasks/'pairs.jsonl'),'pair_id')
    def add(question,pair,member,task,tier,label):
        if label not in CHANGED|STABLE:raise ValueError('Unknown label semantics: '+str(label))
        if member['recommended_partition']=='pending_joint_split':raise ValueError('Joint graph not final')
        row={'question_id':question['question_id'],'pair_id':pair['pair_id'],'member_id':member['member_id'],
            'task':task,'tier':tier,'label':label,'changed':label in CHANGED,'stable':label in STABLE,
            'quality_qualified':True,'recommended_partition':member['recommended_partition'],
            'main_heldout_eligible':member['recommended_partition']==HELDOUT,
            'sequence_group_ids':member['sequence_group_ids'],
            'dependency_group_id':member['dependency_group_id'],'homology_component_id':member['homology_component_id'],
            'historical_split':member['historical_split'],'partition_exposed':member['partition_exposed'],
            'evaluator_only_truth':True,'model_scoring_added_by_index':False,
            'historical_model_exposure_kinds':member.get('model_exposure_kinds',[]),
            'formal_test_authorized':False,'human_approved':False}
        if row['main_heldout_eligible'] and row['partition_exposed']:raise ValueError('Exposed heldout question')
        rows.append(row)
    for pair in contact_pairs.values():
        if pair['member_id'] not in members:raise ValueError('Contact pair excluded from public graph: '+pair['pair_id'])
        member=members[pair['member_id']];check_identity(member,pair['raw_states'])
        if member['sequence_group_ids']!=[pair['sequence_group_id']]:raise ValueError('Contact sequence identity mismatch')
        if member['source']!=pair['source']:raise ValueError('Contact source provenance mismatch')
        if pair.get('recommended_partition')!=member['recommended_partition']:
            raise ValueError('Contact export is not joined to this final graph')
        pair_links.append({'public_pair_id':pair['pair_id'],'member_id':member['member_id'],'source':'contact',
            'PDB_label_chain_match_verified':True,'recommended_partition':member['recommended_partition']})
    contact_label_counts=Counter()
    for q in read_jsonl(contact/'labels.jsonl'):
        if not q['quality_qualified'] or q['quarantine_reasons']:raise ValueError('Contact quality quarantine entered qualified table')
        pair=contact_pairs[q['pair_id']];member=members[pair['member_id']]
        add(q,pair,member,'contact','intrachain_CA_contact',q['change']);contact_label_counts[pair['pair_id']]+=1
    for pair in contact_pairs.values():
        if contact_label_counts[pair['pair_id']]!=pair['questions']:raise ValueError('Contact label count mismatch')
    task_owners={}
    for pair in task_pairs.values():
        mid=task_member_id(pair,explicit_mapping)
        if mid not in members:raise ValueError('Task pair excluded from public graph: '+pair['pair_id'])
        member=members[mid];check_identity(member,pair['states'],assembly=True);task_owners[pair['pair_id']]=member
        pair_links.append({'public_pair_id':pair['pair_id'],'member_id':mid,'source':'tasks',
            'PDB_label_chain_match_verified':True,'recommended_partition':member['recommended_partition']})
    for q in read_jsonl(tasks/'questions.jsonl'):
        pair=task_pairs[q['pair_id']];member=task_owners[q['pair_id']]
        add(q,pair,member,q['task'],q['tier'],q['label'])
    if len({r['question_id'] for r in rows})!=len(rows):raise ValueError('Public question ID collision')
    by_pair_task=defaultdict(list)
    for r in rows:by_pair_task[(r['pair_id'],r['task'])].append(r)
    for qs in by_pair_task.values():
        closed=any(q['changed'] for q in qs) and any(q['stable'] for q in qs)
        for q in qs:
            q['pair_has_changed_and_stable_in_task']=closed
            q['main_closed_loop_eligible']=q['main_heldout_eligible'] and closed
    for pair in contact_pairs.values():
        if by_pair_task[(pair['pair_id'],'contact')][0]['pair_has_changed_and_stable_in_task']!=pair['has_changed_and_stable']:
            raise ValueError('Contact closed-loop flag mismatch')
    strata=[]
    for task in sorted({q['task'] for q in rows}):
        task_rows=[q for q in rows if q['task']==task]
        for tier in ['ALL_TIERS']+sorted({q['tier'] for q in task_rows}):
            selected=[q for q in task_rows if tier=='ALL_TIERS' or q['tier']==tier]
            for partition in ['ALL_PARTITIONS']+sorted({q['recommended_partition'] for q in selected}):
                selected_partition=[q for q in selected if partition=='ALL_PARTITIONS' or q['recommended_partition']==partition]
                strata.append({'task':task,'tier':tier,'partition':partition,**coverage(selected_partition)})
    public_contact=coverage([q for q in rows if q['task']=='contact'])
    heldout_contact=coverage([q for q in rows if q['task']=='contact' and q['main_heldout_eligible']])
    targets={name:{'changed_and_stable_pairs':s['changed_and_stable_pairs'],
        'changed_and_stable_exact_sequences':s['changed_and_stable_exact_sequences'],
        'at_least_200_pairs':s['changed_and_stable_pairs']>=200,'at_least_100_exact_sequences':s['changed_and_stable_exact_sequences']>=100,
        'both_targets_met':s['changed_and_stable_pairs']>=200 and s['changed_and_stable_exact_sequences']>=100}
        for name,s in [('all_public_quality_contact',public_contact),('unexposed_heldout_contact',heldout_contact)]}
    report={'created_at_utc':stamp(),'source_files_modified':False,'index_authoritative_for_final_partition':True,
        'qualified_public_questions':len(rows),'strata':strata,'public_contact':public_contact,'unexposed_heldout_contact':heldout_contact,
        'engineering_targets':{'minimum_pairs':200,'minimum_exact_sequences':100,'evaluated_scopes':targets,
            'interpretation':'Engineering coverage targets, not power analysis. Exact sequence groups are not independent protein families; use homology/dependency groups for inference.'},
        'quarantine':{'contact_question_quality_rejections':len(read_jsonl(contact/'quarantined_labels.jsonl')),
            'distance_definition_rejections':len(read_jsonl(tasks/'distance_quarantine.jsonl')),
            'pocket_protocol_rejections':len(read_jsonl(tasks/'pocket_quarantine.jsonl')),'pocket_opening_qualified_labels':0,
            'quality_qualified_but_split_quarantined_questions':sum(q['recommended_partition'].startswith('quarantine_') for q in rows)},
        'definitions':{'main_heldout_eligible':'quality qualified and joint partition heldout_candidate_not_authorized; not permission to score',
            'main_closed_loop_eligible':'main_heldout_eligible plus changed and stable questions for the pair within its task',
            'counts':'Tier rows recompute closed-loop counts within tier; ALL_TIERS recomputes across tiers of that task. Do not sum tier pair/component counts.',
            'independence':'Conformation pairs, exact sequences, dependency groups and conservative homology components are distinct denominators.'},
        'model_calls':0,'human_signatures':0,'formal_test_authorized':False}
    output.mkdir(parents=True,exist_ok=True)
    write_jsonl(output/'evaluation_index.jsonl',rows);write_jsonl(output/'pair_member_mapping.jsonl',pair_links)
    dump(output/'coverage.json',report)
    dump(output/'source_fingerprints.json',{'contact_export_lock':sha256(contact/'export.lock.json'),
        'tasks_manifest':sha256(tasks/'manifest.sha256.json'),'public_split_lock':sha256(graph/'public_split.lock.json')})
    dump(output/'index.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{f.name:sha256(f) for f in sorted(output.iterdir()) if f.is_file()}})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--contact',type=Path,required=True);p.add_argument('--tasks',type=Path,required=True)
    p.add_argument('--graph',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=build(a.contact,a.tasks,a.graph,a.output)
    print({'questions':result['qualified_public_questions'],'contact':result['public_contact'],
        'unexposed_heldout_contact':result['unexposed_heldout_contact'],'output':str(a.output)})
