"""Cross-task split for source-corrected old data plus new unscored candidates.

Prepare reads only frozen manifests, joins exact source-chain domain metadata,
and computes deterministic sequence edges. Build never runs a learning model.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
from .io import ROOT,dump,fetch,load,read_jsonl,sha256,stamp,write_jsonl
from .publication_splits import connect_members
from .release_domain_reaudit import (OUT as REAUDIT, VERSION, extract_official,hierarchy,reconcile_instance)


def fasta_records(path):
    return {b.splitlines()[0]:''.join(b.splitlines()[1:]) for b in Path(path).read_text().split('>') if b.strip()}


def fetch_instance(ref,out):
    pdb,label,auth=ref;path=out/'instance_cache'/f'{pdb}_{label}.json'
    url=f'https://data.rcsb.org/rest/v1/core/polymer_entity_instance/{pdb}/{label}'
    old=ROOT/f'resources/rcsb_instance_annotations/{pdb}_{label}.json'
    old_meta=old.with_suffix('.json.source.json')
    if not path.exists() and old.exists() and old_meta.exists():
        metadata=load(old_meta)
        if metadata.get('url')==url and metadata.get('sha256')==sha256(old):
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(old,path);shutil.copy2(old_meta,path.with_suffix('.json.source.json'))
    fetch(url,path);body=load(path)
    if body['rcsb_polymer_entity_instance_container_identifiers']['auth_asym_id']!=auth:
        raise ValueError('RCSB/CIF author chain mismatch:'+pdb+':'+label)
    return {'pdb':pdb,'label_chain':label,'status':'retrieved','source_path':path.relative_to(ROOT).as_posix(),
        'source_sha256':sha256(path),'homology_keys':[],
        'annotations':[a for a in body.get('rcsb_polymer_instance_annotation',[]) if a.get('type') in ('CATH','ECOD','SCOP','SCOP2')]}


def identity(references):
    return tuple(sorted((r['pdb'].upper(),r['label_chain']) for r in references))


def verify_lock(lock_path,base):
    lock=load(lock_path)
    for name,digest in lock['files'].items():
        path=(base/name).resolve()
        if not path.is_relative_to(ROOT):raise ValueError('Locked dependency outside workspace')
        if sha256(path)!=digest:raise ValueError('Frozen input checksum mismatch:'+str(path))


def freeze_stage(out,filename,names):
    dump(out/filename,{'created_at_utc':stamp(),
        'files':{name:sha256(out/name) for name in names},
        'code_files':source_code_hashes(),
        'script_sha256':sha256(Path(__file__))})


def source_code_hashes():
    names=('release_joint_split','release_assembly_identity','geometry','publication_splits','release_domain_reaudit','domain_release_audit','family_split','io')
    return {'conformation_grounding/'+name+'.py':sha256(ROOT/'conformation_grounding'/f'{name}.py') for name in names}


def verify_stage(out,filename):
    verify_lock(out/filename,out)
    if load(out/filename)['code_files']!=source_code_hashes():raise ValueError('Stage source code changed; prepare a new version')


def include_final_asset(path):
    # Cygwin scratch directories contain reparse points that Windows cannot
    # stat. Exclude the entire scratch subtree before touching file metadata.
    return 'mmseqs_work' not in path.parts and path.name!='joint.lock.json' and path.is_file()


def gate_owner(refs,old_identity,pair_id,explicit_old_id=None):
    reused=old_identity.get(identity(refs))
    if explicit_old_id is not None and (not reused or reused['member_id']!=explicit_old_id):
        raise ValueError('Derived gate source identity mismatch')
    return (reused['member_id'],True) if reused else ('gate_completion:'+pair_id,False)


def qualifies_alignment(identity_fraction,length,qcov,tcov):
    return ((identity_fraction>=.3 and min(qcov,tcov)>=.8) or
            (identity_fraction>=.4 and length>=80))


def propagate_version_uncertainty(members,conflicts):
    """An unresolved version bridge must not erase indirect exposure paths.

    These are uncertainty constraints, not proven homology edges. Keep the
    same-version components distinct, and quarantine affected test components.
    """
    index={r['member_id']:r for r in members};adjacent=defaultdict(set)
    exposed={r['homology_component_id'] for r in members if r['partition_exposed']}
    for conflict in conflicts:
        groups=sorted({index[mid]['homology_component_id'] for mid in conflict['member_ids']})
        conflict['homology_component_ids']=groups
        for group in groups:adjacent[group].update(groups)
    reached=set(exposed);stack=list(exposed);uncertain=set()
    while stack:
        current=stack.pop()
        if current in adjacent:uncertain.add(current)
        for neighbor in adjacent[current]:
            uncertain.add(neighbor)
            if neighbor not in reached:reached.add(neighbor);stack.append(neighbor)
    for conflict in conflicts:
        conflict['touches_exposed_via_component_or_unresolved_version_path']=bool(set(conflict['homology_component_ids'])&reached)
    for r in members:
        if r['homology_component_id'] not in uncertain:continue
        r['component_version_equivalence_unresolved']=True
        if r['recommended_partition']=='heldout_candidate_not_authorized':
            r['recommended_partition']='quarantine_unresolved_domain_version'
            r['partition_reasons']=['UNRESOLVED_VERSION_BRIDGE_REACHES_EXPOSED_COMPONENT']
    return uncertain


def collect(manifests,gates,interfaces=(),assembly_tasks=None):
    verify_lock(REAUDIT/'reaudit.lock.json',REAUDIT)
    members=read_jsonl(REAUDIT/'corrected_members.jsonl')
    sequences=fasta_records(ROOT/'splits/family_holdout_v2/sequences.fasta')
    hiv=load(ROOT/'experiments/week1_interface_followup_20261023/curated_hiv_protease/assemblies/hiv_panel_01.json')['a']['A1']
    sequences[hiv['sequence_sha256']]=hiv['sequence']
    old_sequences=set(sequences);new_refs=set();inputs={};question_links=[]
    old_identity={identity(r['references']):r for r in members if r['member_kind']=='original_contact_pair'}
    for manifest_path in manifests:
        manifest_path=Path(manifest_path).resolve();dataset=manifest_path.parent.parent
        rel=dataset.relative_to(ROOT).as_posix();inputs[manifest_path.relative_to(ROOT).as_posix()]=sha256(manifest_path)
        available=[f for f in (dataset/'dataset.lock.json',dataset/'runs/pilot_v1/dataset.lock.json') if f.exists()]
        if len(available)!=1:raise ValueError('Expected exactly one unambiguous dataset lock: '+str(dataset))
        lock=available[0]
        verify_lock(lock,dataset)
        inputs[lock.relative_to(ROOT).as_posix()]=sha256(lock)
        source_labels=read_jsonl(dataset/'labels_private/pilot_labels.jsonl')
        inputs[(dataset/'labels_private/pilot_labels.jsonl').relative_to(ROOT).as_posix()]=sha256(dataset/'labels_private/pilot_labels.jsonl')
        for entry in read_jsonl(manifest_path):
            if entry.get('model_exposed') is True:raise ValueError('Model-exposed candidate cannot be admitted as new unscored test')
            seq=entry.get('sequence')
            if seq is None:seq=load(dataset/'structures/normalized'/f"{entry['pair_id']}.json")['sequence']
            seqhash=hashlib.sha256(seq.encode()).hexdigest();assert seqhash==entry['sequence_group_id']
            sequences[seqhash]=seq
            refs=[]
            for state in ('A','B'):
                pdb=Path(entry['raw_'+state]).stem.upper();meta=entry['metadata_'+state]
                refs.append({'pdb':pdb,'label_chain':meta['label_chain'],'auth_chain':meta['auth_chain']})
                new_refs.add((pdb,meta['label_chain'],meta['auth_chain']))
            mid=rel+':'+entry['pair_id']
            members.append({'member_id':mid,'dataset_root':rel,'pair_id':entry['pair_id'],
                'member_kind':'new_unscored_contact_pair','historical_split':'test_candidate','partition_exposed':False,
                'model_exposure':[],'model_exposure_status':'new_deterministic_data_curation_only',
                'exposure_provenance':[manifest_path.relative_to(ROOT).as_posix()],
                'sequence_group_ids':[seqhash],'family_component_ids':[],
                'source_groups':[entry['source']+':'+str(entry['source_group'])],'source':entry['source'],
                'pdb_ids':sorted({r['pdb'] for r in refs}),'references':refs,'domain_keys':[],
                'both_states_annotated':False,'raw_question_count':entry['question_count'],
                'question_eligibility':'frozen_new_source_labels_require_own_quality_index',
                'identity_key':list(identity(refs))})
            for label in source_labels:
                if label['pair_id']==entry['pair_id']:
                    question_links.append({'source_question_id':rel+':'+label['question_id'],'member_id':mid,'task':'contact'})
    for gate_dir in gates:
        gate_dir=Path(gate_dir).resolve()
        if not (gate_dir/'results.lock.json').exists():raise ValueError('Gate outputs are not frozen yet: '+str(gate_dir))
        verify_lock(gate_dir/'results.lock.json',gate_dir)
        for name in ('structures.jsonl','candidate_audit.jsonl','results.lock.json'):
            inputs[(gate_dir/name).relative_to(ROOT).as_posix()]=sha256(gate_dir/name)
        structs={r['pdb_id']:r for r in read_jsonl(gate_dir/'structures.jsonl')}
        for s in structs.values():
            assert hashlib.sha256(s['sequence'].encode()).hexdigest()==s['sequence_sha256']
            sequences[s['sequence_sha256']]=s['sequence']
            new_refs.add((s['pdb_id'],s['label_chain'],s['auth_chain']))
        pairs=defaultdict(list)
        for q in read_jsonl(gate_dir/'candidate_audit.jsonl'):pairs[q['pair_id']].append(q)
        for pair,questions in sorted(pairs.items()):
            first=questions[0];refs=[{'pdb':first['pdb_'+s],'label_chain':first['label_chain_'+s],
                'auth_chain':first['auth_chain_'+s]} for s in ('A','B')]
            explicit_id=(first['original_dataset_root']+':'+first['local_pair_id']) if first.get('original_dataset_root') is not None else None
            mid,reused=gate_owner(refs,old_identity,pair,explicit_id)
            if reused:
                pass # Derived truth must NOT turn an old test into development.
            else:
                if any(r['member_id']==mid for r in members):raise ValueError('Duplicate new gate pair member')
                members.append({'member_id':mid,'dataset_root':gate_dir.relative_to(ROOT).as_posix(),'pair_id':pair,
                    'member_kind':'new_curated_gate_pair','historical_split':'exploratory_supplement','partition_exposed':True,
                    'model_exposure':[],'model_exposure_status':'new_literature_selected_development_no_model_runs',
                    'exposure_provenance':[str((gate_dir/'protocol.json').relative_to(ROOT))],
                    'sequence_group_ids':sorted({structs[r['pdb']]['sequence_sha256'] for r in refs}),
                    'family_component_ids':[],'source_groups':['new_gate_literature:'+first['source_doi']],
                    'source':first['source'],'pdb_ids':sorted({r['pdb'] for r in refs}),'references':refs,
                    'domain_keys':[],'both_states_annotated':False,'raw_question_count':len(questions),
                    'strict_question_ids':[q['question_id'] for q in questions if q['status']=='qualified'],
                    'source_status_counts':dict(Counter(q['status'] for q in questions)),
                    'identity_key':list(identity(refs)),'question_eligibility':'qualified_question_ids_with_tier_restrictions_only'})
            for q in questions:question_links.append({'source_question_id':q['question_id'],'member_id':mid,
                'task':'gate_or_domain_marker','status':q['status'],'tier':q.get('tier')})
    for interface_dir in interfaces:
        interface_dir=Path(interface_dir).resolve()
        if not (interface_dir/'results.lock.json').exists():raise ValueError('Interface outputs not frozen')
        verify_lock(interface_dir/'results.lock.json',interface_dir)
        for name in ('results.lock.json','candidate_audit.jsonl','labels_evaluator_only.jsonl'):
            inputs[(interface_dir/name).relative_to(ROOT).as_posix()]=sha256(interface_dir/name)
        by_mid={r['member_id']:r for r in members}
        for q in read_jsonl(interface_dir/'labels_evaluator_only.jsonl'):
            mid=q['original_dataset_root']+':'+q['local_pair_id']
            if mid not in by_mid:raise ValueError('Derived interface owner absent')
            if by_mid[mid]['historical_split']!=q['historical_split']:raise ValueError('Derived interface changed historical role')
            question_links.append({'source_question_id':q['question_id'],'member_id':mid,'task':'interface_CA_derived',
                'status':q['pair_status'],'source':q['source'],'historical_split':q['historical_split'],
                'model_exposure_added':False})
    if assembly_tasks:
        from .release_assembly_identity import derive
        derived,assembly_refs,assembly_inputs,assembly_mapping,audits=derive(members,assembly_tasks)
        members.extend(derived);new_refs.update(assembly_refs);inputs.update(assembly_inputs)
        remap={r['parent_member_id']:r['member_id'] for r in assembly_mapping}
        for q in question_links:
            if q['task']=='interface_CA_derived' and q['member_id'] in remap:
                q['parent_member_id']=q['member_id'];q['member_id']=remap[q['member_id']]
    assert len(members)==len({r['member_id'] for r in members})
    return members,sequences,old_sequences,new_refs,inputs,question_links


def align(out,sequences,old_sequences):
    new={k:v for k,v in sequences.items() if k not in old_sequences}
    for name,records in [('all_sequences.fasta',sequences),('new_sequences.fasta',new)]:
        (out/name).write_text(''.join(f'>{k}\n{v}\n' for k,v in sorted(records.items())),encoding='ascii')
    exe=ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/bin/mmseqs.exe'
    version=subprocess.check_output([str(exe),'version'],text=True).strip()
    assert version=='8cc5ce367b5638c4306c2d7cfc652dd099a4643f'
    result=out/'new_vs_all.tsv'
    cmd=[str(exe),'easy-search',str(out/'new_sequences.fasta'),str(out/'all_sequences.fasta'),str(result),str(out/'mmseqs_work'),
        '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4',
        '--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
    with (out/'mmseqs.log').open('w',encoding='utf8') as log:subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    edges=[];self_matches=set();rows=0
    for line in result.read_text().splitlines():
        a,b,pid,length,qcov,tcov,qlen,tlen,evalue=line.split('\t');rows+=1
        pid=float(pid)/100;length=int(length);qcov=float(qcov);tcov=float(tcov)
        if a==b:self_matches.add(a);continue
        if qualifies_alignment(pid,length,qcov,tcov):
            edges.append({'a':a,'b':b,'identity':pid,'alignment_length':length,'qcov':qcov,'tcov':tcov,'evalue':float(evalue)})
    assert set(new)<=self_matches
    write_jsonl(out/'sequence_edges.jsonl',edges)
    dump(out/'alignment.json',{'command':cmd,'version':version,'unique_sequences':len(sequences),'new_sequences':len(new),
        'rows':rows,'qualifying_nonself_edges':len(edges),'self_matches_verified':len(self_matches)})


def main():
    if not __debug__:raise RuntimeError('Release graph construction requires Python without -O')
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,action='append',default=[])
    p.add_argument('--gates',type=Path,action='append',default=[]);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--interfaces',type=Path,action='append',default=[])
    p.add_argument('--assembly-tasks',type=Path)
    p.add_argument('--prepare',action='store_true');p.add_argument('--align',action='store_true');args=p.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'review') or out==ROOT/'review':raise ValueError('Output must be review subdirectory')
    if (out/'joint.lock.json').exists():raise ValueError('Frozen joint split exists; choose a new output')
    if args.prepare and (out/'prepare.lock.json').exists():raise ValueError('Prepared inputs are frozen; choose a new output')
    if args.align and (out/'alignment.lock.json').exists():raise ValueError('Alignment is frozen; choose a new output')
    out.mkdir(parents=True,exist_ok=True)
    members,seqs,oldseqs,refs,inputs,links=collect(args.manifest,args.gates,args.interfaces,args.assembly_tasks)
    if args.prepare:
        with ThreadPoolExecutor(max_workers=3) as pool:raw=list(pool.map(lambda ref:fetch_instance(ref,out),sorted(refs)))
        official,info=extract_official({x[0] for x in refs},out/'official_domain_extract.jsonl')
        by_id={r['ecod_domain_id']:r for r in official};by_chain=defaultdict(list)
        for r in official:by_chain[(r['pdb'].upper(),r['chain'])].append(r)
        names=hierarchy();corrected=[reconcile_instance(r,by_id,by_chain,names) for r in raw]
        write_jsonl(out/'instance_annotations.jsonl',raw);write_jsonl(out/'corrected_instances.jsonl',corrected)
        dump(out/'domain_extract_summary.json',info);dump(out/'prepared_inputs.sha256.json',inputs)
        assembly_audits=[m['chemical_identity_audit'] for m in members if m['member_kind']=='assembly_interface_derivative']
        write_jsonl(out/'assembly_identity_audit.jsonl',assembly_audits)
        write_jsonl(out/'assembly_member_mapping.jsonl',[{k:r[k] for k in ('public_pair_id','member_id','parent_member_id','status','references')} for r in assembly_audits])
        stage_files=['instance_annotations.jsonl','corrected_instances.jsonl','official_domain_extract.jsonl',
            'domain_extract_summary.json','prepared_inputs.sha256.json','assembly_identity_audit.jsonl','assembly_member_mapping.jsonl']
        stage_files += [f.relative_to(out).as_posix() for f in sorted((out/'instance_cache').glob('*')) if f.is_file()]
        freeze_stage(out,'prepare.lock.json',stage_files)
        print({'prepared_instances':len(raw),'official_domains':len(official)});return
    prepared=load(out/'prepared_inputs.sha256.json');assert inputs==prepared,'Live source changed; select a new prepared output version'
    verify_stage(out,'prepare.lock.json')
    if args.align:
        align(out,seqs,oldseqs)
        freeze_stage(out,'alignment.lock.json',['all_sequences.fasta','new_sequences.fasta','new_vs_all.tsv',
            'sequence_edges.jsonl','alignment.json','mmseqs.log','prepared_inputs.sha256.json'])
        return
    verify_stage(out,'alignment.lock.json')
    annotations={(r['pdb'],r['label_chain']):r for r in read_jsonl(out/'corrected_instances.jsonl')}
    for member in members:
        if member['member_kind'] not in ('new_unscored_contact_pair','new_curated_gate_pair','assembly_interface_derivative'):continue
        sources=[annotations[(r['pdb'],r['label_chain'])] for r in member['references']]
        member['domain_keys']=sorted({tuple(k) for s in sources for k in s['corrected_domain_keys']})
        member['both_states_annotated']=all(s['corrected_domain_keys'] for s in sources)
        member['domain_source_unresolved']=sorted({e for s in sources for e in s['unresolved']})
    edges,versions=connect_members(members,read_jsonl(out/'sequence_edges.jsonl'))
    propagate_version_uncertainty(members,versions)
    unresolved_groups={r['homology_component_id'] for r in members if r.get('domain_source_unresolved')}
    for r in members:
        if r['recommended_partition']=='heldout_candidate_not_authorized' and r['homology_component_id'] in unresolved_groups:
            r['recommended_partition']='quarantine_unresolved_official_domain_mapping';r['partition_reasons']=['OFFICIAL_DOMAIN_MAPPING_UNRESOLVED']
        if r.get('identity_audit_status')=='quarantine_identity_mismatch':
            r['recommended_partition']='quarantine_assembly_identity_mismatch';r['partition_reasons']=['ASSEMBLY_DERIVATIVE_CHEMICAL_IDENTITY_MISMATCH']
    index={r['member_id']:r for r in members}
    for q in links:
        member=index[q['member_id']]
        q['question_id']=q['source_question_id']
        q.update({k:member[k] for k in ('homology_component_id','dependency_group_id','recommended_partition','evaluation_authorized')})
    # Old question dependency records receive the corrected/new combined grouping.
    for q in read_jsonl(ROOT/'review/publication_candidate_20261025/splits/question_dependencies.jsonl'):
        member=index[q['member_id']]
        links.append({**q,**{k:member[k] for k in ('homology_component_id','dependency_group_id','recommended_partition')}})
    groups=defaultdict(list)
    for r in members:groups[r['homology_component_id']].append(r['member_id'])
    summary={'created_at_utc':stamp(),'members':len(members),'unique_sequences':len(seqs),
        'partitions':dict(Counter(r['recommended_partition'] for r in members)),
        'member_kinds':dict(Counter(r['member_kind'] for r in members)),
        'homology_components':len(groups),'heldout_candidate_components':len({r['homology_component_id'] for r in members if r['recommended_partition']=='heldout_candidate_not_authorized'}),
        'question_dependency_records':len(links),'model_calls':0,'formal_test_authorized':False,'old_splits_modified':False,
        'source_ECOD_version':VERSION,'final_candidate_count_is_not_a_power_or_pretraining_decontamination_claim':True}
    for name,rows in [('members',members),('edges',edges),('version_conflicts',versions),('question_dependencies',links)]:write_jsonl(out/(name+'.jsonl'),rows)
    write_jsonl(out/'groups.jsonl',[{'id':k,'members':v} for k,v in sorted(groups.items())])
    dump(out/'summary.json',summary);dump(out/'source_inputs.sha256.json',inputs)
    for name,digest in inputs.items():assert sha256(ROOT/name)==digest
    dump(out/'joint.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'code_files':source_code_hashes(),
        'files':{f.relative_to(out).as_posix():sha256(f) for f in sorted(out.rglob('*')) if include_final_asset(f)}})
    print(summary)


if __name__=='__main__':main()
