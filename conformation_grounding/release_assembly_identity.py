"""Explicit chemical-identity witnesses for assembly-derived interface nodes."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import gemmi
from .geometry import CANONICAL
from .io import ROOT,load,read_jsonl,sha256


def chemical_chain(path,label):
    block=gemmi.cif.read_file(str(path)).sole_block()
    entities=dict(zip(block.find_values('_struct_asym.id'),block.find_values('_struct_asym.entity_id')))
    entity=entities[label]
    rows=[(int(pos),mon) for ent,pos,mon in zip(block.find_values('_entity_poly_seq.entity_id'),
        block.find_values('_entity_poly_seq.num'),block.find_values('_entity_poly_seq.mon_id')) if ent==entity]
    rows.sort()
    if not rows or len(rows)!=len({p for p,_ in rows}):raise ValueError('Missing or heterogeneous full chemical sequence')
    return [mon for _,mon in rows]


def monomer_hash(monomers):return hashlib.sha256(json.dumps(monomers,separators=(',',':')).encode()).hexdigest()


def derive(members,tasks):
    tasks=Path(tasks).resolve();inputs={};refs=set();derivatives=[];mapping=[];audits=[]
    for name,digest in load(tasks/'manifest.sha256.json').items():
        path=(tasks/name).resolve()
        if not path.is_relative_to(tasks) or sha256(path)!=digest:raise ValueError('Task export lock mismatch')
    inputs[(tasks/'manifest.sha256.json').relative_to(ROOT).as_posix()]=sha256(tasks/'manifest.sha256.json')
    index={m['member_id']:m for m in members}
    questions=read_jsonl(tasks/'questions.jsonl');pairs={p['pair_id']:p for p in read_jsonl(tasks/'pairs.jsonl')}
    # Only source-linked historical interfaces can acquire this new derivative.
    for pid in sorted({q['pair_id'] for q in questions if q['task']=='interface' and '::' in q['pair_id']}):
        pair=pairs[pid];parent=index[pid.replace('::',':')]
        actual={(p['pdb_id'].upper(),c['label_chain']) for p in pair['states'].values() for c in p['chains']}
        original={(r['pdb'].upper(),r['label_chain']) for r in parent['references']}
        if original<=actual:continue
        dataset=ROOT/parent['dataset_root'];manifest_path=dataset/'data_manifest/pilot_manifest.jsonl'
        source=next(r for r in read_jsonl(manifest_path) if r['pair_id']==parent['pair_id'])
        source_states={Path(source['raw_'+s]).stem.upper():(dataset/source['raw_'+s],source['metadata_'+s],source['raw_sha256_'+s]) for s in ('A','B')}
        witnesses=[];newrefs=[];reasons=[]
        for state,assembly in pair['states'].items():
            pdb=assembly['pdb_id'].upper();old_path,old_meta,old_hash=source_states[pdb]
            new_path=(tasks/assembly['path']).resolve()
            if not new_path.is_relative_to(tasks):raise ValueError('Assembly path escaped task bundle')
            if sha256(old_path)!=old_hash or sha256(new_path)!=assembly['sha256']:raise ValueError('Assembly/source CIF hash mismatch')
            original_chemical=chemical_chain(old_path,old_meta['label_chain'])
            for chain in assembly['chains']:
                actual_chemical=chemical_chain(new_path,chain['label_chain'])
                equal=original_chemical==actual_chemical==chain['chemical_sequence']
                if not equal:reasons.append('FULL_DEPOSITED_CHEMICAL_SEQUENCE_MISMATCH')
                try:seq=''.join(CANONICAL[mon] for mon in actual_chemical)
                except KeyError:seq='';reasons.append('NONCANONICAL_MONOMER_MAPPING')
                if hashlib.sha256(seq.encode()).hexdigest() not in parent['sequence_group_ids']:
                    reasons.append('PARENT_EXACT_SEQUENCE_HASH_MISMATCH')
                newrefs.append({'pdb':pdb,'label_chain':chain['label_chain'],'auth_chain':chain['auth_chain']})
                refs.add((pdb,chain['label_chain'],chain['auth_chain']))
                witnesses.append({'state':state,'pdb':pdb,'original_label_chain':old_meta['label_chain'],
                    'assembly_label_chain':chain['label_chain'],'assembly_auth_chain':chain['auth_chain'],
                    'assembly_operation_id':chain['operation_id'],'original_CIF_sha256':old_hash,
                    'assembly_CIF_sha256':assembly['sha256'],'original_chemical_sequence_sha256':monomer_hash(original_chemical),
                    'assembly_chemical_sequence_sha256':monomer_hash(actual_chemical),'length':len(actual_chemical),
                    'equal_to_original_and_independent_task_export':equal})
        unique={tuple(r[k] for k in ('pdb','label_chain','auth_chain')):r for r in newrefs}
        newrefs=[unique[k] for k in sorted(unique)];mid='assembly_interface_derivative:'+parent['member_id']
        status='verified_complete_chemical_identity' if not reasons else 'quarantine_identity_mismatch'
        evidence={'public_pair_id':pid,'member_id':mid,'parent_member_id':parent['member_id'],
            'status':status,'reasons':sorted(set(reasons)),'independent_parser':'Gemmi '+gemmi.__version__,
            'historical_split':parent['historical_split'],'partition_exposed':parent['partition_exposed'],
            'references':newrefs,'chemical_identity_witnesses':witnesses,'model_exposure_added':False}
        audits.append(evidence);mapping.append({k:evidence[k] for k in ('public_pair_id','member_id','parent_member_id','status','references')})
        node={k:parent[k] for k in ('source','sequence_group_ids','family_component_ids','source_groups','historical_split','partition_exposed','model_exposure','model_exposure_status','exposure_provenance')}
        node.update({'member_id':mid,'dataset_root':tasks.relative_to(ROOT).as_posix(),'pair_id':pid,
            'parent_member_id':parent['member_id'],'public_pair_id':pid,'member_kind':'assembly_interface_derivative',
            'references':newrefs,'pdb_ids':sorted({r['pdb'] for r in newrefs}),
            'identity_key':sorted((r['pdb'],r['label_chain']) for r in newrefs),
            'domain_keys':[],'both_states_annotated':False,'identity_audit_status':status,
            'question_eligibility':'requires_exact_assembly_identity_audit_and_final_domain_partition',
            'raw_question_count':sum(q['pair_id']==pid for q in questions),'chemical_identity_audit':evidence})
        derivatives.append(node)
    return derivatives,refs,inputs,mapping,audits
