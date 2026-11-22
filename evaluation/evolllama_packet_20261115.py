"""Freeze native all-chain QA on the same nine audited hemoglobin questions."""
import copy
import json
from pathlib import Path

import gemmi

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.remaining_qa_packet_20261111 import build_question, compact, digest, geometry

EXP=ROOT/'experiments/evolllama_native_20261115'
AUDIT=ROOT/'review/native_multichain_20261115/evolllama'
CONDITIONS=['single_A','single_B','paired','facts','swapped','se3','sequence','missing']


def main():
    audit=load(AUDIT/'input_audit.json');rows={r['name']:r for r in audit['rows']}
    case,=read_jsonl(ROOT/'review/remaining_tasks_20261110/heteromers/selected_cases.jsonl')
    original=read_jsonl(ROOT/'review/remaining_tasks_20261110/heteromers/questions_private.jsonl')
    assert len(original)==9 and all(rows['human_hemoglobin_'+s]['default_fusion_candidate'] and rows['human_hemoglobin_'+s]['se3_within_fixed_002'] for s in ('A','B'))
    chain_maps={};source_files={};sequence={};pdbs={}
    for side in ('A','B'):
        row=rows['human_hemoglobin_'+side];state=case['states'][side]
        assert row['input_sha256']==sha256(ROOT/row['input'])
        chains={};counts={'X':0,'Y':0};offset=0
        for idx,c in enumerate(state['chains']):
            role=next(k for k,v in original[0]['sequences'].items() if c['sequence']==v);counts[role]+=1
            name=role+str(counts[role]);length=len(c['sequence'])
            chains[name]=dict(pdb_chain=chr(65+idx),residues=length,embedding_rows_1_based=[offset+1,offset+length])
            offset+=length
        assert offset==574 and counts=={'X':2,'Y':2};chain_maps[side]=chains
        sequence[side]=''.join(c['sequence'] for c in state['chains'])
        for moved in (False,True):
            key=side+('_se3' if moved else '');path=ROOT/row['se3_input' if moved else 'input']
            file='inputs/'+sha256(path)[:24]+'.pdb';source_files[file]=dict(source=path.relative_to(ROOT).as_posix(),sha256=sha256(path))
            pdbs[key]=dict(path=file,sha256=sha256(path),structure=gemmi.read_structure(str(path)))
    requests=[];targets=[];native_questions=[];max_delta=0
    for qi,q0 in enumerate(original):
        q=copy.deepcopy(q0)
        for side in ('A','B'):
            atoms={};st=pdbs[side]['structure']
            for name,mapping in chain_maps[side].items():
                pos=q['positions'][0 if name[0]=='X' else 1]
                chain=st[0][mapping['pdb_chain']]
                residue=next(r for r in chain if r.seqid.num==pos)
                ca=next(a for a in residue if a.name=='CA')
                atoms[name]={str(pos):list(ca.pos)}
            q['atoms'][side]=atoms
            _,d,_=geometry(q,side);max_delta=max(max_delta,abs(d-q0['distances'][side]));assert abs(d-q0['distances'][side])<.002
        native_questions.append(q)
        for condition in CONDITIONS:
            text,target=build_question(q,condition)
            prefix=text.split('Data: ',1)[0]
            sources=['B','A'] if condition=='swapped' else ['A','B']
            shown=['A','B']
            if condition.startswith('single_'):shown=[condition[-1]];sources=shown[:]
            if condition=='missing':shown=['A'];sources=['A']
            no_struct=condition in ('facts','sequence')
            files=[];sequences=[];blocks=[]
            for shown_side,source in zip(shown,sources):
                key=source+('_se3' if condition=='se3' else '')
                if not no_struct:files.append({k:v for k,v in pdbs[key].items() if k!='structure'})
                sequences.append(sequence[source])
                blocks.append(dict(state=shown_side,chain_map=chain_maps[source]))
            if no_struct:
                data=target['visible']
            else:
                groups={s:geometry(q,s)[0]['query_groups'] for s in shown}
                data=dict(structure_blocks_in_order=blocks,query_groups=groups,missing_states=['B'] if condition=='missing' else [])
            instruction=('The attached protein representations encode complete biological assemblies in a shared three-dimensional frame within each state. '
                'Each state is one protein block with all chains jointly encoded. The following chain map identifies its residue rows; X1/X2 and Y1/Y2 are distinct chain copies. '
                'Atom identifiers have the form X1:38:CA. Use these exact identifiers in witnesses. No Cartesian coordinates or computed answers are supplied in the text. ')
            if no_struct:instruction='No structure representations are supplied. Sequence representations are supplied; use the explicitly provided facts only when present. '
            prompt=prefix+instruction+'Data: '+compact(data)
            rid=digest('EvoLlama|'+q['question_id']+'|'+condition)[:24]
            meta=dict(request_id=rid,question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task=q['task'],condition=condition,shard=qi%3)
            req=dict(**meta,prompt=prompt,prompt_sha256=digest(prompt),pdb_files=files,sequences=sequences,
                     sequence_sha256=[digest(s) for s in sequences],projection_fusion=not no_struct)
            requests.append(req);targets.append(dict(**meta,**target))
    assert len(requests)==72 and max_delta<.002
    protocol=dict(date='2026-11-15',model='EvoLlama ProteinMPNN+ESM2 projection-tuned + Meta-Llama-3-8B-Instruct',
        questions=9,requests=72,families=1,conditions=CONDITIONS,shards=3,requests_per_shard=24,
        scope='Same frozen hemoglobin questions; one curated external heterocomplex pair, no new family-blind claim. Native joint all-chain encoder inputs; not coordinate-text QA.',
        selection='Only hemoglobin has two complete matching574-row states under the pinned default fusion contract in the10-file audit. Exclusions retained; no truncation or chain flattening without chain encodings.',
        input='Two574-residue four-chain assemblies. Whole PDB backbone encoding with native chain_encoding_all and residue_idx; ESM2 sequence rows match chain-sorted structural rows. Explicit per-chain query mapping in text.',
        controls='Official non-fusion sequence-only branch for sequence/facts controls, with the same trained projection weights. Native structure+sequence fusion for other conditions. No new adapter and no task training.',
        max_input_tokens=4096,max_new_tokens=256,protein_max_length=2048,sequence_encoder_max_length=2048,seed=20261115,
        execution='CPU FP32, batch1, greedy, no output repair. Official model classes; omit unrelated TorchDrug/GearNet imports and set runtime LL M weight dtype toFP32. No learned parameter changes.',
        base_paper_url='https://arxiv.org/abs/2412.11618',official_code_revision=audit['official_code_revision'],
        input_audit_sha256=sha256(AUDIT/'input_audit.json'),source_questions_sha256=sha256(ROOT/'review/remaining_tasks_20261110/heteromers/questions_private.jsonl'),
        model_manifest_sha256=sha256(EXP/'model_manifest.json'),scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),
        geometric_rounding_max_A=max_delta,scoring=load(ROOT/'experiments/remaining_qa_20261111/protocol.json')['scoring'],
        native_primary_conditions=['single_A','single_B','paired','swapped','se3','missing'],facts_and_sequence_are_controls=True)
    p=EXP/'protocol.json'
    if p.exists():assert load(p)==protocol,'Frozen protocol changed'
    else:dump(p,protocol)
    for filename,content in [('requests.jsonl',requests),('targets_private.jsonl',targets),('questions_private.jsonl',native_questions)]:
        p=EXP/filename
        if p.exists():assert read_jsonl(p)==content,'Frozen input changed'
        else:write_jsonl(p,content)
    dump(EXP/'input_files_private.json',source_files)
    print(dict(requests=72,questions=9,families=1,native_primary_requests=54,source_files=len(source_files),maximum_source_rounding_A=max_delta))


if __name__=='__main__':main()
