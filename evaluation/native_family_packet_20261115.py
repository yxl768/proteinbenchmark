"""Validate and freeze complete native inputs for two additional domain families."""
import base64
import copy
import hashlib
import json
import math
import subprocess
from collections import Counter
from itertools import product
from zipfile import ZipFile, ZIP_DEFLATED

import gemmi
import torch

from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation.native_qa_applicability_20261113 import write_assembly
from evaluation.evolllama_input_audit_20261115 import official_encoder
from evaluation.remaining_qa_packet_20261111 import build_question,geometry,compact,digest

EXP=ROOT/'experiments/native_family_qa_20261115'
OUT=ROOT/'review/native_family_expansion_20261115'
CONDITIONS=['paired','sequence','renumber','anonymous']


def freeze(path,value,lines=False):
    if path.exists():assert (read_jsonl(path) if lines else load(path))==value,str(path)
    elif lines:write_jsonl(path,value)
    else:dump(path,value)


def remap(value,aliases,offset):
    if isinstance(value,str):
        parts=value.split(':')
        if len(parts)==3 and parts[0] in aliases and parts[1].isdigit():return aliases[parts[0]]+':'+str(int(parts[1])+offset)+':'+parts[2]
        return value
    if isinstance(value,list):return [remap(v,aliases,offset) for v in value]
    if isinstance(value,dict):return {remap(k,aliases,offset):remap(v,aliases,offset) for k,v in value.items()}
    return value


def homo_truth(q):
    states={};visible={}
    for side in ('A','B'):
        coords={chain+':'+pos+':CA':xyz for chain,rr in q['atoms'][side].items() for pos,xyz in rr.items()}
        groups=[[chain+':'+str(p)+':CA' for chain in q['atoms'][side]] for p in q['positions']]
        d,w=min((math.dist(coords[a],coords[b]),[a,b]) for a,b in product(*groups) if a.split(':')[0]!=b.split(':')[0])
        assert abs(d-q['distances'][side])<.002
        states[side]=dict(distance=d,witness=w,answer='contact' if d<8 else 'no_contact')
        visible[side]=dict(coordinates=coords,query_groups=groups,distinct_chains_required=True)
    target=dict(states=states,change=q['change'],side=None,insufficient=False,visible=visible)
    schema='{"answer_A":"contact|no_contact|insufficient_evidence","answer_B":"contact|no_contact|insufficient_evidence","change":"gained|lost|retained|absent|insufficient_evidence","distance_A":number|null,"distance_B":number|null,"witness_A":[atom_id,atom_id]|null,"witness_B":[atom_id,atom_id]|null}'
    prefix=q['query_definition']+' Contact means minimum distance <8 angstrom. Compare state A to B. Return only one JSON object using this schema: '+schema+'. Witnesses must use exact atom identifiers. If structural evidence is unavailable, return insufficient_evidence for undetermined labels and null numeric values/witnesses. Equal sequences do not imply equal conformations. '
    return prefix,target


def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(20261115)
    util,encoder=official_encoder()
    cases=read_jsonl(OUT/'selected_cases_pending_family_audit.jsonl');assert len(cases)==2
    old,=read_jsonl(ROOT/'review/remaining_tasks_20261110/heteromers/selected_cases.jsonl')
    sequences={};family_records=[]
    for case in cases+[old]:
        domains=[]
        for side,state in case['states'].items():
            pdb=(ROOT/state['source_path']).stem.upper()
            ann=ROOT/'resources/native_family_expansion_20261115/annotations'/(pdb+'.json')
            metadata=load(ann)[pdb.lower()];cath=set(metadata.get('CATH',{}));assert len(cath)==1
            domains.append(cath)
            for c in state['chains']:
                sequences[digest(c['sequence'])]=dict(sequence=c['sequence'],family=next(iter(cath)))
        assert domains[0]==domains[1]
        family_records.append(dict(pair_id=case['pair_id'],CATH=sorted(domains[0]),new_native_family=case is not old))
    assert len({r['CATH'][0] for r in family_records})==3
    OUT.mkdir(parents=True,exist_ok=True)
    fasta=OUT/'native_family_sequences.fasta';fasta.write_text(''.join('>'+k+'\n'+r['sequence']+'\n' for k,r in sorted(sequences.items())))
    align=OUT/'native_family_all_vs_all.tsv'
    mmseqs=ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'
    args=[str(mmseqs),'easy-search',str(fasta),str(fasta),str(align),str(OUT/'mmseqs_work'),'--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
    if not align.exists():
        with (OUT/'mmseqs.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
    edges=[]
    for line in align.read_text().splitlines():
        a,b,identity,length,qcov,tcov,*_=line.split('\t');identity=float(identity)/100;length=int(length)
        if a!=b and ((identity>=.3 and min(float(qcov),float(tcov))>=.8) or (identity>=.4 and length>=80)):
            edges.append(dict(a=a,b=b,identity=identity,aligned=length))
            assert sequences[a]['family']==sequences[b]['family'],'cross_family_homology'
    family_audit=dict(passed=True,source='PDBe deposited CATH mappings plus native-panel MMseqs2; no pretraining-decontamination claim.',
        families=family_records,sequence_count=len(sequences),sequence_edges=edges,all_vs_all_sha256=sha256(align),
        source_metadata_sha256={p.name:sha256(p) for p in (ROOT/'resources/native_family_expansion_20261115/annotations').glob('*.json') if not p.name.endswith('.source.json')},
        new_native_families=2,total_native_families_including_historical_hemoglobin=3,
        caveat='Immunoglobulin is additional to the native-LLM panel but already present in pocket diagnostics. CRABP dimers are deposited author-defined assemblies; no claim about in-vivo oligomeric equilibrium.')
    freeze(OUT/'family_independence_audit.json',family_audit)
    requests=[];targets=[];input_records=[];rounding=0;qi=0
    for case in cases:
        state_files={};maps={};seqs={}
        homo=case['questions'][0]['task']=='homointerface'
        for side,state in case['states'].items():
            path=EXP/'inputs'/(digest(case['pair_id'])[:12]+'_'+side+'.pdb');write_assembly(state,path)
            protein,=util.parse_PDB(str(path),ca_only=False);chain_ids=sorted(k[10:] for k in protein if k.startswith('seq_chain_'))
            seq=''.join(c['sequence'] for c in state['chains']);assert protein['seq']==seq and len(seq)+2<=2048
            tensor=util.tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chain_ids,[])},None,None,None,None,None,ca_only=False)
            assert tensor[2].all() and len(chain_ids)==len(state['chains'])
            with torch.inference_mode():encoded=encoder([str(path)])
            assert encoded['attention_mask'].all() and encoded['representation'].shape==(1,len(seq),128)
            input_records.append(dict(pair_id=case['pair_id'],state=side,source_sha256=state['sha256'],pdb_sha256=sha256(path),chains=len(chain_ids),residues=len(seq),all_backbone_complete=True,official_encoder_forward=True))
            aliases={};offset=0;counts=Counter()
            for index,c in enumerate(state['chains']):
                if homo:alias='C'+str(index+1)
                else:
                    role=next(k for k,v in case['questions'][0]['sequences'].items() if v==c['sequence']);counts[role]+=1;alias=role+str(counts[role])
                aliases[alias]=dict(pdb_chain=chr(65+index),residues=len(c['sequence']),embedding_rows_1_based=[offset+1,offset+len(c['sequence'])],pdb_residue_numbers=[1,len(c['sequence'])]);offset+=len(c['sequence'])
            maps[side]=aliases;seqs[side]=seq;state_files[side]=path
        for source_q in case['questions']:
            q=copy.deepcopy(source_q)
            for side in ('A','B'):
                st=gemmi.read_structure(str(state_files[side]));atoms={}
                for alias,m in maps[side].items():
                    positions=q['positions'] if homo else [q['positions'][0 if alias.startswith('X') else 1]]
                    atoms[alias]={str(p):list(next(a for rr in st[0][m['pdb_chain']] if rr.seqid.num==p for a in rr if a.name=='CA').pos) for p in positions}
                q['atoms'][side]=atoms
            if homo:prefix,target0=homo_truth(q)
            else:
                text,target0=build_question(q,'paired');prefix=text.split('Data: ',1)[0]
            for side in ('A','B'):
                delta=abs(target0['states'][side]['distance']-source_q['distances'][side]);assert delta<.002;rounding=max(rounding,delta)
            for condition in CONDITIONS:
                aliases={k:('Z'+str(i+1) if condition=='anonymous' else k) for i,k in enumerate(maps['A'])};offset=100 if condition=='renumber' else 0
                target=remap(copy.deepcopy(target0),aliases,offset);target['insufficient']=condition=='sequence'
                data=dict(structure_blocks_in_order=[],query_groups={s:target['visible'][s]['query_groups'] for s in ('A','B')},structure_evidence_supplied=condition!='sequence',distinct_chains_required=homo)
                files=[]
                for side in ('A','B'):
                    st=gemmi.read_structure(str(state_files[side]));mapping={}
                    for index,(alias,m0) in enumerate(maps[side].items()):
                        m=copy.deepcopy(m0);m['pdb_residue_numbers']=[x+offset for x in m['pdb_residue_numbers']]
                        if condition=='anonymous':m['pdb_chain']=chr(75+index);st[0][index].name=m['pdb_chain']
                        if offset:
                            for residue in st[0][index]:residue.seqid=gemmi.SeqId(residue.seqid.num+offset,' ')
                        mapping[aliases[alias]]=m
                    raw=st.make_pdb_string().encode();file='inputs/'+hashlib.sha256(raw).hexdigest()[:24]+'.pdb';p=EXP/file
                    if p.exists():assert p.read_bytes()==raw
                    else:p.write_bytes(raw)
                    files.append(dict(path=file,sha256=sha256(p)));data['structure_blocks_in_order'].append(dict(state=side,chain_map=mapping))
                instruction=('Each protein block jointly encodes all chains of one deposited biological assembly. Chain maps give PDB identifiers and inclusive embedding rows. Query groups give the exact atoms. '
                    'Use exact atom identifiers in witnesses. When distinct_chains_required is true, same-chain atom pairs are forbidden. '
                    'When structure_evidence_supplied is false, only sequence representations are supplied. No coordinates or computed answers appear in this text. ')
                prompt=prefix+instruction+'Data: '+compact(data)
                meta=dict(request_id=digest('native_family_20261115|'+q['question_id']+'|'+condition)[:24],question_id=q['question_id'],pair_id=q['pair_id'],group=case['group'],task=q['task'],condition=condition,shard=qi%3)
                requests.append(dict(**meta,prompt=prompt,prompt_sha256=digest(prompt),pdb_files=[] if condition=='sequence' else files,
                    sequences=[seqs['A'],seqs['B']],sequence_sha256=[digest(seqs['A']),digest(seqs['B'])],projection_fusion=condition!='sequence',chain_count=len(maps['A'])))
                targets.append(dict(**meta,**target))
            qi+=1
    assert qi==17 and len(requests)==68
    assert all(len({r['prompt_sha256'] for r in requests if r['condition']==c})==qi for c in CONDITIONS)
    protocol=dict(date='2026-11-15',questions=qi,requests=len(requests),new_native_families=2,pairs=2,conditions=CONDITIONS,
        requests_per_shard={str(k):sum(r['shard']==k for r in requests) for k in range(3)},
        source_screen_protocol_sha256=sha256(ROOT/'experiments/native_family_expansion_20261115/protocol.json'),
        family_audit_sha256=sha256(OUT/'family_independence_audit.json'),max_source_rounding_A=rounding,
        scope='Native joint-chain external diagnostics, two added domain families. Homo-interface and heterointerface remain separate; no strict pocket or family-blind generalization claim.',
        source_selection='First SHA eligible pair in each annotated Pfam group from all480 frozen pairs, verified with CATH and panel-wide sequence homology. All17 resulting frozen questions, no output selection.',
        seed=20261115,max_input_tokens=4096,max_new_tokens=256,do_sample=False,output_repair=False,device='cpu',dtype='float32',batch=1,
        scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),
        homomer_scoring='Same frozen numeric/schema scorer, additionally reject same-chain witnesses. Copy-permutation-invariant distinct-chain minimum, 8A contact and1A eligibility margin.',
        model_manifest_sha256=sha256(ROOT/'experiments/evolllama_native_20261115/model_manifest.json'),evaluator_labels_uploaded=False)
    for name,value,lines in [('requests.jsonl',requests,True),('targets_private.jsonl',targets,True),('input_preflight.json',input_records,False),('protocol.json',protocol,False)]:freeze(EXP/name,value,lines)
    payload={EXP/'requests.jsonl':'requests.jsonl',EXP/'protocol.json':'protocol.json',ROOT/'cluster/native_family_cpu_20261115.py':'runner.py',ROOT/'cluster/evolllama_native_cpu_v2_20261115.py':'shared_loader.py',ROOT/'experiments/evolllama_native_20261115/model_manifest.json':'model_manifest.json'}
    for r in requests:
        for f in r['pdb_files']:payload[EXP/f['path']]=f['path']
    freeze(EXP/'packet.lock.json',dict(files={name:sha256(path) for path,name in payload.items()}));payload[EXP/'packet.lock.json']='packet.lock.json'
    archive=ROOT/'deliverables/native_family_qa_20261115.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p,name in payload.items():z.write(p,name)
    installer="import base64,hashlib,io,pathlib,subprocess,zipfile\nb=base64.b64decode("+repr(base64.b64encode(archive.read_bytes()).decode())+")\nassert hashlib.sha256(b).hexdigest()=="+repr(sha256(archive))+"\np=pathlib.Path.home()/'native_family_qa_20261115';p.mkdir(exist_ok=True)\nz=zipfile.ZipFile(io.BytesIO(b));assert set(z.namelist())=="+repr(set(payload.values()))+"\nfor n in z.namelist():\n q=p/n\n if q.exists():assert q.read_bytes()==z.read(n),n\n else:\n  q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(z.read(n))\nsubprocess.check_call([str(pathlib.Path.home()/'native_evolllama_20261115/env/bin/python'),str(p/'runner.py'),'submit'])\n"
    (ROOT/'deliverables/nf.py').write_text(installer,encoding='utf8',newline='\n')
    print(dict(questions=qi,requests=len(requests),new_native_families=2,archive_bytes=archive.stat().st_size,sha256=sha256(archive)))


if __name__=='__main__':main()
