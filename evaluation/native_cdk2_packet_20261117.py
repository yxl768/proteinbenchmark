"""Matched native CDK2/cyclin A QA using the original Fab prompt templates."""
import base64
from collections import Counter
import copy
import hashlib
import json
from math import dist
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

from Bio.PDB import PDBParser
import gemmi
import torch
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation.evolllama_input_audit_20261115 import official_encoder
from evaluation.native_qa_applicability_20261113 import write_assembly
from evaluation.score_remaining_qa_20261113 import score_row

EXP=ROOT/'experiments/native_cdk2_qa_20261117'
OUT=ROOT/'review/native_cdk2_exact_partners_20261117'
COND=['paired','single_A','single_B','sequence','facts','missing','swapped','identical_A','se3','renumber','anonymous']
def digest(v):return hashlib.sha256(v.encode() if isinstance(v,str) else v).hexdigest()

def templates():
    rows={}
    for folder in ['native_completion_20261116','native_family_qa_20261115']:
        for r in read_jsonl(ROOT/'experiments'/folder/'requests.jsonl'):
            if r['group']!='native_P01857':continue
            prefix=r['prompt'].split('Data: ',1)[0]
            if r['condition'] in rows:assert rows[r['condition']]==prefix
            rows[r['condition']]=prefix
    assert set(rows)==set(COND)
    return rows

def build():
    family=load(OUT/'family_independence_audit.json');assert family['passed']
    case,=read_jsonl(OUT/'eligible_cases.jsonl');assert len(case['questions'])==9
    prefix=templates();tokenpath=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'
    tokenizer=Tokenizer.from_file(str(tokenpath))
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(20261115)
    util,encoder=official_encoder();blocks={};parsed={};assembly_checks=[]
    for side,state in case['states'].items():
        assert sha256(ROOT/state['source_path'])==state['sha256']
        path=OUT/'bases'/(side+'.pdb');write_assembly(state,path)
        seq=''.join(c['sequence'] for c in state['chains']);assert len(seq)==558
        for variant in ['normal','se3','anon','renumber','same_rename']:
            st=gemmi.read_structure(str(path));mapping={};offset=0
            for i,c in enumerate(state['chains']):
                role=next(k for k,v in case['questions'][0]['sequences'].items() if v==c['sequence'])
                alias='Z'+str(i+1) if variant=='anon' else role+'1'
                chain=st[0][i];n=len(c['sequence'])
                if variant in ('anon','same_rename'):chain.name=chr(75+i)
                inc=100 if variant=='renumber' else 0
                for residue in chain:
                    if inc:residue.seqid=gemmi.SeqId(residue.seqid.num+inc,' ')
                    if variant=='se3':
                        for at in residue:
                            x,y,z=at.pos;at.pos=gemmi.Position(-y+11,x-7,z+3)
                mapping[alias]=dict(pdb_chain=chain.name,residues=n,pdb_residue_numbers=[1+inc,n+inc],embedding_rows_1_based=[offset+1,offset+n])
                offset+=n
            raw=st.make_pdb_string().encode();f='inputs/'+digest(raw)[:24]+'.pdb';p=EXP/f;p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():assert p.read_bytes()==raw
            else:p.write_bytes(raw)
            blocks[side,variant]=(dict(path=f,sha256=digest(raw)),mapping,seq)
            parsed[side,variant]=PDBParser(QUIET=True).get_structure('assembly',str(p))[0]
            if variant!='normal':continue
            protein,=util.parse_PDB(str(p),ca_only=False);chains=sorted(k[10:] for k in protein if k.startswith('seq_chain_'))
            assert len(chains)==2 and protein['seq']==seq
            tensor=util.tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chains,[])},None,None,None,None,None,ca_only=False)
            assert tensor[2].all() and tensor[0].shape==(1,558,4,3) and tensor[5].unique().tolist()==[1,2]
            with torch.inference_mode():encoded=encoder([str(p)])
            assert encoded['attention_mask'].all() and tuple(encoded['representation'].shape)==(1,558,128)
            assembly_checks.append(dict(state=side,source_sha256=state['sha256'],joint_pdb_sha256=digest(raw),chain_lengths=[len(c['sequence']) for c in state['chains']],official_encoder_forward=True,masked_rows=0,truncated_rows=0))
    reqs=[];targets=[];checks=[]
    for q in case['questions']:
        for c in COND:
            sources=['B','A'] if c=='swapped' else ['A','A'] if c=='identical_A' else ['A','B']
            files=[];maplist=[];queries={};visible={};states={};seqs=[];errors=[]
            single=c[-1] if c.startswith('single_') else None
            for displayed,source in zip('AB',sources):
                var={'anonymous':'anon','renumber':'renumber','se3':'se3'}.get(c,'normal')
                if c=='identical_A' and displayed=='B':var='same_rename'
                file,mapping,seq=blocks[source,var];struct=parsed[source,var];coords={};groups=[]
                for role,pos in zip('XY',q['positions']):
                    ix=next(k for k,chain in enumerate(case['states'][source]['chains']) if chain['sequence']==q['sequences'][role])
                    alias='Z'+str(ix+1) if var=='anon' else role+'1'
                    num=pos+(100 if var=='renumber' else 0);key=alias+':'+str(num)+':CA'
                    coords[key]=struct[mapping[alias]['pdb_chain']][num]['CA'].coord.tolist();groups.append([key])
                witness=[g[0] for g in groups];distance=dist(*(coords[k] for k in witness));err=abs(distance-q['distances'][source])
                assert err<.002;errors.append(err)
                states[displayed]=dict(answer='contact' if distance<8 else 'no_contact',distance=distance,witness=witness)
                visible[displayed]=dict(coordinates=coords,query_groups=groups)
                if (single and single!=displayed) or (c=='missing' and displayed=='B'):continue
                label='S' if single else displayed
                queries[label]=groups;maplist.append(dict(state=label,chain_map=mapping));seqs.append(seq)
                if c not in ('sequence','facts'):files.append(file)
            data=dict(structure_blocks_in_order=maplist,query_groups=queries,structure_evidence_supplied=bool(files),distinct_chains_required=False)
            if c=='facts':data['measured_facts']={s:dict(distance=round(v['distance'],4),witness=v['witness']) for s,v in states.items()}
            if c=='missing':data['missing_states']=['B']
            prompt=prefix[c]+'Data: '+json.dumps(data,separators=(',',':'))
            meta=dict(request_id=digest(EXP.name+'|'+q['question_id']+'|'+c)[:24],question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task=q['task'],condition=c,shard=0)
            request=dict(**meta,prompt=prompt,prompt_sha256=digest(prompt),sequences=seqs,sequence_sha256=[digest(s) for s in seqs],pdb_files=files,projection_fusion=bool(files),chain_count=2)
            labels=tuple(v['answer']=='contact' for v in states.values())
            target=dict(**meta,side=single,states=states,visible=visible[single] if single else visible,insufficient=c in ('sequence','missing'),
                change={(False,False):'absent',(True,True):'retained',(True,False):'lost',(False,True):'gained'}[labels])
            answer={}
            for side in [single] if single else 'AB':
                suffix='' if single else '_'+side;absent=c=='sequence' or (c=='missing' and side=='B')
                for key in ('answer','distance','witness'):
                    answer[key+suffix]=('insufficient_evidence' if key=='answer' else None) if absent else states[side][key]
            if not single:answer['change']='insufficient_evidence' if target['insufficient'] else target['change']
            raw_answer=json.dumps(answer);n=len(tokenizer.encode(raw_answer,add_special_tokens=False).ids)
            assert n+1<=256 and score_row(request,target,dict(raw_response=raw_answer,output_tokens=n))['complete_answer_correct']
            assert not score_row(request,target,dict(raw_response='Explanation '+raw_answer,output_tokens=n+1))['complete_answer_correct']
            bound=sum(map(len,seqs))+len(tokenizer.encode(prompt,add_special_tokens=False).ids)+128;assert bound+256<=4096
            checks.append(dict(request_id=meta['request_id'],oracle_tokens=n,input_bound=bound,max_source_distance_error=max(errors)))
            reqs.append(request);targets.append(target)
    assert len(reqs)==99==len({r['request_id'] for r in reqs})
    assert all(len({r['prompt_sha256'] for r in reqs if r['condition']==c})==9 for c in COND)
    for q in case['questions']:
        assert len({r['prompt'] for r in reqs if r['question_id']==q['question_id'] and r['condition'].startswith('single_')})==1
    freeze(EXP/'requests.jsonl',reqs,True);freeze(EXP/'targets_private.jsonl',targets,True)
    freeze(OUT/'qa_preflight.json',dict(questions=9,conditions=11,rows=checks,official_encoder_audit=assembly_checks,passed=True))
    runner=(ROOT/'cluster/native_extension_cpu_20261117.py').read_text(encoding='utf8')
    for old,new in [('--cpus-per-task=32','--cpus-per-task=24'),('--mem=96G','--mem=48G'),('--time=06:00:00','--time=12:00:00'),('--array=0-2','--array=0-0'),('pb_native_extension_20261117','pb_native_cdk2')]:
        assert old in runner,old
        runner=runner.replace(old,new)
    runner_file=OUT/'runner.py';runner_file.write_text(runner,encoding='utf8',newline='\n')
    freeze(EXP/'protocol.json',dict(questions=9,requests=99,requests_per_shard={'0':99},conditions=COND,request_sha256=sha256(EXP/'requests.jsonl'),target_sha256=sha256(EXP/'targets_private.jsonl'),family_audit_sha256=sha256(OUT/'family_independence_audit.json'),input_audit_sha256=sha256(OUT/'qa_preflight.json'),scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),source_case_sha256=sha256(OUT/'eligible_cases.jsonl'),max_new_tokens=256,max_input_tokens=4096,do_sample=False,dtype='float32',seed=20261115,
        inputs='Entire deposited assembly with two complete chains per state, joint native encoding, no imputation, 11 matched Fab prompt templates. Fixed weights, CPU evaluation, one array task.',
        scope='Adaptive additional heteromer native-panel diagnostic. Compare to the four previously measured panel families. No heldout generalization or strict-pocket claim.',pretraining_decontamination=False))
    files={'requests.jsonl':EXP/'requests.jsonl','protocol.json':EXP/'protocol.json','runner.py':runner_file,'shared_loader.py':ROOT/'cluster/evolllama_native_cpu_v2_20261115.py','model_manifest.json':ROOT/'experiments/evolllama_native_20261115/model_manifest.json'}
    for r in reqs:
        for f in r['pdb_files']:files[f['path']]=EXP/f['path']
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for n,p in files.items()}));files['packet.lock.json']=EXP/'packet.lock.json'
    archive=ROOT/'deliverables/native_cdk2_qa_20261117.zip'
    with ZipFile(archive,'w') as z:
        for n,p in sorted(files.items()):
            info=ZipInfo(n,(2026,11,17,0,0,0));z.writestr(info,p.read_bytes(),compress_type=ZIP_DEFLATED)
    body=("import base64,hashlib,io,pathlib,subprocess,zipfile\n"+'raw=base64.b64decode('+repr(base64.b64encode(archive.read_bytes()).decode())+')\n'
        +'assert hashlib.sha256(raw).hexdigest()=='+repr(sha256(archive))+'\n'+"root=pathlib.Path.home()/'native_cdk2_qa_20261117';root.mkdir(exist_ok=True)\nz=zipfile.ZipFile(io.BytesIO(raw))\n"
        +'assert set(z.namelist())==set('+repr(sorted(files))+')\n'
        +"for n in z.namelist():\n p=root/n\n if p.exists():assert p.read_bytes()==z.read(n),n\n else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))\n"
        +"subprocess.check_call([str(pathlib.Path.home()/'native_evolllama_20261115/env/bin/python'),str(root/'runner.py'),'submit'])\n")
    compile(body,'cdk17.py','exec');(ROOT/'deliverables/cdk17.py').write_text(body,encoding='utf8',newline='\n')
    report=dict(questions=9,requests=99,classes=dict(Counter(q['change'] for q in case['questions'])),source_errors_max=max(r['max_source_distance_error'] for r in checks),longest_accepted_tokens=max(r['oracle_tokens'] for r in checks),input_bound=max(r['input_bound'] for r in checks),archive_bytes=archive.stat().st_size,sha256=sha256(archive),model_generations=0)
    dump(OUT/'packet_receipt.json',report);print(json.dumps(report))

if __name__=='__main__':build()
