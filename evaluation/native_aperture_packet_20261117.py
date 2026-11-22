"""One full-chain native aperture diagnostic. Only the model-input representation changes."""
from collections import Counter
from pathlib import Path
import base64,copy,hashlib,io,json,math
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from Bio.PDB import PDBParser
import gemmi
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from conformation_grounding import release_task_recompute as geo
from evaluation.native_family_packet_20261115 import freeze
from evaluation.native_qa_applicability_20261113 import write_assembly
from evaluation.aperture_followup_packet_20261117 import oracle,remap
from evaluation.score_remaining_qa_20261113 import score_row

EXP=ROOT/'experiments/native_aperture_20261117'
OUT=ROOT/'review/native_aperture_20261117'
OLD=ROOT/'experiments/aperture512_20261116'
H=lambda s:hashlib.sha256(s.encode() if isinstance(s,str) else s).hexdigest()

def main():
    eligibility=ROOT/'review/native_aperture_eligibility_20261117/summary.json'
    ids={r['question_id'] for r in load(eligibility)['rows'] if r['eligible']}
    qs=[q for q in load(OLD/'questions_private.json') if q['question_id'] in ids]
    old=[r for r in read_jsonl(OLD/'requests.jsonl') if r['question_id'] in ids]
    paired={r['question_id']:r for r in old if r['condition']=='paired'}
    truth={r['request_id']:r for r in read_jsonl(OLD/'targets_private.jsonl')}
    assert len(ids)==len(qs)==1 and len(old)==9
    tokpath=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json';tok=Tokenizer.from_file(str(tokpath))
    qs={q['question_id']:q for q in qs};requests=[];targets=[];checks=[]
    for r,c in [(r,r['condition']) for r in old]+[(r,c) for r in paired.values() for c in ['renumber','anonymous']]:
        q=qs[r['question_id']];seq=q['sequence'];t=copy.deepcopy(truth[r['request_id']]);pref,raw=r['prompt'].split('Data: ',1)
        src=json.loads(raw);groups=truth[paired[r['question_id']]['request_id']]['states']['A']['witness']
        keys=sorted(set(sum(groups,[])));mapping={k:k for k in keys}
        if c=='renumber':mapping={k:str(int(k.split(':')[0])+100)+':CA' for k in keys}
        if c=='anonymous':mapping={k:str(i+1)+':CA' for i,k in enumerate(sorted(keys,key=lambda k:H(q['question_id']+'|'+k)))}
        shown=['S'] if c.startswith('single_') else ['A'] if c=='missing' else ['A','B']
        source=[c[-1]] if c.startswith('single_') else ['A'] if c=='missing' else ['B','A'] if c=='swapped' else ['A','A'] if c=='identical_A' else ['A','B']
        sequences=[seq for _ in shown];blocks=[];files=[];errors=[]
        for label,side in zip(shown,source):
            state=q['source_states'][side];p=ROOT/state['path'];assert sha256(p)==state['sha256'];label_chain=state['label_chain']
            doc=geo.read_cif(p)
            bb={i:{n:geo.atom(doc,label_chain,i,n)['xyz'] for n in ['N','CA','C','O']} for i in range(1,len(seq)+1)}
            ptmp=OUT/'derived_sources'/(H(state['sha256']+label_chain)[:16]+'.pdb')
            write_assembly({'chains':[{'backbone':bb,'sequence':seq}]},ptmp)
            st=gemmi.read_structure(str(ptmp));ch=st[0][0];ch.name='K' if c=='anonymous' or (c=='identical_A' and label=='B') else 'A'
            for res in ch:
                if c=='renumber':res.seqid=gemmi.SeqId(res.seqid.num+100,' ')
                if c=='se3':
                    for at in res:
                        x,y,z=at.pos;at.pos=gemmi.Position(-y+11,x-7,z+3)
            byt=st.make_pdb_string().encode();fn='inputs/'+H(byt)[:24]+'.pdb';f=EXP/fn;f.parent.mkdir(parents=True,exist_ok=True)
            if f.exists():assert f.read_bytes()==byt
            else:f.write_bytes(byt)
            bio=PDBParser(QUIET=True).get_structure('s',str(f))[0][ch.name];assert len(bio)==len(seq) and all(len(x)==4 for x in bio)
            centers=[]
            for patch in groups:
                coords=[bio[int(k.split(':')[0])+(100 if c=='renumber' else 0)]['CA'].get_coord().tolist() for k in patch]
                centers.append([sum(col)/len(coords) for col in zip(*coords)])
            err=abs(math.dist(*centers)-q['distances'][side]);assert err<.002;errors.append(err)
            if c not in ['sequence','facts']:files.append(dict(path=fn,sha256=H(byt)))
            blocks.append(dict(state=label,sequence_rows=[1,len(seq)],pdb_chain=ch.name,pdb_number_of_first_row=101 if c=='renumber' else 1))
        public=dict(blocks_in_order=blocks,query_patches=remap(groups,mapping),structural_evidence=bool(files))
        if c=='anonymous':public['atom_identifier_to_sequence_row']={mapping[k]:int(k.split(':')[0]) for k in keys}
        if c=='facts':public['measured_facts']=src
        if c=='missing':public['missing_states']=['B']
        note=' Each block is the entire target chain in sequence order. Atom identifiers give the PDB residue number followed by :CA, except where an explicit identifier-to-row map is supplied. '
        if c=='sequence':note+='Only matched sequence embeddings are supplied. '
        if c=='facts':note+='Use the supplied measured facts; no native structural embeddings are supplied. '
        prompt=pref+note+'Data: '+json.dumps(public,separators=(',',':'))
        meta=dict(request_id=H('native_aperture_20261117|'+q['question_id']+'|'+c)[:24],question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task='gate',condition=c,shard=0)
        rr=dict(**meta,prompt=prompt,prompt_sha256=H(prompt),pdb_files=files,sequences=sequences,sequence_sha256=[H(s) for s in sequences],projection_fusion=bool(files),chain_count=1)
        t.update(meta);t=remap(t,mapping)
        answer=json.dumps(oracle(t));assert score_row(rr,t,dict(raw_response=answer,output_tokens=1))['complete_answer_correct']
        count=len(tok.encode(answer,add_special_tokens=False).ids);bound=len(tok.encode(prompt,add_special_tokens=False).ids)+sum(map(len,sequences))+128
        assert count+1<=512 and bound+512<=4096
        requests.append(rr);targets.append(t);checks.append(dict(request_id=rr['request_id'],source_request=r['request_id'],oracle_tokens=count,input_length_bound=bound,pdb_roundtrip_centroid_errors=errors))
    assert [r['prompt'] for r in requests if r['condition']=='single_A']==[r['prompt'] for r in requests if r['condition']=='single_B']
    assert len(set(r['request_id'] for r in requests))==11
    for f,v,lines in [('requests.jsonl',requests,True),('targets_private.jsonl',targets,True),('preflight.json',checks,False)]:freeze(EXP/f,v,lines)
    oldrunner=ROOT/'cluster/native_extension_cpu_20261117.py';runner=OUT/'runner.py'
    code=oldrunner.read_text(encoding='utf8').replace('max_new_tokens=256','max_new_tokens=512').replace('len(ids)<=256','len(ids)<=512').replace('width<=4096','width+512<=4096').replace("'--array=0-2'","'--array=0-0'").replace('pb_native_extension_20261117','pb_native_aperture')
    compile(code,'runner.py','exec');runner.write_text(code,encoding='utf8',newline='\n')
    proto=dict(scope='Native single-target-chain diagnostic on every eligible member of the frozen eight aperture QA. Not a new multichain family, blind pocket, functional gate, or independent 8-question result.',conditions=[r['condition'] for r in requests],eligible_questions=len(qs),parent_questions=8,requests_per_shard={'0':11},max_new_tokens=512,max_input_tokens=4096,seed=20261115,evaluation='Frozen gate scorer; distance tolerance 0.5 A. All 11 rows retained, no output repair. Actual generation token-limit indicator uses 512.',label_files_local_only=True,selection_sha256=sha256(eligibility),preflight_sha256=sha256(EXP/'preflight.json'),scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),parent_runner_sha256=sha256(oldrunner),runner_sha256=sha256(runner),builder_sha256=sha256(__file__),target_sha256=sha256(EXP/'targets_private.jsonl'),tokenizer_sha256=sha256(tokpath))
    freeze(EXP/'protocol.json',proto)
    payload={EXP/'requests.jsonl':'requests.jsonl',EXP/'protocol.json':'protocol.json',runner:'runner.py',ROOT/'cluster/evolllama_native_cpu_v2_20261115.py':'shared_loader.py',ROOT/'experiments/evolllama_native_20261115/model_manifest.json':'model_manifest.json'}
    for r in requests:
        for f in r['pdb_files']:payload[EXP/f['path']]=f['path']
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for p,n in payload.items()}));payload[EXP/'packet.lock.json']='packet.lock.json'
    archive=ROOT/'deliverables/native_aperture_20261117.zip'
    with ZipFile(archive,'w') as z:
        for p,n in sorted(payload.items(),key=lambda item:item[1]):
            info=ZipInfo(n,date_time=(2026,11,17,0,0,0));info.compress_type=ZIP_DEFLATED;z.writestr(info,p.read_bytes())
    code='import base64,hashlib,io,pathlib,zipfile,subprocess\n'+'b=base64.b64decode('+repr(base64.b64encode(archive.read_bytes()).decode())+')\n'+'assert hashlib.sha256(b).hexdigest()=='+repr(sha256(archive))+'\n'+"p=pathlib.Path.home()/'native_aperture_20261117';p.mkdir(exist_ok=True)\n"
    code+='z=zipfile.ZipFile(io.BytesIO(b));assert z.testzip() is None and sorted(z.namelist())=='+repr(sorted(payload.values()))+'\n'
    code+='for n in z.namelist():\n q=p/n\n if q.exists():assert q.read_bytes()==z.read(n),n\n else:q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(z.read(n))\n'+"subprocess.check_call([str(pathlib.Path.home()/'native_evolllama_20261115/env/bin/python'),str(p/'runner.py'),'submit'])\n"
    compile(code,'na17.py','exec');(ROOT/'deliverables/na17.py').write_text(code,encoding='utf8',newline='\n')
    print(json.dumps(dict(requests=len(requests),oracle_max=max(c['oracle_tokens'] for c in checks),input_bound=max(c['input_length_bound'] for c in checks),archive_bytes=archive.stat().st_size,sha256=sha256(archive))))

if __name__=='__main__':main()
