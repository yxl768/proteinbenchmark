"""Freeze Qwen3.5-9B direct QA on the seven additional natural aperture cases."""
import base64,copy,hashlib,json,math
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from transformers import AutoTokenizer
from conformation_grounding.io import ROOT,dump,load,sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation.remaining_qa_packet_20261111 import build_question,compact
from evaluation.aperture_followup_packet_20261117 import remap,oracle,digest
from evaluation.score_remaining_qa_20261113 import score_row

OUT=ROOT/'review/cryptobank_aperture_20261118'
EXP=ROOT/'experiments/cryptobank_aperture_qa_20261118'
CONDITIONS=['single_A','single_B','paired','facts','swapped','se3','sequence','missing','identical_A','renumber','anonymous']
def run():
    source=ROOT/'experiments/cryptobank_aperture_20261118/questions_private.json'
    qs=load(source);assert len(qs)==7
    base=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json';weights=load(base)
    assets=ROOT/'resources/qwen35_27b_20261027'
    for k in ('tokenizer.json','tokenizer_config.json','chat_template.jinja'):assert sha256(assets/k)==weights['files'][k]['sha256']
    tok=AutoTokenizer.from_pretrained(assets,local_files_only=True)
    requests=[];targets=[];checks=[]
    for q0 in qs:
        for c in CONDITIONS:
            q=copy.deepcopy(q0)
            if c=='identical_A':q['atoms']['B']=copy.deepcopy(q['atoms']['A'])
            text,t=build_question(q,'paired' if c in ['identical_A','renumber','anonymous'] else c)
            head,payload=text.split('Data: ',1);data=json.loads(payload)
            if c.startswith('single_'):
                head=head.replace('Set delta=distance_B-distance_A. change must be exactly increased if delta>0.5, decreased if delta< -0.5, or stable otherwise. ','')
            if c=='sequence':
                data=dict(sequences={'protein':q['sequence']},query_patches=[[str(i)+':CA' for i in p] for p in q['positions']]);t['visible']=data
            if c in ('renumber','anonymous'):
                keys=sorted(data['A']['coordinates'],key=lambda x:digest(q['question_id']+'|'+x))
                m={k:(str(int(k.split(':')[0])+100) if c=='renumber' else str(i+1))+':CA' for i,k in enumerate(keys)}
                data=remap(data,m);t=remap(t,m)
            prompt=head+'Data: '+compact(data);meta=dict(request_id=digest(EXP.name+'|'+q['question_id']+'|'+c)[:24],question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task='gate',condition=c)
            if c=='paired':assert t['change']==q['change']
            t.update(meta);ids=tok.apply_chat_template([dict(role='user',content=[dict(type='text',text=prompt)])],add_generation_prompt=True,enable_thinking=False)
            req=dict(**meta,prompt=prompt,prompt_sha256=digest(prompt),expected_input_ids_sha256=digest(json.dumps(ids)))
            answer=compact(oracle(t));passed=score_row(req,t,dict(raw_response=answer,output_tokens=1));assert passed['complete_answer_correct']
            checks.append(dict(request_id=req['request_id'],oracle_tokens=len(tok.encode(answer,add_special_tokens=False)),input_tokens=len(ids),expected_input_ids_sha256=req['expected_input_ids_sha256']))
            targets.append(t);requests.append(req)
    assert len(requests)==len({r['request_id'] for r in requests})==77
    budget=max(512,256*math.ceil((max(r['oracle_tokens'] for r in checks)+1)/256))
    assert all(r['input_tokens']+budget<=4096 for r in checks)
    freeze(EXP/'requests.jsonl',requests,True);freeze(EXP/'targets_private.jsonl',targets,True);freeze(OUT/'qa_preflight.json',checks)
    parent=ROOT/'cluster/aperture_distance_cpu_20261116.py';txt=parent.read_text(encoding='utf8')
    for old,new in [('pb_aperture_distance_20261116','pb_gate_cryptobank'),('max_new_tokens=256','max_new_tokens='+str(budget)),('aperture_distance_results.zip','gate_results.zip'),('--cpus-per-task=32','--cpus-per-task=24'),('--mem=96G','--mem=64G')]:
        assert old in txt;txt=txt.replace(old,new)
    anchor='assert tokens["input_ids"].shape[1]<=4096'
    assert anchor in txt
    txt=txt.replace(anchor,anchor+'\n        assert hashlib.sha256(json.dumps(tokens["input_ids"][0].tolist()).encode()).hexdigest()==r["expected_input_ids_sha256"]')
    runner=OUT/'runner.py';runner.write_text(txt,encoding='utf8',newline='\n')
    proto=dict(questions=7,families=4,requests=77,conditions=CONDITIONS,source_sha256=sha256(source),target_sha256=sha256(EXP/'targets_private.jsonl'),scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),parent_runner_sha256=sha256(parent),max_new_tokens=budget,max_input_tokens=4096,device='cpu',model='Qwen3.5-9B',base_revision=weights['revision'] if 'revision' in weights else load(ROOT/'experiments/aperture_distance_20261116/packet.lock.json')['base_revision'],batch=8,do_sample=False,questions_per_change=load(OUT/'summary.json')['by_change'],scope='New geometric aperture panel, independent of the preceding six groups under the deposited CATH/Pfam and MMseqs graph. Not a strict-pocket or literature-validated functional gate panel. Reference-shape preprocessing and measured facts identical to the original aperture scoring contract.')
    freeze(EXP/'protocol.json',proto)
    freeze(EXP/'packet.lock.json',dict(base_revision=proto['base_revision'],runner_sha256=sha256(runner),requests_sha256=sha256(EXP/'requests.jsonl'),protocol_sha256=sha256(EXP/'protocol.json'),base_lock_sha256=sha256(base)))
    files={'runner.py':runner,'requests.jsonl':EXP/'requests.jsonl','protocol.json':EXP/'protocol.json','packet.lock.json':EXP/'packet.lock.json','base.lock.json':base}
    arc=ROOT/'deliverables/cryptobank_aperture_qa_20261118.zip'
    with ZipFile(arc,'w') as z:
        for n,p in sorted(files.items()):
            z.writestr(ZipInfo(n,(2026,11,18,0,0,0)),p.read_bytes(),compress_type=ZIP_DEFLATED)
    code="import base64,hashlib,io,pathlib,subprocess,zipfile\n"+'raw=base64.b64decode('+repr(base64.b64encode(arc.read_bytes()).decode())+')\nassert hashlib.sha256(raw).hexdigest()=='+repr(sha256(arc))+'\n'
    code+="root=pathlib.Path.home()/'cryptobank_aperture_qa_20261118';root.mkdir(exist_ok=True)\nz=zipfile.ZipFile(io.BytesIO(raw))\n"
    code+='assert set(z.namelist())==set('+repr(sorted(files))+')\n'
    code+="for n in z.namelist():\n p=root/n\n if p.exists():assert p.read_bytes()==z.read(n),n\n else:p.write_bytes(z.read(n))\n"
    code+="if not (root/'submission.json').exists():subprocess.check_call([str(pathlib.Path.home()/'proteinvlm_smoke/.venv/bin/python'),str(root/'runner.py'),'submit'])\nelse:print('ALREADY_SUBMITTED',(root/'submission.json').read_text())\n"
    compile(code,'ca18.py','exec');(ROOT/'deliverables/ca18.py').write_text(code,encoding='utf8',newline='\n')
    report=dict(questions=7,requests=77,conditions=CONDITIONS,oracle_tokens_max=max(c['oracle_tokens'] for c in checks),input_tokens_max=max(c['input_tokens'] for c in checks),output_budget=budget,sha256=sha256(arc),bytes=arc.stat().st_size)
    dump(OUT/'packet_receipt.json',report);print(report)
if __name__=='__main__':run()
