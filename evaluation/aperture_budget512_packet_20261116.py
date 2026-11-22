"""A separate output-budget correction; preserve every original input and batch."""
import base64
import json
from zipfile import ZipFile,ZIP_DEFLATED
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.score_remaining_qa_20261113 import score_row

PARENT=ROOT/'experiments/aperture_distance_20261116'
EXP=ROOT/'experiments/aperture512_20261116'
OUT=ROOT/'review/aperture512_20261116'


def main():
    old=ROOT/'cluster/aperture_distance_cpu_20261116.py'
    code=old.read_text(encoding='utf-8')
    def replace(a,b):
        nonlocal code
        assert code.count(a)==1,(a,code.count(a))
        code=code.replace(a,b)
    replace('NAME="pb_aperture_distance_20261116"','NAME="pb_aperture512_20261116"')
    start=code.index('def export():');end=code.index('\n\ndef run():',start)
    code=code[:start]+'''def export():
    shard=int(os.environ["SLURM_ARRAY_TASK_ID"])
    out=ROOT/"results"/str(shard);dst=ROOT/("aperture512_shard_"+str(shard)+".zip");tmp=dst.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*.json")):z.write(p,p.relative_to(ROOT).as_posix())
        for name in ("submission.json","packet.lock.json"):
            if (ROOT/name).exists():z.write(ROOT/name,name)
    tmp.replace(dst)
'''+code[end:]
    replace('out=ROOT/"results";out.mkdir(exist_ok=True)',
            'shard=int(os.environ["SLURM_ARRAY_TASK_ID"]);assert shard in range(3)\n    out=ROOT/"results"/str(shard);out.mkdir(exist_ok=True,parents=True)')
    replace('max_new_tokens=256,batch=8)','max_new_tokens=512,batch=8,shard=shard)')
    replace('if f.exists():assert load(f)["prompt_sha256"]==r["prompt_sha256"];continue',
            'assert not f.exists(),"No implicit resume or overwrite of an existing response"')
    replace('t0=time.time()\n    for k in range(0,len(ready),8):\n        group=ready[k:k+8];width=max(t["input_ids"].shape[1] for _,t,_ in group)',
            'batches=[ready[k:k+8] for k in range(0,len(ready),8)]\n    selected=[b for i,b in enumerate(batches) if i%3==shard]\n    assigned=[r["request_id"] for b in selected for r,_,_ in b]\n    assert len(assigned)==24\n    cfg["assigned_request_ids"]=assigned;save(out/"runtime.json",cfg)\n    t0=time.time()\n    for group in selected:\n        width=max(t["input_ids"].shape[1] for _,t,_ in group)')
    replace('do_sample=False,max_new_tokens=256','do_sample=False,max_new_tokens=512')
    replace('"/",len(rows),"elapsed"','"/",len(assigned),"elapsed"')
    replace('dict(job=job,requests=len(rows),actual_files=len(list(response.glob("*.json")))))',
            'dict(job=job,shard=shard,requests=len(assigned),actual_files=len(list(response.glob("*.json"))),assigned_request_ids=assigned))')
    replace('"--cpus-per-task=32"','"--array=0-2","--cpus-per-task=32"')
    replace('"--output="+str(ROOT/"slurm.%j.log")','"--output="+str(ROOT/"slurm.%A_%a.log")')
    compile(code,'runner.py','exec')
    runner=ROOT/'cluster/aperture512_cpu_20261116.py'
    if runner.exists():assert runner.read_text(encoding='utf-8')==code
    else:runner.write_text(code,encoding='utf-8',newline='\n')
    EXP.mkdir(parents=True,exist_ok=True)
    for name in ['requests.jsonl','targets_private.jsonl','questions_private.json','family_components.json']:
        target=EXP/name;data=(PARENT/name).read_bytes()
        if target.exists():assert target.read_bytes()==data
        else:target.write_bytes(data)
    tokpath=ROOT/'resources/qwen35_27b_20261027/tokenizer.json';tok=Tokenizer.from_file(str(tokpath))
    reqs={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')};lengths=[]
    for t in read_jsonl(EXP/'targets_private.jsonl'):
        a={}
        for s in ([t['side']] if t['side'] else ['A','B']):
            suf='' if t['side'] else '_'+s;absent=t['condition']=='sequence' or (t['condition']=='missing' and s=='B')
            a['distance'+suf]=None if absent else t['states'][s]['distance'];a['witness'+suf]=None if absent else t['states'][s]['witness']
        if not t['side']:a['change']='insufficient_evidence' if t['insufficient'] else t['change']
        answer=json.dumps(a)
        assert score_row(reqs[t['request_id']],t,dict(raw_response=answer,output_tokens=1))['complete_answer_correct']
        n=len(tok.encode(answer,add_special_tokens=False).ids);assert n+1<=512
        lengths.append(dict(request_id=t['request_id'],default_spaced_full_precision_oracle_tokens=n))
    p=load(PARENT/'protocol.json')
    p.update(max_new_tokens=512,correction='Separate full72 same-input rerun after detecting an inadequate256-token evidence budget. Original results retained. No prompt, label, threshold or sample changes.',
        parent_protocol_sha256=sha256(PARENT/'protocol.json'),parent_requests_sha256=sha256(PARENT/'requests.jsonl'),
        parent_runner_sha256=sha256(old),batch_assignment='Build identical original task/input-length/request-ID order and batches of8. Assign original batch indices modulo3 to array tasks. Each task24 requests. No per-question or per-output selection.',
        output_budget_check=dict(default_full_precision_spaced_oracle_max=max(r['default_spaced_full_precision_oracle_tokens'] for r in lengths),EOS_reserved=True,all72_fit=True),
        original256_results_overwritten=False,script_sha256=sha256(__file__))
    freeze(EXP/'protocol.json',p)
    freeze(EXP/'packet.lock.json',dict(base_revision=p['base_revision'],requests_sha256=sha256(EXP/'requests.jsonl'),runner_sha256=sha256(runner),protocol_sha256=sha256(EXP/'protocol.json'),evaluator_labels_in_packet=False))
    dump(OUT/'answer_length_preflight.json',dict(passed=True,oracle_cases=72,output_limit=512,max_default_spaced_full_precision_tokens=max(r['default_spaced_full_precision_oracle_tokens'] for r in lengths),tokenizer_sha256=sha256(tokpath),rows=lengths))
    base=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
    archive=ROOT/'deliverables/aperture512_20261116.zip'
    payload={runner:'runner.py',EXP/'requests.jsonl':'requests.jsonl',EXP/'protocol.json':'protocol.json',EXP/'packet.lock.json':'packet.lock.json',base:'base.lock.json'}
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for f,n in payload.items():z.write(f,n)
    b=archive.read_bytes()
    installer=('import base64,hashlib,io,pathlib,zipfile,subprocess\n'
        +'b=base64.b64decode('+repr(base64.b64encode(b).decode())+')\n'
        +'assert hashlib.sha256(b).hexdigest()=='+repr(sha256(archive))+'\n'
        +"p=pathlib.Path.home()/'aperture512_20261116';p.mkdir(exist_ok=True)\n"
        +'z=zipfile.ZipFile(io.BytesIO(b));assert set(z.namelist())=='+repr(set(payload.values()))+'\n'
        +'for n in z.namelist():\n q=p/n\n if q.exists():assert q.read_bytes()==z.read(n)\n else:q.write_bytes(z.read(n))\n'
        +"if not (p/'submission.json').exists():subprocess.check_call([str(pathlib.Path.home()/'proteinvlm_smoke/.venv/bin/python'),str(p/'runner.py'),'submit'])\n"
        +"else:print('ALREADY_SUBMITTED')\n")
    (ROOT/'deliverables/ab.py').write_text(installer,encoding='utf-8',newline='\n')
    print(dict(requests=72,shards=3,each=24,all_prompts_byte_identical=True,max_oracle_tokens=p['output_budget_check']['default_full_precision_spaced_oracle_max'],bytes=len(b),sha256=sha256(archive)))


if __name__=='__main__':main()
