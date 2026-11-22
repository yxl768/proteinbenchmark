"""Freeze same-question coordinate QA on separately audited aperture distances."""
import base64
import copy
import json
from zipfile import ZipFile,ZIP_DEFLATED
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,dump,sha256,write_jsonl,read_jsonl
from evaluation.aperture_distance_screen_20261116 import EXP,OUT,digest
from evaluation.remaining_qa_packet_20261111 import build_question,geometry,compact
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.score_remaining_qa_20261113 import score_row


def main():
    qs=load(EXP/'questions_private.json');assert len(qs)==8
    conditions=['single_A','single_B','paired','facts','swapped','se3','sequence','missing','identical_A']
    reqs=[];targets=[];maximum=0
    base=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
    tokpath=ROOT/'resources/qwen35_27b_20261027/tokenizer.json'
    assert sha256(tokpath)==load(base)['files']['tokenizer.json']['sha256']
    tokenizer=Tokenizer.from_file(str(tokpath))
    for source in qs:
        for side in ['A','B']:assert abs(geometry(source,side)[1]-source['distances'][side])<.002
        for c in conditions:
            q=copy.deepcopy(source)
            if c=='identical_A':q['atoms']['B']=copy.deepcopy(q['atoms']['A'])
            prompt,t=build_question(q,'paired' if c=='identical_A' else c)
            if c.startswith('single_'):
                prompt=prompt.replace('Set delta=distance_B-distance_A. change must be exactly increased if delta>0.5, decreased if delta< -0.5, or stable otherwise. ','')
            if c=='sequence':
                # Preserve the query, unlike historical sequence-only messages which dropped it.
                data={'sequences':{'protein':q['sequence']},'query_patches':[[str(p)+':CA' for p in g] for g in q['positions']]}
                prompt=prompt.split('Data: ',1)[0]+'Data: '+compact(data);t['visible']=data
            n=len(tokenizer.encode(prompt,add_special_tokens=False).ids);assert n+40<=4096
            maximum=max(maximum,n)
            meta=dict(request_id=digest('aperture_distance_20261116|'+q['question_id']+'|'+c)[:24],question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task='gate',condition=c)
            req=dict(meta,prompt=prompt,prompt_sha256=digest(prompt));target=dict(meta,**t)
            reqs.append(req);targets.append(target)
            a={}
            for side in ([target['side']] if target['side'] else ['A','B']):
                suf='' if target['side'] else '_'+side;absent=c=='sequence' or c=='missing' and side=='B'
                a['distance'+suf]=None if absent else target['states'][side]['distance']
                a['witness'+suf]=None if absent else target['states'][side]['witness']
            if not target['side']:a['change']='insufficient_evidence' if target['insufficient'] else target['change']
            assert score_row(req,target,dict(raw_response=json.dumps(a),output_tokens=1))['complete_answer_correct']
        singles=[r for r in reqs if r['question_id']==source['question_id'] and r['condition'].startswith('single_')]
        assert singles[0]['prompt'].split('Data: ')[0]==singles[1]['prompt'].split('Data: ')[0]
    assert len(reqs)==72 and len({r['prompt_sha256'] for r in reqs if r['condition']=='sequence'})==8
    for name,rows in [('requests.jsonl',reqs),('targets_private.jsonl',targets)]:
        p=EXP/name
        if p.exists():assert read_jsonl(p)==rows
        else:write_jsonl(p,rows)
    protocol=dict(date='2026-11-16',model='Qwen3.5-9B',base_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',requests=72,questions=8,groups=6,conditions=conditions,
        natural_stable_questions=6,changed_questions=2,strict_pocket_composite_questions=0,
        scope='Separate geometric aperture centroid distance. Previous geometry inspected; no claim of untouched blind labels, strict opening, or literature-validated functional gating.',
        selection='All8 selected frozen questions; no response-based filtering or prompt tuning.',
        sequence='Every query retains its patch membership; same exact sequence for both states, no coordinate evidence.',
        single='Independent A/B calls; same question wording with only one state coordinate table, no state name in Data.',
        identical='Artificial A/A control, separate from six natural stable cases.',
        screen_protocol_sha256=sha256(EXP/'screen_protocol.json'),questions_sha256=sha256(EXP/'questions_private.json'),family_components_sha256=sha256(EXP/'family_components.json'),
        targets_private_sha256=sha256(EXP/'targets_private.jsonl'),scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),
        max_input_tokens=4096,max_new_tokens=256,dtype='float32',device='cpu',batch=8,do_sample=False,training=False,output_repair=False,
        script_sha256=sha256(__file__))
    freeze(EXP/'protocol.json',protocol)
    runner=ROOT/'cluster/aperture_distance_cpu_20261116.py'
    freeze(EXP/'packet.lock.json',dict(base_revision=protocol['base_revision'],requests_sha256=sha256(EXP/'requests.jsonl'),runner_sha256=sha256(runner),protocol_sha256=sha256(EXP/'protocol.json'),evaluator_labels_in_packet=False))
    payload={runner:'runner.py',EXP/'requests.jsonl':'requests.jsonl',EXP/'protocol.json':'protocol.json',EXP/'packet.lock.json':'packet.lock.json',base:'base.lock.json'}
    archive=ROOT/'deliverables/aperture_distance_20261116.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for f,n in payload.items():z.write(f,n)
    raw=archive.read_bytes()
    code=('import base64,hashlib,io,pathlib,zipfile,subprocess\n'
          +'b=base64.b64decode('+repr(base64.b64encode(raw).decode())+')\n'
          +'assert hashlib.sha256(b).hexdigest()=='+repr(sha256(archive))+'\n'
          +"p=pathlib.Path.home()/'aperture_distance_20261116';p.mkdir(exist_ok=True)\n"
          +'z=zipfile.ZipFile(io.BytesIO(b));assert set(z.namelist())=='+repr(set(payload.values()))+'\n'
          +'for n in z.namelist():\n q=p/n\n if q.exists():assert q.read_bytes()==z.read(n)\n else:q.write_bytes(z.read(n))\n'
          +"if not (p/'submission.json').exists():subprocess.check_call([str(pathlib.Path.home()/'proteinvlm_smoke/.venv/bin/python'),str(p/'runner.py'),'submit'])\n"
          +"else:print('ALREADY_SUBMITTED')\n")
    (ROOT/'deliverables/az.py').write_text(code,encoding='utf-8',newline='\n')
    dump(OUT/'packet_preflight.json',dict(passed=True,oracle_cases=72,sequence_unique_prompts=8,max_prompt_tokens_without_chat=maximum,archive_bytes=len(raw),archive_sha256=sha256(archive)))
    print('APERTURE_PACKET',72,'max_tokens',maximum,'bytes',len(raw),'sha256',sha256(archive))


if __name__=='__main__':main()
