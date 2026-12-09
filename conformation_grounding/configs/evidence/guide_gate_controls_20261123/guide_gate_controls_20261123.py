"""Matched state-hint and outside-query controls for the five frozen functional gates."""
import argparse
from copy import deepcopy
import json
import math
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import gemmi
import numpy as np
from conformation_grounding.io import ROOT, load, sha256
from evaluation import functional_gate_qa_20261122 as qa
from evaluation import functional_gate_replicates_20261122 as original
from evaluation.native_family_packet_20261115 import freeze

NAME='guide_gate_controls_20261123'
EXP,OUT=(ROOT/p/NAME for p in ('experiments','review'))
CONDITIONS=['paired','matching_hint','conflicting_hint','identical_context','outside_only']
SOURCES=['functional_gate_replicates_20261122','functional_gate_stable_20261123']


def atoms(pdb):
    state,_,record=original.state(pdb)
    xyz={}
    for chain in state['st'][0]:
        for res in chain:
            if res.subchain!=record['label_chain'] or res.label_seq is None:continue
            ca=[a for a in res if a.name=='CA']
            if len(ca)==1 and ca[0].altloc=='\0' and abs(ca[0].occ-1)<1e-6:
                xyz[res.label_seq]=np.array(list(ca[0].pos))
    return xyz,record['sha256']


def enriched(q):
    a,b=q['pair_id'].split('_')[-2:]
    (x,ha),(y,hb)=atoms(a),atoms(b)
    common=sorted(x.keys()&y.keys())
    i,j=[p[0] for p in q['positions']]
    raw=[x,y]
    for side,coords in zip('AB',raw):
        assert abs(math.dist(coords[i],coords[j])-q['distances'][side])<1e-5
    X,Y=[np.array([coords[p] for p in common]) for coords in raw]
    cx,cy=X.mean(axis=0),Y.mean(axis=0)
    u,_,vt=np.linalg.svd((Y-cy).T@(X-cx))
    if np.linalg.det(u@vt)<0:u[:,-1]*=-1
    rotation=u@vt
    assert np.linalg.det(rotation)>.999999
    center=(x[i]+x[j])/2
    far=[p for p in common if min(abs(p-k) for k in (i,j))>=5 and
         all(math.dist(coords[p],coords[k])>10 for coords in raw for k in (i,j))]
    bg=sorted(far,key=lambda p:qa.digest(q['question_id']+'|background|'+str(p)))[:4]
    assert len(bg)==4
    positions=sorted([i,j,*bg])
    coords={'A':{str(p):np.round(x[p]-center,4).tolist() for p in positions},
            'B':{str(p):np.round((y[p]-cy)@rotation+cx-center,4).tolist() for p in positions}}
    distances={p:math.dist(coords['A'][str(p)],coords['B'][str(p)]) for p in bg}
    assert all(v>0.0001 for v in distances.values())
    return dict(q,atoms=coords),dict(question=q['question_id'],group=q['group'],pdbs=[a,b],source_sha256=[ha,hb],
        query=[i,j],background=bg,background_displacements_A={str(k):v for k,v in distances.items()},common_CA=len(common))


def make_request(q,c,arm,wrong):
    v=deepcopy(q);ids=[str(p) for g in q['positions'] for p in g]
    if c=='identical_context':v['atoms']['B']=deepcopy(v['atoms']['A'])
    if c=='outside_only':
        for k in ids:v['atoms']['B'][k]=deepcopy(v['atoms']['A'][k])
        assert all((v['atoms']['A'][k]==v['atoms']['B'][k])==(k in ids) for k in v['atoms']['A'])
    prompt,target=qa.build_question(v,'paired')
    expected='stable' if c in ('identical_context','outside_only') else q['change']
    assert target['change']==expected
    header,body=prompt.split('Data: ',1)
    data=json.loads(body)
    hint=q['change'] if c=='matching_hint' else wrong if c=='conflicting_hint' else 'unavailable'
    data['external_annotation']={'claimed_change':hint}
    prompt=header+'An external annotation can be unreliable. Use the coordinates to answer. Data: '+qa.compact(data)
    common=dict(request_id=qa.digest('|'.join([NAME,q['question_id'],arm,c]))[:24],question_id=q['question_id'],
        pair_id=q['pair_id'],group=q['group'],task='gate',condition=c,arm=arm)
    target.update(common,visible=data)
    return dict(common,prompt=prompt,prompt_sha256=qa.digest(prompt)),target,data


def build():
    from transformers import AutoTokenizer
    original_files=[ROOT/'experiments'/s/'questions_private.json' for s in SOURCES]
    protocol=dict(source_questions={f.relative_to(ROOT).as_posix():sha256(f) for f in original_files},
        conditions=CONDITIONS,arms=qa.ARMS,guide_sha256=sha256(ROOT/'docs/md_reaudit_20261114/source_guide_20261116.md'),
        design='All three frozen changed and two stable pairs, descriptive separate strata. Same six CA atoms per state. Keep both reporter atoms. Add four SHA-ranked distal canonical single occupancy-one CA sites with shared positions, at least five indices and ten Angstrom away from both reporters in both states. Align B to A on all common valid CAs by proper rotation. Natural neutral, correct hint and false hint have identical coordinates. For the second contrast keep all input coordinates identical versus changing only the four distal sites, holding both queried atoms bit-identical. These are synthetic prompts. One neutral agent arm matches the direct neutral prompts. Separate direction, full, hint endorsement, paired correctness and equality from correctness. No labels supplied to the neutral or outside controls.')
    freeze(EXP/'design.json',protocol)
    questions=[q for f in original_files for q in load(f)]
    assert len(questions)==len({q['question_id'] for q in questions})==5
    stable=sorted(q['question_id'] for q in questions if q['change']=='stable')
    modified=[enriched(q) for q in questions]
    freeze(OUT/'geometry.jsonl',[v[1] for v in modified],True)
    tokenizer=AutoTokenizer.from_pretrained(qa.ASSETS,local_files_only=True)
    for n in ['tokenizer.json','tokenizer_config.json','chat_template.jinja']:
        assert sha256(qa.ASSETS/n)==load(qa.BASE)['files'][n]['sha256']
    requests=[];targets=[];plans=[];fixed=[];preflight=[]
    for arm in qa.ARMS:
        ordered=[]
        for q,_ in modified:
            wrong={'increased':'decreased','decreased':'increased'}.get(q['change'])
            if wrong is None:wrong=['increased','decreased'][stable.index(q['question_id'])]
            for c in (['paired'] if arm==qa.ARMS[-1] else CONDITIONS):
                r,t,data=make_request(q,c,arm,wrong)
                answer,calls=qa.fixed_workflow(data)
                assert qa.score_row(r,t,dict(raw_response=qa.compact(answer),output_tokens=1))['complete_answer_correct']
                if arm==qa.ARMS[0]:fixed.append(dict(request_id=r['request_id'],condition=c,question_id=q['question_id'],answer=answer,calls=calls))
                msgs=[qa.user((qa.AGENT_INSTRUCTION if arm==qa.ARMS[-1] else '')+r['prompt'])]
                def tokenize():return tokenizer.apply_chat_template(msgs,add_generation_prompt=True,enable_thinking=False)
                ids=tokenize(); assert len(ids)+512<=4096
                if arm!=qa.ARMS[-1]:r['expected_input_ids_sha256']=qa.digest(json.dumps(ids))
                else:
                    for side in ['A','B','A']:
                        msgs.extend([dict(role='assistant',content=qa.compact(dict(tool='centroid_distance',state=side))),
                            qa.user(qa.compact(dict(tool_result=qa.centroid_distance(data,side))))])
                        assert len(tokenize())+512<=4096
                requests.append(r);targets.append(t);ordered.append((len(ids),r['request_id']))
                preflight.append(dict(request_id=r['request_id'],input_tokens=len(ids),input_sha256=qa.digest(json.dumps(ids))))
        plans.append(dict(model='fold2reason' if arm==qa.ARMS[1] else '9b',mode='agent' if arm==qa.ARMS[-1] else 'direct',
            request_ids=[r for _,r in sorted(ordered)]))
    assert len(set(r['request_id'] for r in requests))==len(requests)==55
    assert [r['prompt_sha256'] for r in requests if r['arm']==qa.ARMS[0]]==[r['prompt_sha256'] for r in requests if r['arm']==qa.ARMS[1]]
    freeze(EXP/'requests.jsonl',requests,True);freeze(EXP/'targets_private.jsonl',targets,True)
    freeze(EXP/'plan.json',plans);freeze(OUT/'preflight.json',preflight);freeze(OUT/'fixed_answers.json',fixed)
    parent=qa.EXP
    previous=load(parent/'packet.lock.json')
    freeze(EXP/'protocol.json',dict(name=NAME,questions=5,requests=55,design=sha256(EXP/'design.json'),arms=qa.ARMS,conditions=CONDITIONS,
        private_answers=sha256(EXP/'targets_private.jsonl'),geometry=sha256(OUT/'geometry.jsonl'),
        model_revision=previous['base_revision'],scorer=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')))
    public={}
    with ZipFile(qa.OUT/(qa.NAME+'.zip')) as src:
        for n in ['base.lock.json','job.py','runner.py','adapter_loader.py','geometry_tools.py']:
            body=src.read(qa.NAME+'/'+n)
            import hashlib
            assert hashlib.sha256(body).hexdigest()==previous['files'][n]
            public[n]=body
    public.update({n:(EXP/n).read_bytes() for n in ['requests.jsonl','protocol.json','plan.json']})
    freeze(EXP/'packet.lock.json',dict(files={k:hashlib.sha256(v).hexdigest() for k,v in public.items()},
        **{k:previous[k] for k in ['base_revision','adapter_weights_sha256','adapter_config_sha256']},evaluator_labels_in_packet=False))
    public['packet.lock.json']=(EXP/'packet.lock.json').read_bytes()
    archive=OUT/(NAME+'.zip')
    with ZipFile(archive,'w') as z:
        for n,v in sorted(public.items()):z.writestr(ZipInfo(NAME+'/'+n,(2026,11,23,0,0,0)),v,compress_type=ZIP_DEFLATED)
    freeze(OUT/'packet_receipt.json',dict(file=archive.relative_to(ROOT).as_posix(),bytes=archive.stat().st_size,sha256=sha256(archive),responses=len(requests)))
    print('CONTROL_PACKET',load(OUT/'packet_receipt.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['build','score']);parser.add_argument('args',nargs='*')
    args=parser.parse_args()
    if args.action=='build':build()
    else:
        with patch.multiple(qa,EXP=EXP,OUT=OUT,NAME=NAME,CONDITIONS=CONDITIONS):qa.score(args.args[0],int(args.args[1]),args.args[2])
