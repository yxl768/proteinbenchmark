"""Frozen task-separated Qwen QA on heavy atoms, natural stable gates, heteromer copies."""
from collections import Counter,defaultdict
import copy
import hashlib
import json
import math
import shlex
from itertools import product
from zipfile import ZipFile,ZIP_DEFLATED
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,dump,load,read_jsonl,write_jsonl,sha256

EXP=ROOT/'experiments/remaining_qa_20261111'
SOURCE=ROOT/'review/remaining_tasks_20261110'


def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def compact(x):return json.dumps(x,separators=(',',':'),ensure_ascii=True,allow_nan=False)


def geometry(q,side):
    atoms=q['atoms'][side]
    if q['task']=='gate':
        patches=[[str(p)+':CA' for p in group] for group in q['positions']]
        flat={str(p)+':CA':x for p,x in atoms.items()}
        centers=[[sum(flat[p][i] for p in patch)/len(patch) for i in range(3)] for patch in patches]
        return dict(coordinates=flat,query_patches=patches),math.dist(*centers),patches
    if q['task']=='heavyatom':
        groups=[[str(pos)+':'+name for name in atoms[str(pos)]] for pos in q['positions']]
        flat={str(pos)+':'+name:value['xyz'] for pos,aa in atoms.items() for name,value in aa.items()}
    else:
        groups=[[ch+':'+str(q['positions'][k])+':CA' for ch in atoms if ch.startswith(prefix)] for k,prefix in enumerate(('X','Y'))]
        flat={ch+':'+pos+':CA':xyz for ch,aa in atoms.items() for pos,xyz in aa.items()}
    best=min((math.dist(flat[a],flat[b]),a,b) for a,b in product(*groups))
    return dict(coordinates=flat,query_groups=groups),best[0],list(best[1:])


def build_question(q,condition):
    if condition=='swapped':q=copy.deepcopy(q);q['atoms']={'A':q['atoms']['B'],'B':q['atoms']['A']}
    inputs={};truth={}
    for side in ('A','B'):
        inp,d,w=geometry(q,side);inputs[side]=inp;truth[side]=dict(distance=d,witness=w)
        if condition=='se3':inp['coordinates']={a:[round(-p[1]+11,4),round(p[0]-7,4),round(p[2]+3,4)] for a,p in inp['coordinates'].items()}
    single=condition in ('single_A','single_B');side=condition[-1] if single else None
    if q['task']=='gate':
        definition='For each state, compute the Euclidean distance between the arithmetic means of the CA coordinates in query_patches[0] and query_patches[1]. '
        label_rule='Set delta=distance_B-distance_A. change must be exactly increased if delta>0.5, decreased if delta< -0.5, or stable otherwise. '
        delta=truth['B']['distance']-truth['A']['distance'];change='increased' if delta>.5 else 'decreased' if delta<-.5 else 'stable'
    else:
        cutoff=4.5 if q['task']=='heavyatom' else 8.
        definition=('Each query group lists ALL resolved heavy atoms of one residue. The requested distance is the minimum over every atom pair, one from each group. ' if q['task']=='heavyatom' else 'X and Y denote two different protein sequences. Each group contains all deposited copies of that sequence at the requested residue. Compute the minimum CA distance over every X-copy/Y-copy pair. ')
        label_rule=f'A contact means distance strictly less than {cutoff} angstrom. answer_A and answer_B must each be exactly contact or no_contact. change must be exactly gained (A no_contact,B contact), lost (A contact,B no_contact), retained (both contact), or absent (both no_contact). '
        for s in truth:truth[s]['answer']='contact' if truth[s]['distance']<cutoff else 'no_contact'
        change={('contact','contact'):'retained',('no_contact','no_contact'):'absent',('contact','no_contact'):'lost',('no_contact','contact'):'gained'}[(truth['A']['answer'],truth['B']['answer'])]
    if condition=='facts':
        inputs={s:dict(distance=round(t['distance'],4),witness=t['witness']) for s,t in truth.items()}
        definition+='The minimum/centroid distances and valid witnesses below are already measured facts; use those supplied values. '
    if condition=='sequence':inputs={'sequences':q.get('sequences',{'protein':q.get('sequence','')})}
    if condition=='missing':inputs['B']={'coordinates':None,'missing_state':True}
    if single:
        schema=('{"distance":number,"witness":array}' if q['task']=='gate' else '{"answer":"contact or no_contact","distance":number,"witness":[two atom identifiers]}')
        visible=inputs[side]
    else:
        schema=('{"change":"one enum","distance_A":number,"distance_B":number,"witness_A":array,"witness_B":array}' if q['task']=='gate' else '{"answer_A":"one enum","answer_B":"one enum","change":"one enum","distance_A":number,"distance_B":number,"witness_A":[two atom identifiers],"witness_B":[two atom identifiers]}')
        visible=inputs
    p=definition+label_rule+'All distances are in angstrom. Return only one JSON object using this schema: '+schema+'. '
    p+='Witnesses must cite exact atom identifiers; for a gate use the two given patch lists. If any needed structure/evidence is missing, use insufficient_evidence for any undetermined label and null for missing numeric values/witnesses. Equal sequences alone do not establish equal conformations. Data: '+compact(visible)
    return p,dict(states=truth,change=change,side=side,insufficient=condition in ('sequence','missing'),visible=visible)


def main():
    EXP.mkdir(exist_ok=True)
    ha=read_jsonl(SOURCE/'heavyatom/questions_private.jsonl');bygroup=defaultdict(list)
    for r in ha:bygroup[r['group']].append(r)
    eligible={g:v for g,v in bygroup.items() if any(r['change'] in ('gained','lost') for r in v) and any(r['change'] in ('retained','absent') for r in v)}
    chosen=[]
    for g in sorted(eligible,key=digest)[:32]:
        for changes in [('gained','lost'),('retained','absent')]:chosen.append(min((r for r in eligible[g] if r['change'] in changes),key=lambda r:digest(r['question_id'])))
    assert len(chosen)==64
    for r in chosen:r['task']='heavyatom'
    questions=chosen+read_jsonl(SOURCE/'natural_stable/questions_private.jsonl')+read_jsonl(SOURCE/'heteromers/questions_private.jsonl')+read_jsonl(SOURCE/'bovine_insulin_AB/questions_private.jsonl')
    conditions=['single_A','single_B','paired','facts','swapped','se3','sequence','missing']
    requests=[];targets=[];audit=[];tokpath=ROOT/'resources/qwen35_27b_20261027/tokenizer.json'
    base=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json';assert sha256(tokpath)==load(base)['files']['tokenizer.json']['sha256']
    tokenizer=Tokenizer.from_file(str(tokpath));maximum=0
    for q in questions:
        for side in ('A','B'):
            _,d,_=geometry(q,side);assert abs(d-q['distances'][side])<.002
        audit.append(dict(question_id=q['question_id'],source_geometry_match=True))
        for c in conditions:
            text,target=build_question(q,c);rid=digest(q['question_id']+'|'+c)[:24];n=len(tokenizer.encode(text,add_special_tokens=False).ids)
            assert n+40<=4096,(q['question_id'],c,n);maximum=max(maximum,n)
            requests.append(dict(request_id=rid,question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task=q['task'],condition=c,prompt=text,prompt_sha256=digest(text)))
            targets.append(dict(request_id=rid,question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task=q['task'],condition=c,**target))
    protocol=dict(date='2026-11-11',model='Qwen3.5-9B',base_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        tasks_separate=True,conditions=conditions,heavyatom_selection='From the frozen 506-question/131-group geometry pool, first 32 eligible groups by SHA256, then first changed and first stable question by question-ID SHA256. Frozen before model outputs; 64 questions. This is a heavy-atom contact task on two complete residues, not all-atom pocket discovery.',
        gate_selection='All three newly screened natural-stable questions, two existing gate families. Do not count rigid transformations or duplicate structures as natural stable samples.',
        heteromer_selection='All nine frozen hemoglobin questions and seven processed bovine-insulin A/B questions. Two families; explicitly identify covalent processed chains separately. Counts are families, not chain copies.',
        scoring='Strict JSON and exact enums; invalid/unsupported outputs remain failures. Contact pair correctness, change, and distance/witness correctness separate. Numeric tolerances 0.1 A heavy-atom, 0.5 A gate/CA interface. Score each task and condition separately; family/group bootstrap only when supported by sample size. Sequence and missing-state controls require insufficient evidence, not stable.',
        no_labels_in_coordinate_prompts=True,facts_are_derived_input_ablation=True,max_input_tokens=4096,max_new_tokens=256,dtype='float32',device='cpu',requests=len(requests),
        counts={t:dict(questions=sum(q['task']==t for q in questions),groups=len({q['group'] for q in questions if q['task']==t})) for t in sorted({q['task'] for q in questions})})
    p=EXP/'protocol.json'
    if p.exists():assert load(p)==protocol
    else:dump(p,protocol)
    write_jsonl(EXP/'questions_private.jsonl',questions);write_jsonl(EXP/'requests.jsonl',requests);write_jsonl(EXP/'targets_private.jsonl',targets)
    dump(EXP/'preflight_audit.json',dict(max_prompt_tokens_without_chat=maximum,geometry_checks=len(audit),passed=True,tokenizer_sha256=sha256(tokpath)))
    runner=ROOT/'cluster/remaining_qa_cpu_20261111.py'
    lock=dict(base_revision=protocol['base_revision'],requests_sha256=sha256(EXP/'requests.jsonl'),runner_sha256=sha256(runner),protocol_sha256=sha256(p),evaluator_labels_in_packet=False)
    dump(EXP/'packet.lock.json',lock)
    files={runner:'runner.py',EXP/'requests.jsonl':'requests.jsonl',p:'protocol.json',EXP/'packet.lock.json':'packet.lock.json',base:'base.lock.json'}
    archive=ROOT/'deliverables/remaining_qa_20261111.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for path,name in files.items():z.write(path,name)
    code="import hashlib,io,pathlib,zipfile,subprocess; b=(pathlib.Path.home()/'e6_cpu_profile_20261110/remaining_qa_20261111.zip').read_bytes(); assert hashlib.sha256(b).hexdigest()=="+repr(sha256(archive))+"; p=pathlib.Path.home()/'remaining_qa_20261111'; p.mkdir(exist_ok=True); z=zipfile.ZipFile(io.BytesIO(b)); assert set(z.namelist())=="+repr(set(files.values()))+"; z.extractall(p); subprocess.check_call([str(pathlib.Path.home()/'proteinvlm_smoke/.venv/bin/python'),str(p/'runner.py'),'submit'])"
    (ROOT/'deliverables/submit_remaining_qa.sh').write_text('#!/bin/bash\nset -euo pipefail\npython3 -c '+shlex.quote(code)+'\n',newline='\n')
    print(dict(**protocol['counts'],requests=len(requests),bytes=archive.stat().st_size,sha256=sha256(archive),max_tokens=maximum))


if __name__=='__main__':main()
