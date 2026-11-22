"""Freeze E6 matched training and label-free heldout evaluation after CPU profiling."""
from collections import Counter,defaultdict
import hashlib
import json
import shlex
import shutil
import base64
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from conformation_grounding.io import ROOT,dump,load,read_jsonl,write_jsonl,sha256
from conformation_grounding.prompts import parse_payload
from cluster.e6_train_20261111 import ARMS,prompt,move_input,schedule

EXP=ROOT/'experiments/e6_adapter_20261111'


def digest(x):return hashlib.sha256(x.encode()).hexdigest()


def main():
    EXP.mkdir(exist_ok=True)
    old=ROOT/'experiments/e6_adapter_20261110'
    dev=read_jsonl(old/'development_pairs_private.jsonl')
    source=ROOT/'deliverables/strong_evaluation_20261027'
    selected=set(load(source/'packet.lock.json')['runs']['qwen35_27b_heldout_diagnostic']['request_ids'])
    requests={r['request_id']:r for r in read_jsonl(source/'requests.jsonl') if r['request_id'] in selected}
    assert set(requests)==selected
    rep=ROOT/'experiments/heldout_representations_20261106'
    rows=read_jsonl(rep/'heldout_inputs.jsonl');byqid=defaultdict(dict)
    support={};tokens={};receipts=[]
    for p in sorted((rep/'encoding_esm3/pairs').glob('*.json')):
        record=load(p);npz=p.with_suffix('.npz');assert sha256(npz)==record['features_sha256']
        with np.load(npz) as data:
            for j,i in enumerate(data['indexes']):
                r=rows[i]
                if r['request_id'] not in selected:continue
                support[r['request_id']]=bool(data['support'][j]);tokens[r['request_id']]=data['query_tokens'][j].tolist()
                byqid[r['question_id']][r['state']]=r
                receipts.append(dict(request_id=r['request_id'],source_npz=npz.relative_to(ROOT).as_posix(),sha256=sha256(npz)))
    assert len(byqid)==64 and len(support)==128 and all(support.values())
    assert not ({r['pair_id'] for r in dev}&{r['pair_id'] for r in rows})
    targets={r['request_id']:r for r in read_jsonl(ROOT/'experiments/paper_core_v2_20261026/contact_targets_evaluator_only.jsonl') if r['request_id'] in selected}
    held=[];gold=[]
    for qid,states in sorted(byqid.items()):
        visible={};truth={}
        for s,r in states.items():
            inp=parse_payload(requests[r['request_id']]['prompt'])
            visible[s]=dict(query_atoms=inp['query_atoms'],coordinates={a:inp['coordinates'][a] for a in inp['query_atoms']},frozen_ESM3_query_tokens=tokens[r['request_id']])
            t=targets[r['request_id']];truth[s]=dict(answer=t['answer'],distance=t['distance_angstrom'])
        a=states['A'];held.append(dict(question_id=qid,pair_id=a['pair_id'],group=a['block_id'],input=visible))
        ans=(truth['A']['answer'],truth['B']['answer'])
        change={('contact','contact'):'retained',('no_contact','no_contact'):'absent',('contact','no_contact'):'lost',('no_contact','contact'):'gained'}[ans]
        gold.append(dict(question_id=qid,pair_id=a['pair_id'],group=a['block_id'],targets=truth,change=change,input=visible))
    assert len({r['group'] for r in held})==32
    groups=sorted({r['group'] for r in held},key=digest)[:8]
    robust={r['question_id'] for r in held if r['group'] in groups};assert len(robust)==16
    evals=[]
    for r in held:
        for condition,side in [('single_A','A'),('single_B','B'),('paired',None)]+([('se3',None),('renumber',None)] if r['question_id'] in robust else []):
            data=move_input(r['input'],motion=condition=='se3',renumber=condition=='renumber') if condition in ('se3','renumber') else r['input']
            text=prompt(data,side);rid=digest(r['question_id']+'|'+condition)[:24]
            evals.append(dict(request_id=rid,question_id=r['question_id'],pair_id=r['pair_id'],group=r['group'],condition=condition,
                prompt=text,prompt_sha256=digest(text)))
    protocol=dict(date='2026-11-11',scope='E6 lightweight adaptation, contact-task diagnostic only; original 2006-question main test and other scientific tasks remain separate.',
        arms=ARMS,seeds=[7,17,27],optimizer_updates=64,independent_pairs_per_update=2,training_questions=575,training_groups=12,validation_questions=31,validation_groups=3,
        selection='Fixed SHA split in the Nov10 provisional protocol. Identical deterministic question schedule for all four arms per seed. No heldout targets or inputs are used for training; validation is retained and not used for hyperparameter or checkpoint selection.',
        training='Last four language layers, rank8 alpha16 LoRA on q_proj/v_proj/in_proj_qkv/in_proj_z; original Qwen3.5-9B and ESM3 encoder frozen. FP32 base and adapters. AdamW lr0.0001 weight_decay0.01, clip norm1, no scheduler. Reset base-equivalent zero B and same seeded A for every arm. No published Fold2Reason weights.',
        loss='Mean categorical answer-token CE. Single arm: average four state losses from the same two pairs; other arms: average two paired losses, including answer_A/answer_B/change. Invariance: average original/transformed categorical CE plus 0.1 symmetric KL at categorical target-token positions. Evidence: categorical CE plus 0.25 mean CE over numeric distances and atom-reference token spans. All teacher-forced categorical fields precede evidence fields, preventing evidence-to-answer leakage.',
        invariance='Fixed proper 90-degree z rotation, translation [11,-7,3] angstrom and bijective chain/residue renaming (chain7, position+503). Original ESM3 codes retained; this tests decoder invariance to equivalent explicit inputs, not a claim that the encoder was re-run on every augmentation.',
        matching='Same 128 unique question pairs per seed, update count, initialization, optimizer and 128-token generation cap. Single/paired supervision naturally differs in token count and additional losses; actual supervised tokens, forward calls and timings are recorded rather than asserted identical.',
        evaluation=dict(questions=64,conservative_groups=32,conditions=['single_A','single_B','paired'],invariance_conditions=['se3','renumber'],invariance_questions=16,invariance_groups=8,requests=len(evals),
            source='Existing frozen 27B diagnostic IDs, all 128 states supported by the locked ESM3 cache; no new blind-test claim.',
            decoding='FP32 CPU, greedy, max_new_tokens128, batch8, no truncation, same prompts for base and all trained arms.'),
        execution='Free CPU only; Slurm array four arms, each three seeds. Each seed has a final adapter and raw heldout answers. Partial or failed arms cannot count as completed.',
        profile_evidence=dict(job='20524668',state='COMPLETED',elapsed_seconds=516,optimizer_steps=2,step_seconds=[17.706351945998904,7.147653204003291],gpu_seconds=0))
    p=EXP/'protocol.json'
    if p.exists():assert load(p)==protocol
    else:dump(p,protocol)
    write_jsonl(EXP/'development.jsonl',dev);write_jsonl(EXP/'evaluation_requests.jsonl',evals)
    write_jsonl(EXP/'evaluation_targets_private.jsonl',gold);write_jsonl(EXP/'encoder_provenance.jsonl',receipts)
    dump(EXP/'schedules.json',{str(seed):[[r['question_id'] for r in b] for b in schedule([r for r in dev if r['split']=='train'],seed)] for seed in protocol['seeds']})
    files={ROOT/'cluster/e6_train_20261111.py':'runner.py',EXP/'protocol.json':'protocol.json',EXP/'development.jsonl':'development.jsonl',
        EXP/'evaluation_requests.jsonl':'evaluation_requests.jsonl',ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json':'base.lock.json'}
    lock=dict(base_revision=load(old/'protocol.json')['base_revision'],files={n:sha256(p) for p,n in files.items()},heldout_training_examples=0,
        heldout_targets_in_packet=False,encoder_provenance_sha256=sha256(EXP/'encoder_provenance.jsonl'),schedule_sha256=sha256(EXP/'schedules.json'))
    dump(EXP/'packet.lock.json',lock);files[EXP/'packet.lock.json']='packet.lock.json'
    archive=ROOT/'deliverables/e6_four_arms_20261111.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p,n in files.items():z.write(p,n)
    names=repr(set(files.values()))
    code="import hashlib,io,pathlib,zipfile,subprocess; b=(pathlib.Path.home()/'e6_cpu_profile_20261110/e6_four_arms_20261111.zip').read_bytes(); assert hashlib.sha256(b).hexdigest()=="+repr(sha256(archive))+"; p=pathlib.Path.home()/'e6_four_arms_20261111'; p.mkdir(exist_ok=True); z=zipfile.ZipFile(io.BytesIO(b)); assert set(z.namelist())=="+names+"; z.extractall(p); subprocess.check_call([str(pathlib.Path.home()/'proteinvlm_smoke/.venv/bin/python'),str(p/'runner.py'),'submit'])"
    command='python3 -c '+shlex.quote(code)
    assert len(command)<120000,'Use chunked transfer for larger packets'
    (ROOT/'deliverables/e6_four_arms_transfer.txt').write_text(command,'utf8')
    print(dict(archive_bytes=archive.stat().st_size,archive_sha256=sha256(archive),requests=len(evals),training_questions=len(dev),command_bytes=len(command)))


if __name__=='__main__':main()
