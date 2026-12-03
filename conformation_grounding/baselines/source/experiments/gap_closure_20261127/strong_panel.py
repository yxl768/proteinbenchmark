"""Freeze and score a broader matched contact panel from the original holdout."""
from collections import Counter, defaultdict
from hashlib import sha256 as sha_bytes
from pathlib import Path
import argparse
import json

import numpy as np

from conformation_grounding.evaluate import score as score_contact
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.pocket_family_blind_20261115 import freeze

EXP = ROOT/'experiments/gap_closure_20261127'
REV = ROOT/'review/gap_closure_20261127/strong'
CORE = ROOT/'experiments/paper_core_v2_20261026'
BASE = ROOT/'review/formal_heldout_scored_20261029/runs/qwen35_9b_heldout_coordinates_20261027'
ANCHOR = ROOT/'review/missing_runs_20261107/strong_heldout/runs/qwen35_27b_heldout_diagnostic'
BLOCKS = ROOT/'review/original_plan_reaudit_20261126/contact_range_pairs.jsonl'
SEED = 'contact-matched-20261127'

def keyed(rows, key):
    found = {r[key]:r for r in rows}
    if len(found) != len(rows):
        raise ValueError(f'duplicate {key}')
    return found

def chosen_key(qid):
    return sha_bytes((SEED+'|'+qid).encode()).hexdigest()

def prepare():
    REV.mkdir(parents=True,exist_ok=True)
    requests = [r for r in read_jsonl(CORE/'contact_requests.jsonl') if
                r['pool']=='main_heldout' and r['condition']=='coordinates' and r['protocol']=='single']
    targets = {r['request_id']:r for r in read_jsonl(CORE/'contact_targets_evaluator_only.jsonl')
               if r['pool']=='main_heldout' and r['condition']=='coordinates' and r['protocol']=='single'}
    assert len(requests) == len(targets) == 4012
    mapping={r['question_id']:(r['pair_id'],r['block_id']) for r in read_jsonl(BLOCKS)}
    assert len(mapping)==2006 and len({b for _,b in mapping.values()})==132
    groups=defaultdict(list)
    for r in requests:
        rid=r['request_id']
        assert r['prompt_sha256']==targets[rid]['prompt_sha256']==sha_bytes(r['prompt'].encode()).hexdigest()
        groups[r['question_id']].append(r)
    anchors=keyed(read_jsonl(ANCHOR/'responses.jsonl'),'request_id')
    assert len(anchors)==128 and anchors.keys()<=targets.keys()
    for rid,row in anchors.items():
        assert row['prompt_sha256']==targets[rid]['prompt_sha256']
    anchor_questions={targets[rid]['question_id'] for rid in anchors}
    assert len(anchor_questions)==64
    bins=defaultdict(list)
    for qid, rows in groups.items():
        assert sorted(r['state'] for r in rows)==['A','B']
        gold=[targets[r['request_id']]['answer'] for r in rows]
        assert all(z in ('contact','no_contact') for z in gold)
        bins[(mapping[qid][1],gold[0]!=gold[1])].append(qid)
    take=set()
    for k, qids in bins.items():
        pinned=anchor_questions.intersection(qids)
        if len(pinned)>1:
            raise ValueError(f'multiple historical anchors in stratum {k}')
        take.add(next(iter(pinned)) if pinned else min(qids,key=chosen_key))
    assert anchor_questions<=take
    visible=[];private=[]
    for qid in sorted(take,key=chosen_key):
        pair, block=mapping[qid]
        for row in sorted(groups[qid],key=lambda r:r['state']):
            rid=row['request_id']
            visible.append({k:row[k] for k in ('request_id','question_id','state','prompt','prompt_sha256')})
            private.append(targets[rid]|{'block_id':block,'historical_anchor':rid in anchors})
    private_file=REV/'targets_private.jsonl'
    request_file=EXP/'strong_requests.jsonl'
    write_jsonl(request_file,visible)
    write_jsonl(private_file,private)
    selection=dict(version='strong-contact-expanded-v1', experiment='coordinate-only common matched diagnostic', 
        samples=len(visible), questions=len(visible)//2, blocks=len({r['block_id'] for r in private}),
        anchor_questions=len(anchor_questions), strata=Counter('changed' if k[1] else 'stable' for k in bins),
        rule='Every original conservative block contributes one changed and one stable question where possible. Keep earlier 27B anchors by request ID in their original strata. Fill other strata by a fixed SHA-256 ranking independent of model predictions. Preserve both state prompts verbatim.',
        sources={p.relative_to(ROOT).as_posix():sha256(p) for p in (CORE/'contact_requests.jsonl',CORE/'contact_targets_evaluator_only.jsonl',BLOCKS,ANCHOR/'responses.jsonl')},
        public_requests_sha256=sha256(request_file), private_targets_sha256=sha256(private_file),
        scorer_sha256=sha256(ROOT/'conformation_grounding/evaluate.py'), conservative_block_map_sha256=sha256(BLOCKS),
        output_rule='Freeze model revision and execution config before responses; identical user text and maximum 512 generated tokens, greedy. Model-specific chat template; native reasoning effort and model precision reported separately.',
        inference_input='Exactly the locked requests, evaluator targets stay local.', bootstrap_seed=20261127, bootstrap_n=5000)
    freeze(EXP/'strong_protocol.json',selection)
    assert sha256(BASE/'responses.jsonl')==load(BASE/'completion.json')['responses_sha256']
    archived=keyed(read_jsonl(BASE/'responses.jsonl'),'request_id')
    archive_score('qwen35_9b_archived',private,[archived[r['request_id']] for r in private])
    subset=[r for r in private if r['historical_anchor']]
    archive_score('qwen35_27b_bf16_archived_anchor',subset,[anchors[r['request_id']] for r in subset])
    print(json.dumps({k:selection[k] for k in ('samples','questions','blocks','anchor_questions','strata')},indent=2),flush=True)

def pair_rows(targets,responses):
    targets=keyed(targets,'request_id');responses=keyed(responses,'request_id')
    if responses.keys() - targets.keys():
        raise ValueError('unexpected responses')
    groups=defaultdict(list)
    for rid,t in targets.items():
        r=responses.get(rid)
        if r and r['prompt_sha256']!=t['prompt_sha256']:
            raise ValueError(f'input mismatch {rid}')
        value=score_contact(r.get('prediction') if r and not r.get('error') else None,t,.5)
        groups[t['question_id']].append((t,value,r is not None))
    paired=[]
    for qid,parts in groups.items():
        assert sorted(t['state'] for t,_,_ in parts)==['A','B']
        t=parts[0][0]
        paired.append({k:t[k] for k in ('question_id','pair_id','block_id','historical_anchor')}|dict(
            changed=parts[0][0]['answer']!=parts[1][0]['answer'],
            pair_correct=all(v['correct'] for _,v,_ in parts),
            evidence_pair_correct=all(v['evidence_correct'] for _,v,_ in parts),
            technical_scoring_failures=sum(v['technical_failure'] and tried for _,v,tried in parts),
            state_label_correct=sum(v['correct'] for _,v,_ in parts),
            missing_states=sum(not tried for _,_,tried in parts)))
    return paired

def metric(rows, field):
    ps=defaultdict(list);mp={}
    for row in rows:
        pair=row['pair_id'];mp[pair]=row['block_id']
        ps[pair].append(row[field])
    blocks=defaultdict(list)
    for pair,scores in ps.items():
        blocks[mp[pair]].append(np.mean(scores))
    values=np.array([np.mean(blocks[k]) for k in sorted(blocks)])
    rng=np.random.default_rng(20261127)
    ci=np.quantile(values[rng.integers(len(values),size=(5000,len(values)))].mean(axis=1),[.025,.975]).tolist() if len(values)>=2 else None
    return dict(n=len(rows),blocks=len(blocks),pairs=len(ps),sum=sum(r[field] for r in rows),
        group_macro=float(values.mean()) if len(values) else None,CI95=ci)

def archive_score(name,targets,responses):
    pairs=pair_rows(targets,responses)
    info=dict(name=name,questions=len(pairs),states=len(targets),attempts=len(responses),
        complete=len(targets)==len(responses),missing_states=sum(r['missing_states'] for r in pairs),
        state_scoring_failures=sum(r['technical_scoring_failures'] for r in pairs))
    if info['complete']:
        info.update({key:metric(rows,'pair_correct') for key,rows in (
            ('all',pairs),('changed',[r for r in pairs if r['changed']]),('stable',[r for r in pairs if not r['changed']]))})
        info['evidence']=metric(pairs,'evidence_pair_correct')
    dump(REV/(name+'.summary.json'),info)
    write_jsonl(REV/(name+'.pair_scores.jsonl'),pairs)
    return info,pairs

def evaluate(name,path,panel='strong'):
    assert panel in ('strong','strong_128')
    lock=load(EXP/(panel+'_protocol.json'))
    ref=REV.parent/panel/'targets_private.jsonl'
    assert sha256(ref)==lock['private_targets_sha256']
    from conformation_grounding.run import extract_json
    t=read_jsonl(ref);r=read_jsonl(path)
    for row in r:
        if row.get('error') is None:
            try:
                row['prediction']=extract_json(row.get('raw_response'))
            except (TypeError,ValueError) as error:
                row['error']='original_protocol_parse_error: '+str(error)
                row['prediction']=None
    info,pairs=archive_score(name,t,r)
    if not info['complete']:
        print(json.dumps(info,indent=2));return
    baselines=['qwen35_9b_archived','qwen35_27b_bf16_archived_anchor']
    if panel=='strong_128':
        baselines.append('gpt_oss_20b_sycl')
    for baseline in baselines:
        other=keyed(read_jsonl(REV/(baseline+'.pair_scores.jsonl')),'question_id')
        shared={p['question_id']:p for p in pairs if p['question_id'] in other}
        diffs=[p|{'pair_delta':int(p['pair_correct'])-int(other[q]['pair_correct']),
                  'evidence_delta':int(p['evidence_pair_correct'])-int(other[q]['evidence_pair_correct'])}
               for q,p in shared.items()]
        info[baseline]={k:metric(diffs,k) for k in ('pair_delta','evidence_delta')}
    info['new_response_sha256']=sha256(path)
    dump(REV/(name+'.summary.json'),info)
    print(json.dumps(info,indent=2))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--model-name')
    cli.add_argument('--panel',choices=('strong','strong_128'),default='strong')
    cli.add_argument('--responses',type=Path)
    args=cli.parse_args()
    if args.responses is None:
        prepare()
    else:
        if not args.model_name or not args.model_name.replace('_','').isalnum():
            cli.error('provide a safe --model-name')
        evaluate(args.model_name,args.responses,args.panel)