"""Single-token readout: free generation and restricted probabilities stay separate."""
from collections import Counter, defaultdict
from hashlib import sha256
from zipfile import ZipFile
import json, math
import numpy as np


def score(response,target,options):
    raw=response['raw_response'].strip()
    valid=raw in options
    expected={k:target[k] for k in ('answer_A','answer_B','change','abstain')}
    correct=next(k for k,v in options.items() if v==expected)
    restricted=response['restricted_answer']
    return dict(schema_valid=valid,free_valid=valid,free_correct=valid and raw==correct,
        restricted_correct=restricted==correct,complete_correct=valid and raw==correct,
        correct_letter=correct,free_letter=raw if valid else None,restricted_letter=restricted,
        option_mass=response['option_mass'])


def compute(scores,base,out,graph,visual,primary_packet):
    from completion_metrics import cluster,save
    if 'visual_choice' not in scores:return dict(status='not_registered')
    cases={q['question_id']:q for q in visual};records=[];batches={};input_tokens=output_tokens=images=0
    with ZipFile(base/primary_packet) as z:
        prefix=next(n for n in z.namelist() if n.endswith('/requests.jsonl'))
        parent={r['request_id']:r for r in map(json.loads,z.read(prefix).decode().splitlines())}
    with ZipFile(base/'baselines/packets/visual_choice_20261210.zip') as z:
        lockname=next(n for n in z.namelist() if n.endswith('/packet.lock.json'));prefix=lockname.rsplit('/',1)[0]+'/'
        lock=json.loads(z.read(lockname));packet_sha=sha256(z.read(lockname)).hexdigest()
        for name,h in lock['files'].items():assert sha256(z.read(prefix+name)).hexdigest()==h
        qs={q['request_id']:q for q in map(json.loads,z.read(prefix+'requests.jsonl').decode().splitlines())}
        assert len(qs)==512
        for r in scores['visual_choice']:
            t,a=r['request'],r['response'];q=qs[t['request_id']];par=parent[q['parent_request_id']]
            assert a['packet_sha256']==packet_sha and a['finite_logits_checked']
            assert sha256(q['prompt'].encode()).hexdigest()==a['prompt_sha256']==t['prompt_sha256']
            assert q['prompt'].split('Input:\n',1)[1]==par['prompt'].split('Input:\n',1)[1]
            assert q['options']==t['options']==a['options'] and q['order_version']==a['order_version']==t['order_version']
            assert a['output_tokens']==1 and len(a['output_ids'])==1 and a['inputs']['input_tokens']<=8192
            assert a['inputs']['image_count']==int('image' in q)
            if 'image' in q:
                assert q['image_sha256']==par['image_sha256']==a['image_sha256']==sha256(z.read(prefix+q['image'])).hexdigest()
                assert a['vision_encoder_calls_in_batch']>0 and a['inputs']['pixel_values_shape'][0]==sum(int(np.prod(v)) for v in a['inputs']['image_grid_thw'])
            letters=list('ABCDE');logits=np.array([a['option_logits'][k] for k in letters]);assert np.isfinite(logits).all()
            probs=np.exp(logits-logits.max());probs/=probs.sum()
            assert np.allclose(probs,[a['restricted_probabilities'][k] for k in letters],atol=1e-6)
            mass=sum(a['option_probabilities'].values());assert 0<=mass<=1.000001 and abs(mass-a['option_mass'])<1e-10
            if mass>1e-30:assert np.allclose(probs,[a['option_probabilities'][k]/mass for k in letters],atol=2e-6)
            assert letters[int(probs.argmax())]==a['restricted_answer']
            if a['output_ids'][0] in a['option_token_ids'].values():
                assert next(k for k,v in a['option_token_ids'].items() if v==a['output_ids'][0])==a['raw_response']
            records.append(dict(question_id=q['question_id'],group=q['group'],joint_group=graph[sha256(cases[q['question_id']]['sequence'].encode()).hexdigest()]['group'],
                condition=q['condition'],order_version=q['order_version'],options=q['options'],**r['score']))
            batches[a['job']+'|'+'|'.join(a['batch_request_ids'])]=a['batch_seconds']
            input_tokens+=a['inputs']['input_tokens'];output_tokens+=a['output_tokens'];images+=a['inputs']['image_count']
    assert len(records)==512 and images==128
    by=defaultdict(list)
    for r in records:by[r['question_id'],r['condition']].append(r)
    averaged=[]
    for (qid,c),part in sorted(by.items()):
        assert {r['order_version'] for r in part}=={0,1} and len(part)==2
        left,right=sorted(part,key=lambda r:r['order_version'])
        assert left['correct_letter']!=right['correct_letter']
        v={k:left[k] for k in ('question_id','condition','group','joint_group')}
        v.update({k:float(np.mean([r[k] for r in part])) for k in ('free_valid','free_correct','restricted_correct','option_mass')})
        v['restricted_outcome_agreement']=left['options'][left['restricted_letter']]==right['options'][right['restricted_letter']]
        v['both_orders_restricted_correct']=all(r['restricted_correct'] for r in part)
        averaged.append(v)
    tables=[]
    for c in ('V','C','F','S'):
        part=[r for r in averaged if r['condition']==c];rr=[r for r in records if r['condition']==c]
        tables.append(dict(condition=c,questions=len(part),presentations=len(rr),correct_option_positions=dict(Counter(r['correct_letter'] for r in rr)),
            free_tokens=dict(Counter(r['free_letter'] or 'invalid' for r in rr)),restricted_letters=dict(Counter(r['restricted_letter'] for r in rr)),
            metrics={m:{k:cluster([(r,r[m]) for r in part],k) for k in ('group','joint_group')} for m in
                ('free_valid','free_correct','restricted_correct','option_mass','restricted_outcome_agreement','both_orders_restricted_correct')}))
    lookup={(r['question_id'],r['condition']):r for r in averaged};comparisons=[]
    for a,b in [('V','C'),('V','F')]:
        vals=[(lookup[q,a],lookup[q,a]['restricted_correct']-lookup[q,b]['restricted_correct']) for q in sorted(cases)]
        comparisons.append(dict(left=a,right=b,delta_restricted_accuracy={k:cluster(vals,k) for k in ('group','joint_group')}))
    result=dict(status='passed',requests=len(records),questions=len(cases),tables=tables,comparisons=comparisons,
        unit='Average both option orders within question before cluster resampling. This post-diagnostic experiment is separate from 128-token free generation.',
        usage=dict(input_tokens=input_tokens,output_tokens=output_tokens,images=images,batches=len(batches),sum_batch_seconds=sum(batches.values())))
    save(out/'visual_choice_metrics.json',result);return result
