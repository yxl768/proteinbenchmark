"""Replay archived frequency and visible-input program controls (zero model calls)."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from frozen.distance import score


def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for key in a:equal(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        assert math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12),(a,b)
    else:assert a==b,(a,b)


def visible_prediction(prompt):
    data=json.loads(prompt.split('Data: ',1)[1])
    if 'tool_results' in data:
        supplied=[item['result'] for item in data['tool_results']]
        assert len(supplied)==2 and {r['state'] for r in supplied}=={'A','B'}
        data={r['state']:r for r in supplied}
    measured={}
    for side in 'AB':
        state=data[side]
        if state.get('missing_state') is True and state.get('coordinates') is None:
            measured[side]=(None,None)
        elif 'distance' in state:
            assert math.isfinite(state['distance'])
            measured[side]=(state['distance'],state['witness'])
        else:
            patches,coordinates=state['query_patches'],state['coordinates']
            assert len(patches)==2 and all(patches)
            centers=[[math.fsum(coordinates[atom][axis] for atom in patch)/len(patch)
                      for axis in range(3)] for patch in patches]
            measured[side]=(math.sqrt(math.fsum((a-b)**2 for a,b in zip(*centers))),patches)
    a,wa=measured['A'];b,wb=measured['B']
    delta=b-a if a is not None and b is not None else None
    change='insufficient_evidence' if delta is None else 'increased' if delta>.5 else 'decreased' if delta<-.5 else 'stable'
    return dict(distance_A=a,distance_B=b,delta=delta,change=change,witness_A=wa,witness_B=wb)


def compute(base,output):
    base,output=Path(base),Path(output)
    index=load(base/'data_manifest/reference_baselines_20261210.json')
    checked=[]
    def verify(value):
        if isinstance(value,dict):
            if 'path' in value and 'sha256' in value:
                data=(base/value['path']).read_bytes()
                assert len(data)==value['bytes'] and hashlib.sha256(data).hexdigest()==value['sha256'],value['path']
                checked.append(value['path'])
            else:
                for child in value.values():verify(child)
    verify(index)
    frequency=index['contact_frequency']
    def artifact(name):return base/frequency[name]['path']
    protocol=load(artifact('protocol'))
    training=rows(base/frequency['inputs']['experiments/e6_development100_20261120/development.jsonl']['path'])
    train=[r for r in training if r['split']=='train']
    changes=Counter(r['change'] for r in train)
    states=Counter(v['answer'] for r in train for v in r['targets'].values())
    assert len({r['pair_id'] for r in training})==100 and len({r['pair_id'] for r in train})==92
    labels=['absent','gained','lost','retained']
    probability=states['contact']/sum(states.values())
    isolated=[(1-probability)**2,(1-probability)*probability,probability*(1-probability),probability**2]
    paired=[changes[k]/len(train) for k in labels]
    identifiers=defaultdict(dict)
    id_source=next(v for k,v in frequency['inputs'].items() if k.endswith('evaluation_rows_private.jsonl'))
    for row in rows(base/id_source['path']):identifiers[row['question_id']][row['state']]=row['request_id']
    classification=output/'contact_classification_rows.jsonl'
    current={r['question_id']:r for r in rows(classification if classification.exists() else base/'results/contact_classification_rows.jsonl')
             if r['model']=='Qwen3.5-9B BF16'}
    predictions=load(artifact('predictions'))
    archived=rows(artifact('paired_scores'))
    assert set(current)==set(predictions)==set(identifiers)=={r['question_id'] for r in archived}
    def draw(tag):return int.from_bytes(hashlib.sha256((str(protocol['seed'])+'|'+tag).encode()).digest()[:8],'big')/2**64
    for original in archived:
        q=original['question_id'];a,b=(int(draw(identifiers[q][side])<probability) for side in 'AB')
        paired_index=min(3,int(np.searchsorted(np.cumsum(paired),draw(q),side='right')))
        predicted=dict(independent=labels[2*a+b],paired=labels[paired_index])
        equal(predicted,predictions[q])
        target=current[q]['truth'];ix=labels.index(target)
        reconstructed=dict(question_id=q,pair_id=current[q]['pair_id'],block_id=current[q]['group'],truth=target,
            draws=predicted,always_contact=int(target=='retained'),always_no_contact=int(target=='absent'),
            sampled_isolated=int(predicted['independent']==target),sampled_pair=int(predicted['paired']==target),
            expected_isolated=isolated[ix],expected_pair=paired[ix],qwen=int(current[q]['correct']))
        equal(reconstructed,original)
    fields=('qwen','always_contact','always_no_contact','sampled_isolated','sampled_pair','expected_isolated','expected_pair')
    def group_mean(field):
        pairs=defaultdict(list);groups=defaultdict(list)
        for row in archived:pairs[row['block_id'],row['pair_id']].append(row[field])
        for (group,_),values in pairs.items():groups[group].append(float(np.mean(values)))
        return {g:float(np.mean(v)) for g,v in groups.items()}
    grouped={k:group_mean(k) for k in fields};groups=sorted(grouped['qwen'])
    samples=np.random.default_rng(protocol['seed']).integers(0,len(groups),size=(5000,len(groups)))
    qwen=np.asarray([grouped['qwen'][g] for g in groups]);summaries={}
    for field in fields:
        values=np.asarray([grouped[field][g] for g in groups]);difference=qwen-values
        summaries[field]=dict(pooled=float(np.mean([r[field] for r in archived])),group_macro=float(values.mean()),
            qwen_minus_control=float(difference.mean()),paired_group_CI95=np.quantile(difference[samples].mean(1),[.025,.975]).tolist())
    prior=load(artifact('summary'));equal(summaries,prior['scores'])
    equal(dict(states),prior['training_state_counts']);equal(dict(changes),prior['training_change_counts'])

    program=index['visible_program'];program_summary=load(base/program['visible_program_baseline.json']['path'])
    archived_predictions=rows(base/program['visible_program_predictions.jsonl']['path'])
    observed={(r['experiment'],r['request_id']):r for r in archived_predictions}
    archived_scores={}
    for panel in ('main','functional'):
        for row in rows(base/program[panel+'_visible_program_scores.jsonl']['path']):
            archived_scores[row['request_id']]=row
    panels=defaultdict(list)
    for experiment,inputs in program['inputs'].items():
        questions=rows(base/inputs['requests_sha256']['path'])
        targets={r['request_id']:r for r in rows(base/inputs['targets_sha256']['path'])}
        assert set(targets)=={q['request_id'] for q in questions}
        for question in questions:
            key=experiment,question['request_id'];original=observed[key]
            assert hashlib.sha256(question['prompt'].encode()).hexdigest()==question['prompt_sha256']==original['prompt_sha256']
            prediction=visible_prediction(question['prompt']);equal(prediction,original['prediction'])
            scored=score(targets[key[1]]['target'],dict(raw_response=json.dumps(prediction,allow_nan=False)))
            for name,value in scored.items():equal(value,archived_scores[key[1]]['score'][name])
            panels['main' if experiment=='distance_family_expansion_20261129' else 'functional'].append(scored)
    assert sum(map(len,panels.values()))==len(observed)==601
    program_counts={k:dict(requests=len(v),complete_correct=sum(r['complete_correct'] for r in v)) for k,v in panels.items()}
    for panel,values in program_counts.items():
        for key,value in values.items():assert program_summary['panels'][panel][key]==value
    result=dict(status='passed',model_calls=0,source_files_verified=len(set(checked)),
        contact_frequency=dict(questions=len(archived),pairs=len({r['pair_id'] for r in archived}),historical_groups=len(groups),
            training_pairs=92,training_questions=len(train),scope='Historical post-hoc diagnostic; original 132 groups',scores=summaries),
        visible_program=dict(panels=program_counts,requests=601,predictions_and_scores_exact=True))
    (output/'reference_baselines.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();base=Path(__file__).resolve().parents[1];destination=args.output.resolve()
    if destination.is_relative_to(base):parser.error('Choose an output outside the delivery')
    destination.mkdir(parents=True,exist_ok=True)
    print(json.dumps(compute(base,destination),ensure_ascii=False))
