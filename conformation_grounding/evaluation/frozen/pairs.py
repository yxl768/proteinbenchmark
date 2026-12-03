import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .contact import score as score_contact

def keyed(rows, key):
    found = {r[key]:r for r in rows}
    if len(found) != len(rows):
        raise ValueError(f'duplicate {key}')
    return found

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
