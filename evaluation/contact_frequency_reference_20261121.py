"""Add the guide's training-label-frequency control for the main contact test."""
from collections import Counter
import hashlib

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import contact_change_metrics_20261121 as changes
from evaluation import md_reaudit_statistics_20261114 as main
from evaluation.pocket_family_blind_20261115 import freeze

NAME='contact_frequency_reference_20261121'
EXP,OUT=(ROOT/p/NAME for p in ('experiments','review'))
LABELS=changes.LABELS


def run():
    train_path=ROOT/'experiments/e6_development100_20261120/development.jsonl'
    ids_path=main.REP/'evaluation_rows_private.jsonl'
    scores=changes.OUT/'main_derived_changes.jsonl'
    freeze(EXP/'protocol.json',dict(source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in (train_path,ids_path,scores)},
        code_sha256=sha256(__file__),seed=20261121,prescribed_control='Guide section 9.3',
        comparison='Estimate the probability of contact using A and B state labels of the 92 training pairs only. '
        'Draw independent isolated-state answers from that marginal for every held-out presentation using a keyed deterministic hash. '
        'Also report exact expectations for this rule and a paired four-class draw from the training change-label distribution. '
        'Report constant references as checks. No sequence, coordinates, test outcomes or models enter the predictions. '
        'The main test was previously analysed; this is a post hoc diagnostic. For paired differences average within physical pair then conservative group, '
        'bootstrap those group means 5000 times, fixed seed; sampling noise is integrated out in the expected comparison.'))
    all_train=read_jsonl(train_path);training=[r for r in all_train if r['split']=='train']
    assert len({r['pair_id'] for r in training})==92 and len({r['pair_id'] for r in all_train})==100
    truth=Counter(r['change'] for r in training);assert set(truth)==set(LABELS)
    states=Counter(v['answer'] for r in training for v in r['targets'].values())
    assert sum(states.values())==2*len(training) and set(states)=={'contact','no_contact'}
    prob=states['contact']/sum(states.values())
    isolated=[(1-prob)**2,(1-prob)*prob,prob*(1-prob),prob**2]
    paired=[truth[k]/len(training) for k in LABELS]
    refs={};ids={}
    for row in read_jsonl(ids_path):
        q=row['question_id'];state=row['state']
        rid=row['request_id']; assert state not in ids.setdefault(q,{})
        ids[q][state]=rid
    assert len(ids)==2006 and all(set(v)=={'A','B'} for v in ids.values())
    def draw(tag):
        raw=hashlib.sha256(('20261121|'+tag).encode()).digest()
        return int.from_bytes(raw[:8],'big')/2**64
    for q,members in sorted(ids.items()):
        a,b=[int(draw(members[s])<prob) for s in ('A','B')]
        paired_idx=min(3,int(np.searchsorted(np.cumsum(paired),draw(q),side='right')))
        refs[q]=dict(independent=LABELS[2*a+b],paired=LABELS[paired_idx])
    freeze(EXP/'predictions.json',refs)
    rows=read_jsonl(scores); assert set(refs)=={r['question_id'] for r in rows}
    out=[]
    for r in rows:
        target=r['truth']; ix=LABELS.index(target); pred=refs[r['question_id']]
        out.append(dict(question_id=r['question_id'],pair_id=r['pair_id'],block_id=r['group'],truth=target,
            draws=pred,always_contact=int(target=='retained'),always_no_contact=int(target=='absent'),
            sampled_isolated=int(pred['independent']==target),sampled_pair=int(pred['paired']==target),
            expected_isolated=isolated[ix],expected_pair=paired[ix],qwen=int(r['prediction']==target)))
    fields=('qwen','always_contact','always_no_contact','sampled_isolated','sampled_pair','expected_isolated','expected_pair')
    grouped={k:main.group_mean(out,k) for k in fields};groups=sorted(grouped['qwen']);assert len(groups)==132
    indices=np.random.default_rng(20261121).integers(0,len(groups),size=(5000,len(groups)))
    qwen=np.asarray([grouped['qwen'][g] for g in groups])
    def describe(k):
        v=np.asarray([grouped[k][g] for g in groups]);diff=qwen-v
        return dict(pooled=float(np.mean([r[k] for r in out])),group_macro=float(v.mean()),
            qwen_minus_control=float(diff.mean()),paired_group_CI95=np.quantile(diff[indices].mean(1),[.025,.975]).tolist())
    path=OUT/'paired_scores.jsonl';write_jsonl(path,out)
    result=dict(complete=True,main_questions=len(rows),structure_pairs=len({r['pair_id'] for r in rows}),conservative_groups=len(groups),
        training_pairs=92,training_questions=len(training),training_state_counts=dict(states),training_change_counts=dict(truth),
        training_contact_probability=prob,reference_distributions={'independent_isolated':isolated,'paired':paired},class_order=LABELS,
        scores={k:describe(k) for k in fields},source_protocol_sha256=sha256(EXP/'protocol.json'),predictions_sha256=sha256(EXP/'predictions.json'),
        paired_scores_sha256=sha256(path))
    dump(OUT/'summary.json',result);print('FREQUENCY_REFERENCE',len(training),dict(states),result['scores']['expected_isolated'],flush=True)


if __name__=='__main__':run()
