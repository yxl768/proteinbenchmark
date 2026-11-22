"""Complete the guide's classification metrics for derived and explicitly answered changes."""
from collections import defaultdict

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import md_reaudit_statistics_20261114 as main
from evaluation import guide_reaudit_metrics_20261121 as rerun
from evaluation.pocket_family_blind_20261115 import freeze

NAME='contact_change_metrics_20261121'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))
LABELS=['absent','gained','lost','retained']
NBOOT=5000


def summarize(rows):
    groups=sorted({r['group'] for r in rows});index={k:i for i,k in enumerate(groups)}
    counts=np.zeros((len(groups),4,5),dtype=np.int64)
    for r in rows:counts[index[r['group']],LABELS.index(r['truth']),LABELS.index(r['prediction']) if r['prediction'] in LABELS else 4]+=1
    actual=counts.sum(axis=0)
    def metrics(m):
        support=m.sum(axis=-1);pred=m.sum(axis=-2)[...,:4]
        correct=np.diagonal(m[...,:4],axis1=-2,axis2=-1)
        with np.errstate(divide='ignore',invalid='ignore'):
            recall=correct/support
            f1=2*correct/(support+pred)
            return dict(accuracy=correct.sum(axis=-1)/support.sum(axis=-1),balanced_accuracy=recall.mean(axis=-1),
                macro_F1=f1.mean(axis=-1),changed_accuracy=correct[...,1:3].sum(axis=-1)/support[...,1:3].sum(axis=-1),
                stable_accuracy=(correct[...,0]+correct[...,3])/(support[...,0]+support[...,3]))
    point=metrics(actual)
    weights=np.random.default_rng(20261121).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=NBOOT)
    resampled=metrics((weights@counts.reshape(len(groups),20)).reshape(NBOOT,4,5))
    intervals={}
    for k,values in resampled.items():
        valid=values[np.isfinite(values)]
        intervals[k]=dict(estimable_draws=len(valid),CI95=np.quantile(valid,[.025,.975]).tolist())
    per={}
    for i,c in enumerate(LABELS):
        true=int(actual[i].sum());pred=int(actual[:,i].sum());tp=int(actual[i,i])
        per[c]=dict(true=true,predicted=pred,correct=tp,precision=tp/pred if pred else None,
                    recall=tp/true,F1=2*tp/(true+pred))
    return dict(questions=len(rows),groups=len(groups),invalid=int(actual[:,4].sum()),
                correct=int(actual[:,:4].trace()),label_order=LABELS,confusion_columns=[*LABELS,'invalid_or_abstained'],
                confusion=actual.tolist(),per_class=per,question_pooled={k:float(v) for k,v in point.items()},
                group_resampling=intervals,by_group={g:t.tolist() for g,t in zip(groups,counts)})


def run():
    original=main.OUT/'uncertainty';score_dir=rerun.PREVIOUS/'scored'/rerun.ARCHIVE.stem
    e6=score_dir/(rerun.E6+'.jsonl');gold_file=ROOT/'experiments/e6_adapter_20261111/evaluation_targets_private.jsonl'
    checked=load(rerun.OUT/'summary.json')
    assert sha256(e6)==checked['input_sha256'][e6.relative_to(ROOT).as_posix()]
    assert sha256(gold_file)==checked['input_sha256'][gold_file.relative_to(ROOT).as_posix()]
    raw=main.NINE/'responses.jsonl';assert sha256(raw)==load(main.NINE/'completion.json')['responses_sha256']
    files=[raw,main.REP/'evaluation_rows_private.jsonl',main.PLAN/'contact_targets_evaluator_only.jsonl',original/'state_results_private.jsonl',
           original/'pair_results_private.jsonl',e6,gold_file,rerun.OUT/'summary.json']
    freeze(EXP/'protocol.json',dict(source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files},code_sha256=sha256(__file__),
        evaluation='Appendix for original guide section 14.3. Reparse both actual independent Qwen single-state responses for all main questions, derive the four change classes, and separately use the explicitly generated change field for all 13 E6 checkpoints. Keep every request in its denominator. A missing/abstaining state or unparseable change is a false negative for its true class. Report four-class confusion including an invalid column, precision (undefined if never predicted), recall, macro-F1, balanced accuracy and exact four-class accuracy for changed/stable strata. Resample conservative groups jointly, 5000 draws, seed 20261121, pooled question-level estimands. Drop draws missing truth support for a metric and record their number; no treating questions as independent. Neither derived class nor isolated explicit change correctness implies the whole triplet or numerical evidence is correct.'))
    pairs=defaultdict(dict);states={r['request_id']:r for r in read_jsonl(original/'state_results_private.jsonl')}
    replies={r['request_id']:r for r in read_jsonl(raw)}
    targets={r['request_id']:r for r in read_jsonl(files[2])}
    for r in read_jsonl(files[1]):
        rid=r['request_id']; a=replies[rid];t=targets[rid];s=states[rid]
        assert a['prompt_sha256']==r['prompt_sha256']==t['prompt_sha256']
        pred=None if a.get('error') else main.extract_json(a['raw_response'])
        assert pred==a['prediction']
        grade=main.score(pred,t,.5)
        valid=pred is not None and not grade['technical_failure'] and not grade['abstain']
        binary=int(pred['answer']=='contact') if valid else None
        assert valid==s['valid'] and binary==s['predicted'] and int(r['target'])==s['target']
        assert r['state'] not in pairs[r['question_id']]
        pairs[r['question_id']][r['state']]=s
    prior={r['question_id']:r for r in read_jsonl(original/'pair_results_private.jsonl')}; primary=[]
    assert set(prior)==set(pairs) and len(states)==len(replies)==4012
    for q,items in sorted(pairs.items()):
        a,b=items['A'],items['B'];assert set(items)=={'A','B'} and a['block_id']==b['block_id']
        label=LABELS[2*a['target']+b['target']]
        prediction=LABELS[2*a['predicted']+b['predicted']] if a['valid'] and b['valid'] else None
        assert (prediction==label)==prior[q]['correct']
        primary.append(dict(question_id=q,pair_id=a['pair_id'],group=a['block_id'],truth=label,prediction=prediction))
    truth={r['question_id']:r for r in read_jsonl(gold_file)}; raw_e6=read_jsonl(e6);explicit=defaultdict(list)
    for r in raw_e6:
        if r['condition']!='paired':continue
        g=truth[r['question_id']];p=r['parsed'].get('change') if r['json_valid'] else None
        if p not in LABELS:p=None
        assert (p==g['change'])==r['change_correct']
        explicit[r['run']].append(dict(question_id=r['question_id'],pair_id=r['pair_id'],group=r['group'],truth=g['change'],prediction=p))
    assert len(raw_e6)==2912 and len(explicit)==13 and all(len(rs)==len({r['question_id'] for r in rs})==64 for rs in explicit.values())
    p=summarize(primary);assert (p['questions'],p['groups'],p['correct'])==(2006,132,659)
    score={r:summarize(v) for r,v in explicit.items()}
    write_jsonl(OUT/'main_derived_changes.jsonl',primary)
    write_jsonl(OUT/'explicit_E6_changes.jsonl',[dict(r,checkpoint=k) for k,v in sorted(explicit.items()) for r in v])
    report=dict(main_derived=p,E6_explicit=score,protocol_sha256=sha256(EXP/'protocol.json'),
                response_files_sha256={f:sha256(OUT/f) for f in ('main_derived_changes.jsonl','explicit_E6_changes.jsonl')})
    dump(OUT/'summary.json',report)
    print('MAIN',p['question_pooled'],p['per_class'],'BASE_DIRECT',score['base']['question_pooled'],flush=True)


if __name__=='__main__':run()
