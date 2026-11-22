"""Score paired invariance and probability calibration from original Slurm generations."""
from collections import defaultdict
import json
import math
from statistics import mean
from zipfile import ZipFile

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.score_e6_20261113 import score_row
from evaluation.score_remaining_units_20261120 import E6, NATIVE, indexed, lse
from evaluation.supplementary_metrics_20261113 import describe, finite

OUT = ROOT/'review/guide_reaudit_20261121'
PREVIOUS = ROOT/'review/remaining_units_20261120'
ARCHIVE = PREVIOUS/'received/remaining_experiments_20261121_111209.zip'
ARCHIVE_SHA = 'dd2a106e2b5ee9b8877e142e471b814c9091df74f00f3a8e3cbd00e492276557'


def native_metrics(rows):
    def averaged(rs):
        fields = ('restricted_correct','greedy_correct','option_mass','conditional_brier','six_class_brier',
                  'conditional_nll','six_class_nll','conditional_confidence')
        return {k: mean(r[k] for r in rs) for k in fields}
    def curve(rs):
        ranked = sorted(rs,key=lambda r:-r['conditional_confidence'])
        out = []
        for fraction in (.25,.5,.75,1):
            threshold = ranked[math.ceil(fraction*len(rs))-1]['conditional_confidence']
            accepted = [r for r in rs if r['conditional_confidence']>=threshold]
            out.append(dict(target_coverage=fraction,threshold=threshold,accepted=len(accepted),total=len(rs),
                coverage=len(accepted)/len(rs),errors=sum(not r['restricted_correct'] for r in accepted),
                error_rate=mean(not r['restricted_correct'] for r in accepted)))
        return out
    result = {}
    for cond in sorted({r['condition'] for r in rows}):
        subset = [r for r in rows if r['condition']==cond]
        groups = {g:[r for r in subset if r['group']==g] for g in sorted({r['group'] for r in subset})}
        per = {g:averaged(v) for g,v in groups.items()}
        assert len(subset)==52 and len({r['question_id'] for r in subset})==26 and len(groups)==3
        result[cond] = dict(responses=len(subset),questions=26,groups=3,micro=averaged(subset),
            by_group=per,group_denominators={g:len(v) for g,v in groups.items()},
            group_macro={k:mean(m[k] for m in per.values()) for k in next(iter(per.values()))},
            selective_risk=curve(subset),by_group_selective_risk={g:curve(v) for g,v in groups.items()})
    return result


def e6_metrics(rows, truth):
    invariance, distances = [], []
    runs = sorted({r['run'] for r in rows}); assert len(runs)==13
    summary = {}
    for run in runs:
        records = {(r['question_id'],r['condition']):r for r in rows if r['run']==run}
        assert len(records)==224
        for (qid,cond),r in sorted(records.items()):
            if cond=='paired':
                gold = truth[qid]
                pred = r['parsed']
                actual = [gold['targets'][s]['distance'] for s in 'AB']
                values = [pred.get('distance_'+s) for s in 'AB']
                ok = all(finite(v) for v in values)
                distances.append(dict(run=run,question_id=qid,group=r['group'],change=gold['change'],
                    stratum='changed' if gold['change'] in {'gained','lost'} else 'stable',
                    schema_valid=r['schema_valid'],triplet_correct=r['labels_correct'] and r['change_correct'],
                    complete=r['complete_answer_correct'],two_finite_distances=ok,
                    pair_mean_absolute_error_A=mean(abs(v-a) for v,a in zip(values,actual)) if ok else None,
                    delta_absolute_error_A=abs((values[1]-values[0])-(actual[1]-actual[0])) if ok else None))
            elif cond in ('se3','renumber'):
                normal=records[qid,'paired']
                assert normal['group']==r['group'] and normal['pair_id']==r['pair_id']
                both_schema = normal['schema_valid'] and r['schema_valid']
                keys = ('answer_A','answer_B','change')
                agree = all(normal['parsed'].get(k)==r['parsed'].get(k) for k in keys)
                invariance.append(dict(run=run,question_id=qid,group=r['group'],condition=cond,
                    original_request=normal['request_id'],transformed_request=r['request_id'],
                    both_schema=both_schema,both_schema_and_same_labels=both_schema and agree,
                    both_triplets_correct=all(t['labels_correct'] and t['change_correct'] for t in (normal,r)),
                    both_complete=normal['complete_answer_correct'] and r['complete_answer_correct']))
        arm = {}
        for cond in ('se3','renumber'):
            rs=[r for r in invariance if r['run']==run and r['condition']==cond]
            assert len(rs)==16
            arm[cond]={k:describe(rs,k) for k in ('both_schema','both_schema_and_same_labels','both_triplets_correct','both_complete')}
            n=arm[cond]['both_schema']['success']
            arm[cond]['agreement_given_both_schema']=arm[cond]['both_schema_and_same_labels']['success']/n if n else None
        arm['by_truth']={}
        for label in ('changed','stable'):
            rs=[r for r in distances if r['run']==run and r['stratum']==label]
            assert rs
            valid=[r for r in rs if r['two_finite_distances']]
            arm['by_truth'][label]=dict(total=len(rs),finite_pairs=len(valid),triplet=describe(rs,'triplet_correct'),complete=describe(rs,'complete'),
                finite_groups=len({r['group'] for r in valid}),
                pair_mean_absolute_error_A=mean(r['pair_mean_absolute_error_A'] for r in valid) if valid else None,
                delta_absolute_error_A=mean(r['delta_absolute_error_A'] for r in valid) if valid else None)
        summary[run]=arm
    assert len(invariance)==416 and len(distances)==832
    write_jsonl(OUT/'e6_invariance_pairs.jsonl',invariance)
    write_jsonl(OUT/'e6_paired_distances.jsonl',distances)
    return summary


def run():
    assert sha256(ARCHIVE)==ARCHIVE_SHA
    scored=PREVIOUS/'scored'/ARCHIVE.stem
    e6=ROOT/'experiments/e6_adapter_20261111'
    nq=ROOT/'experiments'/NATIVE
    req=indexed(e6/'evaluation_requests.jsonl'); truth=indexed(e6/'evaluation_targets_private.jsonl','question_id')
    native_req=indexed(nq/'requests.jsonl'); native_gold=indexed(nq/'targets_private.jsonl')
    es={(v['run'],v['request_id']):v for v in read_jsonl(scored/(E6+'.jsonl'))}
    ns=indexed(scored/(NATIVE+'.jsonl')); native=[]; results=[]; seen=set()
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        for name in z.namelist():
            if '/responses/' not in name or not name.endswith('.json'): continue
            study=name.split('/')[0]
            if study not in (E6,NATIVE):continue
            r=json.loads(z.read(name));rid=r['request_id']
            if study==E6:
                key='base' if r['checkpoint']=='base' else r['arm']+'/'+r['checkpoint']
                assert (key,rid) not in seen
                seen.add((key,rid))
                data=score_row(req[rid],truth[req[rid]['question_id']],r)
                assert all(es[key,rid][k]==v for k,v in data.items())
                results.append(dict(data,run=key));continue
            q=native_req[rid];gold=native_gold[rid]['expected']
            assert ns[rid]['expected']==gold and q['prompt_sha256']==r['prompt_sha256']
            logits={q['options'][k]:lse(v) for k,v in r['option_scores'].items()}
            assert len(logits)==5 and gold in logits
            legal=lse(list(logits.values())); vocab=r['vocabulary_logsumexp']
            cond={k:math.exp(v-legal) for k,v in logits.items()};probs={k:math.exp(v-vocab) for k,v in logits.items()}
            mass=sum(probs.values());other=1-mass
            top=max(cond,key=cond.get);assert abs(sum(cond.values())-1)<1e-6 and 0<=other<=1
            assert abs(ns[rid]['option_mass']-mass)<1e-7 and ns[rid]['restricted_category']==top
            native.append(dict(request_id=rid,question_id=q['question_id'],group=q['group'],condition=q['condition'],
                permutation=q['permutation'],gold=gold,conditional_probs=cond,full_probs=probs,other_probability=other,
                restricted_correct=top==gold,greedy_correct=ns[rid]['greedy_correct'],option_mass=mass,conditional_confidence=cond[top],
                conditional_brier=sum((p-int(k==gold))**2 for k,p in cond.items()),
                six_class_brier=other**2+sum((p-int(k==gold))**2 for k,p in probs.items()),
                conditional_nll=legal-logits[gold],six_class_nll=vocab-logits[gold]))
    assert seen==set(es) and len(results)==2912 and len(native)==len(ns)==len({r['request_id'] for r in native})==208
    write_jsonl(OUT/'native_probability_rows.jsonl',sorted(native,key=lambda v:v['request_id']))
    files=[e6/'evaluation_requests.jsonl',e6/'evaluation_targets_private.jsonl',nq/'requests.jsonl',nq/'targets_private.jsonl',
           scored/(E6+'.jsonl'),scored/(NATIVE+'.jsonl'),ROOT/'evaluation/score_e6_20261113.py',ROOT/'evaluation/guide_reaudit_metrics_20261121.py']
    data=dict(archive_sha256=ARCHIVE_SHA,input_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        e6=e6_metrics(results,truth),native=native_metrics(native))
    dump(OUT/'summary.json',data)
    print('E6',len(results),'native',len(native),'invariance',416,'paired',832,flush=True)


if __name__=='__main__':run()
