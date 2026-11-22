"""Explicitly exploratory original-MD metrics, without modifying frozen scoring."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from statistics import mean
from zipfile import ZipFile
from zoneinfo import ZoneInfo
from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256
from evaluation.pocket_family_blind_20261115 import freeze

OUT=ROOT/'review/guide_completion_20261116'
PACKETS=['native_completion_20261116','aperture_distance_20261116']


def declare():
    p=OUT/'extended_metrics_protocol.json'
    if p.exists():
        original=load(p)['script_sha256']
        if original != sha256(__file__):
            amendment=load(OUT/'extended_metrics_protocol_amendment.json')
            assert amendment['previous_script_sha256']==original and amendment['script_sha256']==sha256(__file__)
        return
    freeze(p,dict(declared_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        status='Exploratory descriptive extension after native outputs were scored; not a new prospective preregistration.',
        classification='Same JSON-level categorical semantics as frozen score_row. Missing/invalid/out-of-enum labels remain incorrect. Balanced accuracy is mean recall over classes actually present in truth; macro-F1 uses those same classes. Publish all supports. Incomplete-evidence conditions remain separate.',
        grouping='Native tasks separated by biological family and condition. Aperture reports pooled class metrics and per-family class metrics; six-group macro accuracy also retained by the original scorer. No cross-task accuracy pooling or new CI.',
        numeric='Delta MAE only for both finite reported distances on paired/facts/swapped/se3/identical_A. Publish finite-pair coverage and fixed denominator. Missing/sequence and single-state requests excluded from this two-state numeric metric.',
        efficiency='Exact archived input/output token counts and native per-request inference wall seconds. Do not fabricate Qwen per-request latency or cash costs from batch logs.',
        original_scoring_changed=False,script_sha256=sha256(__file__)))


def categorical(truth,pred):
    classes=sorted(set(truth));stats=[]
    for c in classes:
        support=sum(x==c for x in truth)
        tp=sum(x==c and y==c for x,y in zip(truth,pred))
        fp=sum(x!=c and y==c for x,y in zip(truth,pred))
        fn=support-tp
        stats.append(dict(label=c,support=support,tp=tp,fp=fp,fn=fn,recall=tp/support,
                          precision=tp/(tp+fp) if tp+fp else 0.,f1=2*tp/(2*tp+fp+fn)))
    return dict(n=len(truth),correct=sum(x==y for x,y in zip(truth,pred)),
                accuracy=mean(x==y for x,y in zip(truth,pred)) if truth else None,
                balanced_accuracy=mean(s['recall'] for s in stats) if stats else None,
                macro_F1_present_classes=mean(s['f1'] for s in stats) if stats else None,
                truth_class_counts=dict(Counter(truth)),invalid_or_absent_predictions=sum(x is None for x in pred),classes=stats)


def main():
    declare()
    receipt=load(OUT/'received_complete/transfer_receipt.json')
    assert sha256(receipt['saved_path'])==receipt['remote_sha256']
    reports={}
    with ZipFile(receipt['saved_path']) as z:
        for packet in PACKETS:
            exp=ROOT/'experiments'/packet;scored=ROOT/'review'/packet/'scored'
            summary=load(scored/'summary.json');assert summary['complete']
            rows=read_jsonl(scored/'per_request.jsonl');targets={t['request_id']:t for t in read_jsonl(exp/'targets_private.jsonl')}
            raw={r['request_id']:r for name in z.namelist() if name.startswith(packet+'/results/') and '/responses/' in name and name.endswith('.json') for r in [json.loads(z.read(name))]}
            assert len(raw)==len(rows)==summary['actual_generations']
            subsets=defaultdict(list)
            for r in rows:
                subsets[(r['group'],r['condition'])].append(r)
                if packet.startswith('aperture'):subsets[('all_six_groups',r['condition'])].append(r)
            records=[]
            for (group,condition),rr in sorted(subsets.items()):
                truths=[];preds=[];state_truth=[];state_pred=[];deltas=[];pair_total=0
                for r in rr:
                    t=targets[r['request_id']];p=r['parsed']
                    if not t['side']:
                        expected='insufficient_evidence' if t['insufficient'] else t['change']
                        enum={'increased','decreased','stable'} if t['task']=='gate' else {'gained','lost','retained','absent'}
                        value=p.get('change')
                        truths.append(expected);preds.append(value if r['json_valid'] and isinstance(value,str) and value in enum|{'insufficient_evidence'} else None)
                    if t['task']!='gate':
                        for side in ([t['side']] if t['side'] else ['A','B']):
                            absent=condition=='sequence' or (condition=='missing' and side=='B')
                            state_truth.append('insufficient_evidence' if absent else t['states'][side]['answer'])
                            value=p.get('answer' if t['side'] else 'answer_'+side)
                            state_pred.append(value if r['json_valid'] and isinstance(value,str) and value in {'contact','no_contact','insufficient_evidence'} else None)
                    if condition in {'paired','facts','swapped','se3','identical_A'}:
                        pair_total+=1;pa,pb=p.get('distance_A'),p.get('distance_B')
                        if all(type(x) in (int,float) and math.isfinite(x) for x in [pa,pb]):
                            deltas.append(abs((pb-pa)-(t['states']['B']['distance']-t['states']['A']['distance'])))
                records.append(dict(group=group,condition=condition,requests=len(rr),
                    diagnostic_missing_evidence=condition in {'sequence','missing'},change_metrics=categorical(truths,preds),
                    state_label_metrics=categorical(state_truth,state_pred),
                    delta_distance=dict(required_pairs=pair_total,finite_pairs=len(deltas),conditional_MAE_A=mean(deltas) if deltas else None),
                    input_tokens=sum(raw[r['request_id']]['input_tokens'] for r in rr),output_tokens=sum(raw[r['request_id']]['output_tokens'] for r in rr),
                    inference_wall_seconds=sum(raw[r['request_id']]['inference_seconds'] for r in rr) if all('inference_seconds' in raw[r['request_id']] for r in rr) else None))
            report=dict(exploratory=True,archive_sha256=receipt['remote_sha256'],records=records,
                        total_requests=len(rows),input_tokens=sum(r['input_tokens'] for r in raw.values()),
                        output_tokens=sum(r['output_tokens'] for r in raw.values()),
                        native_inference_seconds=sum(r['inference_seconds'] for r in raw.values()) if all('inference_seconds' in r for r in raw.values()) else None,
                        original_scoring_changed=False,script_sha256=sha256(__file__))
            if packet.startswith('aperture'):
                qs=load(exp/'questions_private.json');report['constant_stable_class_metrics']=categorical([q['change'] for q in qs],['stable']*len(qs))
            dump(scored/'extended_metrics.json',report);reports[packet]=report
    dump(OUT/'extended_metrics.json',reports)
    print({k:dict(requests=v['total_requests'],input_tokens=v['input_tokens'],output_tokens=v['output_tokens']) for k,v in reports.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--declare',action='store_true');a=p.parse_args()
    declare() if a.declare else main()
