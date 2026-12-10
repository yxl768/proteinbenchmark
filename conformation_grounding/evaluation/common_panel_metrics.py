"""Compare archived systems on the same questions and verify probe support panels."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np
from frozen.pairs import metric


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def summarize(part, field):
    m = metric(part, field)
    return dict(questions=m['n'], pairs=m['pairs'], groups=m['blocks'], success=m['sum'],
                micro=m['sum']/m['n'], macro=m['group_macro'], ci95=m['CI95'])


def compute(scores, base, output):
    base, output = Path(base), Path(output)
    contact = scores['contact']
    native = [r for r in scores['prot2chat'] if r['request']['condition'] == 'native_structure']
    original = {r['request']['request_id']: r['request'] for r in contact}
    for row in native:
        q = row['request']; origin = original[q['origin_request_id']]
        for key in ('question_id', 'pair_id', 'block_id', 'state', 'answer', 'distance_angstrom', 'atom_pair'):
            if q[key] != origin[key]:
                raise ValueError('Common-panel target mismatch: '+key)
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in contact + native:
        q = row['request']
        grouped[row['model']][q['question_id']][q['state']] = row
    common = set.intersection(*(set(v) for v in grouped.values()))
    if len(common) != 146:
        raise ValueError('Common contact panel changed')
    qa_table = []
    for model, questions in sorted(grouped.items()):
        pairs = []
        for qid, states in questions.items():
            if set(states) != {'A','B'}:
                raise ValueError('Incomplete state pair')
            a, b = states['A'], states['B']; q = a['request']
            pairs.append(dict(question_id=qid, pair_id=q['pair_id'], block_id=q['block_id'],
                changed=q['answer'] != b['request']['answer'],
                pair_correct=all(r['score']['correct'] for r in states.values()),
                evidence_pair_correct=all(r['score']['evidence_correct'] for r in states.values())))
        for panel, population in [('evaluated',pairs),('common_146',[p for p in pairs if p['question_id'] in common])]:
            for subset, part in [('all',population),('changed',[r for r in population if r['changed']]),
                                 ('stable',[r for r in population if not r['changed']])]:
                for field in ('pair_correct','evidence_pair_correct'):
                    qa_table.append(dict(model=model,panel=panel,subset=subset,metric=field,**summarize(part,field)))
    pred = np.load(base/'results/probes/predictions.npz')
    support = np.load(base/'results/probes/support.npz')
    labels = rows(base/'labels_private/probes/evaluation_rows_private.jsonl')
    valid = np.logical_and.reduce([support[k] for k in support.files])
    indexes = defaultdict(list)
    for i, r in enumerate(labels):
        indexes[r['question_id']].append(i)
    supported = {q for q, ix in indexes.items() if len(ix)==2 and valid[ix].all()}
    if len(supported)!=1991:
        raise ValueError('Probe common support changed')
    archives = json.loads((base/'results/probes/summary.json').read_text(encoding='utf-8'))
    probe_table=[]; reproduced=0
    tracks=sorted({name.rsplit('_h',1)[0] for name in pred.files})
    for track in tracks:
        for capacity, names in [('linear',[track+'_h0_s7']),
                                ('MLP32_mean3',[track+'_h32_s'+str(s) for s in (7,17,27)])]:
            pairs=[]
            for qid, ix in indexes.items():
                r=labels[ix[0]]
                if len(ix)!=2:raise ValueError('Probe state inventory')
                good=[all(int(pred[name][i])==labels[i]['target'] for i in ix) for name in names]
                pairs.append(dict(question_id=qid,pair_id=r['pair_id'],block_id=r['block_id'],
                    changed=r['change'] in ('gained','lost'),correct=float(np.mean(good))))
            for panel,population in [('all_2006',pairs),('common_1991',[p for p in pairs if p['question_id'] in supported])]:
                for subset,part in [('all',population),('changed',[r for r in population if r['changed']]),
                                    ('stable',[r for r in population if not r['changed']])]:
                    result=summarize(part,'correct')
                    if panel=='common_1991':
                        old=archives['common_support_sensitivity'][track+'_'+capacity][subset]
                        if not (math.isclose(result['macro'],old['mean'],abs_tol=1e-12) and
                                math.isclose(result['micro'],old['micro'],abs_tol=1e-12) and
                                result['questions']==old['questions'] and result['groups']==old['blocks']):
                            raise ValueError('Archived common probe estimate mismatch')
                        reproduced+=1
                    probe_table.append(dict(model=track,capacity=capacity,panel=panel,subset=subset,**result))
    result=dict(qa=qa_table,probes=probe_table,common_qa_question_ids=sorted(common),
        common_probe_question_ids=sorted(supported),excluded_probe_question_ids=sorted(set(indexes)-supported),
        archived_common_probe_estimates_verified=reproduced,additional_model_answers=0,
        bootstrap=dict(draws=5000,seed=20261127,unit='original group; question -> conformation pair -> group'),
        qa_coverage_kind='evaluated questions; unevaluated questions are not capability failures',
        probe_seed_aggregation='Three MLP seeds averaged within each question before pair/group averaging')
    output.mkdir(parents=True,exist_ok=True)
    (output/'common_panel_metrics.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
    for name,table in [('common_qa.csv',qa_table),('common_probes.csv',probe_table)]:
        with (output/name).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    return dict(common_qa_questions=len(common),common_probe_questions=len(supported),
                archived_probe_estimates_verified=reproduced,qa_rows=len(qa_table),probe_rows=len(probe_table))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    from reproduce import BASE, replay_answers, load
    registry=[d for d in load(BASE/'data_manifest/dataset_registry.json') if d['id'] in ('contact','prot2chat')]
    _,_,_,scores=replay_answers(registry)
    print(json.dumps(compute(scores,BASE,args.output)))
