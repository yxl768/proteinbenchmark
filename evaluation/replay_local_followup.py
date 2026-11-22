"""Recompute the local follow-up tables from the compact, evaluator-only packet."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line]


def check(value, reason):
    if not value:
        raise ValueError(reason)


def grouped(rows, values):
    check(len(rows) == len(values), 'Mismatched denominator')
    protein = defaultdict(list)
    for row, v in zip(rows, values):
        protein[row['block_id'], row['pair_id']].append(v)
    blocks = defaultdict(list)
    for (block, _), group in protein.items():
        blocks[block].append(sum(group)/len(group))
    means = np.array([np.mean(blocks[k]) for k in sorted(blocks)])
    if not len(means):
        return {'mean': None, 'ci95': None, 'blocks': 0}
    draws = np.random.default_rng(20261106).integers(len(means), size=(5000,len(means)))
    ci = np.quantile(means[draws].mean(axis=1), [.025,.975]).tolist() if len(means)>1 else None
    return dict(mean=float(means.mean()), ci95=ci, blocks=len(means))


def check_stat(result, reference):
    check(result['blocks'] == reference['blocks'], 'Block denominator differs')
    for key in ('mean','ci95'):
        if result[key] is None or reference[key] is None:
            check(result[key] == reference[key], 'Unavailable metric differs')
        else:
            check(np.allclose(result[key], reference[key], atol=1e-12, rtol=0), 'Statistic differs: '+key)


def parsed(text):
    text = text.strip()
    if text.startswith('```'):
        parts = text.splitlines()
        check(parts[-1] == '```', 'Broken JSON fence')
        text = '\n'.join(parts[1:-1])
    return json.loads(text)


def verify_qwen(path, reference):
    records = lines(path/'qwen_states.jsonl')
    check(len({r['request'] for r in records}) == len(records) == reference['requests_per_model'], 'Qwen request coverage')
    questions = defaultdict(dict)
    for r in records:
        r['true_d'] = math.dist(*r['points'])
        for model in ('9B','27B'):
            pred = parsed(r['raw'][model])
            right = not pred['abstain'] and pred['answer'] == ('contact' if r['true_d'] < 8 else 'no_contact')
            ev = pred.get('evidence') or {}
            d = ev.get('distance_angstrom')
            valid = isinstance(d, (float,int)) and type(d) is not bool and ev.get('atom_pair') in (r['atoms'],r['atoms'][::-1])
            good = right and valid and abs(d-r['true_d']) <= .5 and ((d < 8.) == (pred['answer'] == 'contact'))
            r[model] = [right, good, d if valid and not pred['abstain'] else None]
        questions[r['q']][r['state']] = r
    summary = []
    direction = Counter()
    for states in questions.values():
        a,b = states['A'],states['B']
        changed = (a['true_d'] < 8.) != (b['true_d'] < 8.)
        rec = dict(pair_id=a['pair_id'], block_id=a['block_id'], changed=changed)
        for model in ('9B','27B'):
            rec[model] = [a[model][i] and b[model][i] for i in (0,1)]
            x,y = a[model][2], b[model][2]
            if changed and x is not None and y is not None:
                direction[model,'direction_correct'] += (x-y)*(a['true_d']-b['true_d'])>0
                direction[model,'threshold_pair_correct'] += (x<8.,y<8.) == (a['true_d']<8.,b['true_d']<8.)
            if changed:
                direction[model,'label_pair_correct'] += rec[model][0]
        summary.append(rec)
    for subset, wanted in [('all',None), ('changed',True), ('stable',False)]:
        rows = [r for r in summary if wanted is None or r['changed'] == wanted]
        ref = reference['scores'][subset]
        for i, field in enumerate(('correct','evidence_correct')):
            for model in ('9B','27B'):
                values = [r[model][i] for r in rows]
                check(sum(values) == ref['models'][model][field]['count'], 'Qwen numerator')
                check_stat(grouped(rows, values), ref['models'][model][field])
            check_stat(grouped(rows, [int(r['27B'][i])-int(r['9B'][i]) for r in rows]), ref['delta_27b_minus_9b'][field])
    for model, fields in reference['changed_distance_counts'].items():
        for k,v in fields.items():
            check(v == direction[model,k], 'Qwen direction evidence')
    return {'raw_model_answers_reparsed':2*len(records), 'paired_questions':len(summary)}


def verify_native(path, reference):
    native = lines(path/'native_outputs.jsonl')
    lookup = {}
    for r in native:
        try:
            parsed(r['raw'])
        except json.JSONDecodeError:
            pass
        else:
            raise ValueError('Native answer passed JSON parsing')
        lookup[r['request']] = r
    check(len(lookup) == len(native), 'Duplicate native request')
    for c, result in reference['conditions'].items():
        items = [r for r in native if r['condition'] == c]
        check(len(items) == result['responses'] and len({r['raw'] for r in items}) == result['unique_texts'] and
              sum(r['tokens'] == 512 for r in items) == result['at_512_tokens'], 'Native condition mismatch')
    counts = defaultdict(Counter)
    for record in lines(path/'native_comparisons.jsonl'):
        a, b = lookup[record['left']], lookup[record['right']]
        check(a['q'] == b['q'] == record['question_id'], 'Different native questions')
        v = counts[record['contrast']]
        v['comparisons'] += 1
        for key,name in [('raw','identical_text'),('input','identical_input'),('prompt','identical_prompt')]:
            same = a[key] == b[key]
            check(same == record[name], 'Incorrect native comparison')
            v[name] += same
        valid = a['feature'] is not None and b['feature'] is not None
        v['comparable_feature_hashes'] += valid
        v['identical_feature_hash'] += valid and a['feature'] == b['feature']
    check(dict(counts) == reference['comparisons'], 'Native comparison counts')
    return {'raw_format_failures_replayed':len(native), 'raw_text_comparisons':sum(v['comparisons'] for v in counts.values())}


def verify_reconstruction(path, reference):
    units = defaultdict(dict)
    for r in lines(path/'reconstruction_states.jsonl'):
        check(r['s'] not in units[r['q']], 'Duplicate reconstruction state')
        units[r['q']][r['s']] = r
    questions = []
    for q, states in units.items():
        a,b = states['A'],states['B']
        truth = [math.dist(*s['original']) for s in (a,b)]
        ds = [math.dist(*s['decoded']) for s in (a,b) if s['decoded'] is not None]
        check(len(ds) in (0,2), 'Reconstruction A/B support differs')
        correct = len(ds)==2 and (truth[0]<8.,truth[1]<8.) == (ds[0]<8.,ds[1]<8.)
        questions.append(dict(q=q, pool=a['pool'], block_id=a['block_id'], pair_id=a['pair_id'], eligible=bool(ds),
              changed=(truth[0]<8.) != (truth[1]<8.), correct=correct,
              linear_correct=all(s['linear'] == int(d<8.) for s,d in zip((a,b),truth)),
              mae=sum(abs(x-y) for x,y in zip(ds,truth))/2 if ds else None,
              delta=abs((ds[1]-ds[0])-(truth[1]-truth[0])) if ds else None))
    for pool, table in reference['pools'].items():
        all_rows = [r for r in questions if r['pool']==pool]
        eligible = [r for r in all_rows if r['eligible']]
        for name,rows,field in [('coverage_limited_all_scheduled',all_rows,'correct'),('eligible',eligible,'correct'),
                ('eligible_changed',[r for r in eligible if r['changed']],'correct'), ('eligible_stable',[r for r in eligible if not r['changed']],'correct'),
                ('eligible_distance_MAE_angstrom',eligible,'mae'),('eligible_delta_MAE_angstrom',eligible,'delta')]:
            ref = table[name]
            check(len(rows) == ref['questions'] and len({r['pair_id'] for r in rows}) == ref['pairs'], 'Reconstruction denominator')
            if field == 'correct':
                check(sum(r[field] for r in rows) == ref['numerator'], 'Reconstruction numerator')
            check_stat(grouped(rows,[r[field] for r in rows]), ref)
    same_support = [r for r in questions if r['pool']=='main_heldout' and r['eligible']]
    comparison = {}
    for label, group in [('all',same_support), ('changed',[r for r in same_support if r['changed']])]:
        comparison[label] = dict(questions=len(group), decoded_count=sum(r['correct'] for r in group), linear_count=sum(r['linear_correct'] for r in group),
            linear=grouped(group, [r['linear_correct'] for r in group]),
            reconstruction_minus_linear=grouped(group,[int(r['correct'])-int(r['linear_correct']) for r in group]))
    return dict(questions_recomputed=len(questions), matched_ESM3_linear_probe=comparison)


def verify_motion(path, ref):
    with np.load(path/'motion_readouts.npz', allow_pickle=False) as archive:
        z = dict(archive)
        valid = z['support']
        check(int(valid.sum()) == ref['supported_states'] and len(valid) == ref['geometry_states'], 'Motion support')
        endpoints = {}
        for i in np.flatnonzero(valid):
            for k,p in enumerate(z['positions'][i]):
                key = (str(z['pairs'][i]), str(z['states'][i]), int(p))
                value = (int(z['tokens_before'][i,k]), int(z['tokens_after'][i,k]))
                check(endpoints.setdefault(key,value) == value, 'Repeated endpoint mismatch')
        changed = sum(a!=b for a,b in endpoints.values())
        check(len(endpoints) == ref['unique_endpoint_tokens'] and changed == ref['changed_endpoint_tokens'], 'Motion token statistics')
        for i,tag in enumerate(z['head_names']):
            a,b = z['pred_before'][i,valid],z['pred_after'][i,valid]
            check(ref['predictions_by_head'][str(tag)] == {'states':len(a),'changed':int((a!=b).sum())}, 'Motion head statistics')
        r,t = z['rotation'],z['translation']
        points = z['points']; moved=(points @ r.T+t).astype(np.float32).astype(float)
        d0,d1 = (np.linalg.norm(x[:,0]-x[:,1],axis=1) for x in (points,moved))
        check(np.allclose(r@r.T,np.eye(3)) and abs(np.linalg.det(r)-1)<1e-12 and
              int(((d0<8.)!=(d1<8.)).sum()) == ref['geometry_labels_changed'] and
              abs(abs(d0-d1).max()-ref['max_distance_drift_angstrom'])<1e-10, 'Motion geometry')
        check(np.array_equal(z['qids'][::2],z['qids'][1::2]) and (z['states'][::2]=='A').all() and (z['states'][1::2]=='B').all(), 'Bad motion A/B pairing')
        rows=[{'pair_id':str(z['pairs'][i]), 'block_id':str(z['blocks'][i])} for i in range(0,len(valid),2)]
        effects={}
        truth=(d0<8.).astype(int)
        for i,tag in enumerate(z['head_names']):
            a,b=((v[i]==truth).reshape(-1,2).all(axis=1).astype(int) for v in (z['pred_before'],z['pred_after']))
            effects[str(tag)]=dict(questions=len(rows),previously_correct_now_wrong=int(((a==1)&(b==0)).sum()),
                previously_wrong_now_correct=int(((a==0)&(b==1)).sum()),after_minus_before=grouped(rows,b-a))
    return dict(head_predictions_compared=ref['prediction_comparisons'], unique_endpoints_compared=len(endpoints),pair_score_effects=effects)


def verify_auxiliary(path, reference):
    rows = lines(path/'auxiliary_cases.jsonl')
    counts = defaultdict(Counter)
    for r in rows:
        ds = r['distances']
        def classify(a,b):
            if r['task']=='distance':
                return 'stable' if abs(b-a)<=.5 else ('decreased' if b<a else 'increased')
            cutoff = 4.5 if r['tier']=='basic_symmetric_heavy_interface' else 8.
            return ('absent','gained','lost','retained')[int(a<cutoff)*2+int(b<cutoff)]
        pred = {'geometry':classify(ds['A'],ds['B']), 'reuse_state_A':classify(ds['A'],ds['A'])}
        if r['task']=='interface':
            a,b = (r['directional_distances'][s] for s in 'AB')
            pred.update(orientation_ij=classify(a[0],b[0]), orientation_ji=classify(a[1],b[1]), symmetric_chain_exchange=classify(min(a[::-1]),min(b[::-1])))
        check(pred == r['predictions'] and pred['geometry'] == r['truth'], 'Auxiliary geometry case')
        for k,v in pred.items():
            for level in ('all',r['tier']):
                counts[r['pool'],r['task'],level][k] += v==r['truth']
    for (pool,task,level),values in counts.items():
        check(dict(values) == reference['pools'][pool][task][level]['correct'], 'Auxiliary control totals')
    return {'auxiliary_cases_recomputed':len(rows)}


def verify_native_features(path, reference):
    rows=lines(path/'native_state_norms.jsonl')
    keys={(r['pair_id'],r['state'],r['comparison']) for r in rows}
    check(len(keys)==len(rows)==reference['protein_pairs']*6,'Native feature comparison coverage')
    for mode,ref in reference['by_comparison'].items():
        selected=[r for r in rows if r['comparison']==mode]
        ratios=[math.sqrt(r['difference_squared_norm']/r['reference_squared_norm']) for r in selected]
        check(len(selected)==ref['directed_states'] and sum(r['bitwise_equal'] for r in selected)==ref['exact_repeats'], 'Native feature counts')
        check(np.allclose([np.median(ratios),min(ratios),max(ratios)],
              [ref['median_relative_frobenius'],ref['min_relative_frobenius'],ref['max_relative_frobenius']],rtol=1e-13,atol=0), 'Native feature ratio')
        for row,ratio in zip(selected,ratios):
            check(math.isclose(ratio,row['relative_frobenius'],rel_tol=1e-13) and
                  math.isclose(math.sqrt(row['difference_squared_norm']/row['elements']),row['rms'], rel_tol=1e-13),'Native feature evidence')
    return {'directed_feature_comparisons_recomputed':len(rows)}


def replay(path):
    for name,digest in read(path/'SHA256.json').items():
        check(hashlib.sha256((path/name).read_bytes()).hexdigest()==digest, 'Checksum differs: '+name)
    refs = read(path/'reference.json')
    identity=read(path/'dplm2_identity_pairs.json')
    ref=refs['dplm2_identity']
    check(len({r['pair_id'] for r in identity})==len(identity)==ref['pairs'], 'Identity control cohort')
    for key in ('states','endpoint_entries','changed_endpoint_entries','head_comparisons','changed_predictions','forwards'):
        check(sum(r[key] for r in identity)==ref[key], 'Identity control totals')
    return dict(qwen=verify_qwen(path,refs['qa']['matched_qwen']), native=verify_native(path,refs['qa']['prot2chat']),
                reconstruction=verify_reconstruction(path,refs['reconstruction']), motion=verify_motion(path,refs['motion']),
                auxiliary=verify_auxiliary(path,refs['auxiliary']), native_features=verify_native_features(path,refs['native_features']),dplm2_identity_pairs_checked=len(identity))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(replay(parser.parse_args().root), ensure_ascii=False, indent=2))
