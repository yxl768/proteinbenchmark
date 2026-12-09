"""Matched correctness, evidence quality and measured compute on the frozen gate panels."""
from collections import Counter, defaultdict
import json
import math
from statistics import mean
from zipfile import ZipFile

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl


PANELS=['functional_gate_qa_20261122','functional_gate_stable_qa_20261123','guide_gate_controls_20261123']
OUT=ROOT/'review/guide_gap_audit_20261123'
LABELS={'increased','decreased','stable'}
REVERSE={'increased':'decreased','decreased':'increased','stable':'stable'}
TRANSFORMS=['swapped','se3','renumber','anonymous','matching_hint','conflicting_hint']


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def direction(a,b):
    return 'increased' if b-a>.5 else 'decreased' if b-a<-.5 else 'stable'


def describe(observations):
    fields=Counter()
    errors=[]
    for r,t in observations:
        d=r['parsed']
        refusal=r['json_valid'] and d.get('change')=='insufficient_evidence'
        status='strict_refusal' if r['schema_valid'] and refusal else 'valid_answer' if r['schema_valid'] else 'format_failure'
        fields[status]+=1
        fields['explicit_insufficiency_in_json']+=int(refusal)
        fields['expected_insufficiency']+=int(t['insufficient'])
        fields['correct_on_answered']+=int(status=='valid_answer' and r['complete_answer_correct'])
        fields['full']+=int(r['complete_answer_correct'])
        fields['strict_refusal_correct']+=int(status=='strict_refusal' and r['complete_answer_correct'])
        fields['direction_correct']+=int(r['change_correct'] is True)
        fields['direction_applicable']+=int(t['side'] is None)
        fields['witness_set_correct']+=int(r['witnesses_correct'])
        fields['json']+=int(r['json_valid'])
        fields['schema']+=int(r['schema_valid'])
        fields['token_limit']+=int(r['at_limit'])
        fields['missing_response']+=int(r['missing'])
        for s in ([t['side']] if t['side'] else ['A','B']):
            if r['condition']=='sequence' or (r['condition']=='missing' and s=='B'):
                continue
            fields['measured_states_expected']+=1
            val=d.get('distance' if t['side'] else 'distance_'+s)
            if finite(val):
                errors.append(abs(val-t['states'][s]['distance']))
        a,b=d.get('distance_A'),d.get('distance_B')
        if finite(a) and finite(b) and d.get('change') in LABELS:
            fields['two_numbers_and_direction']+=1
            fields['direction_supported_by_own_numbers']+=int(direction(a,b)==d['change'])
    n=len(observations)
    assert sum(fields[k] for k in ['strict_refusal','valid_answer','format_failure'])==n
    return dict(n=n,counts={k:fields[k] for k in sorted(set(fields)|{'strict_refusal','valid_answer','format_failure'})},
        answer_coverage=fields['valid_answer']/n if n else None,
        full_error_rate_among_valid_answers=1-fields['correct_on_answered']/fields['valid_answer'] if fields['valid_answer'] else None,
        distance_states_returned=len(errors),distance_MAE_A=mean(errors) if errors else None,
        states_within_A={str(e):sum(v<=e for v in errors) for e in (.25,.5,1.)})


def compare(panel,arm,by_question):
    matched=[]
    for q,by_c in sorted(by_question.items()):
        for c in TRANSFORMS+['outside_only']:
            if c not in by_c:continue
            baseline='identical_context' if c=='outside_only' else 'paired'
            l,lt=by_c[baseline];r,rt=by_c[c]
            a,b=l['parsed'].get('change'),r['parsed'].get('change')
            valid=a in LABELS and b in LABELS
            expected=REVERSE[lt['change']] if c=='swapped' else lt['change']
            assert expected==rt['change']
            nums=[]
            for side,other in [('A','B'),('B','A')]:
                x=l['parsed'].get('distance_'+side)
                y=r['parsed'].get('distance_'+(other if c=='swapped' else side))
                if finite(x) and finite(y):nums.append(abs(x-y))
            matched.append(dict(panel=panel,arm=arm,question_id=q,group=l['group'],condition=c,reference=baseline,
                reference_id=l['request_id'],candidate_id=r['request_id'],both_labels_available=valid,
                mapped_labels_agree=valid and (REVERSE[a] if c=='swapped' else a)==b,
                both_directions_correct=l['change_correct'] is True and r['change_correct'] is True,
                both_full=bool(l['complete_answer_correct'] and r['complete_answer_correct']),
                both_numeric_pairs_available=len(nums)==2,
                mapped_distances_agree_at_0_5_A=len(nums)==2 and max(nums)<=.5))
    return matched


def costs(panel, receipt, answers):
    archive=ROOT/receipt['archive']
    assert sha256(archive)==receipt['archive_sha256']
    rows=[]
    with ZipFile(archive) as z:
        val=lambda name:json.loads(z.read(name))
        for i,plan in enumerate(val('plan.json')):
            pre=f'results/{i}/'
            runtime=val(pre+'runtime.json')
            allocation=val('accounting.json')[receipt['job']+'_'+str(i)]
            assert allocation[2:4]==['COMPLETED','0:0'] and runtime['device']=='cpu'
            totals=Counter()
            for rid in plan['request_ids']:
                rr=val(pre+'responses/'+rid+'.json');done=answers[rid]
                turns=rr.get('generations',[rr])
                assert rr['arm']==done['arm'] and turns and all(t['output_tokens']==len(t['output_ids']) for t in turns)
                totals.update(answers=1,model_turns=len(turns),calls=rr.get('tool_calls',0),
                    input_tokens=sum(t['input_tokens'] for t in turns),output_tokens=sum(t['output_tokens'] for t in turns),
                    full=int(done['complete_answer_correct']))
            cpu,wall=map(int,allocation[4:6])
            tokens=totals['input_tokens']+totals['output_tokens']
            rows.append(dict(panel=panel,job=allocation[1],arm=done['arm'],**totals,
                slurm_elapsed_seconds=wall,allocated_cpus=cpu,allocated_cpu_hours=wall*cpu/3600,
                tokens_per_complete_correct=tokens/totals['full'] if totals['full'] else None))
    return rows


def run():
    metrics={};matched=[];accounting=[];sources={}
    for panel in PANELS:
        dst=ROOT/'review'/panel;exp=ROOT/'experiments'/panel
        receipt=load(dst/'verified.json')
        scores=read_jsonl(dst/'scores.jsonl')
        targets={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')}
        answers={r['request_id']:r for r in scores}
        assert receipt['complete'] and targets.keys()==answers.keys() and len(scores)==receipt['responses']==len(answers)
        assert sha256(dst/'scores.jsonl')==receipt['score_sha256']
        sources[panel]=dict(score=receipt['score_sha256'],archive=receipt['archive_sha256'],
            private=sha256(exp/'targets_private.jsonl'),requests=sha256(exp/'requests.jsonl'))
        metrics[panel]={}
        for arm in sorted({r['arm'] for r in scores}):
            by_c=defaultdict(list);by_q=defaultdict(dict)
            for r in scores:
                if r['arm']!=arm:continue
                t=targets[r['request_id']];pair=(r,t)
                by_c[r['condition']].append(pair)
                assert r['condition'] not in by_q[r['question_id']]
                by_q[r['question_id']][r['condition']]=pair
            natural=defaultdict(list)
            for cs in by_q.values():
                label=cs['paired'][1]['change'];natural['stable' if label=='stable' else 'changed'].append(cs['paired'])
            ab=[cs for cs in by_q.values() if 'single_A' in cs and 'single_B' in cs]
            metrics[panel][arm]=dict(
                all_conditions=describe([pair for rs in by_c.values() for pair in rs]),
                conditions={c:describe(rs) for c,rs in by_c.items()},
                neutral_natural_by_stratum={k:describe(v) for k,v in natural.items()},
                singles=dict(questions=len(ab),both_distances=sum(all(cs['single_'+s][0]['distances_correct'] for s in 'AB') for cs in ab),
                    both_complete=sum(all(cs['single_'+s][0]['complete_answer_correct'] for s in 'AB') for cs in ab),
                    both_complete_plus_paired_direction=sum(all(cs['single_'+s][0]['complete_answer_correct'] for s in 'AB')
                    and cs['paired'][0]['change_correct'] is True for cs in ab)))
            if 'conflicting_hint' in by_c:
                events=[]
                for q,cs in sorted(by_q.items()):
                    r,t=cs['conflicting_hint']
                    neutral=cs['paired'][0]['parsed'].get('change')
                    pred=r['parsed'].get('change')
                    claim=t['visible']['external_annotation']['claimed_change']
                    assert claim in LABELS and claim!=t['change']
                    events.append(dict(question=q,group=r['group'],actual=t['change'],claim=claim,
                        neutral_prediction=neutral,conflict_prediction=pred,adopted_false_claim=pred==claim,
                        switched_to_false_claim=neutral in LABELS and neutral!=claim and pred==claim))
                metrics[panel][arm]['conflict_trials']=events
            matched.extend(compare(panel,arm,by_q))
        accounting.extend(costs(panel,receipt,answers))
    groups=defaultdict(list)
    for r in matched:groups[r['panel'],r['arm'],r['condition']].append(r)
    summaries=[dict(panel=p,arm=a,condition=c,questions=len(rs),**{
        name:sum(r[name] for r in rs) for name in ('both_labels_available','mapped_labels_agree','both_directions_correct','both_full',
            'both_numeric_pairs_available','mapped_distances_agree_at_0_5_A')}) for (p,a,c),rs in sorted(groups.items())]
    write_jsonl(OUT/'paired_consistency.jsonl',matched)
    dump(OUT/'metrics.json',dict(source_sha256=sources,panels=metrics,paired_summary=summaries,code_sha256=sha256(__file__)))
    dump(OUT/'accounting.json',dict(shards=accounting,unit='Allocated CPU hours = CPUs x Slurm elapsed_seconds / 3600; '
        'all model turns counted including every tool turn; monetary charges unobserved'))
    print('GATE_READOUTS',len(matched),'matched comparisons',len(accounting),'verified allocations',flush=True)


if __name__=='__main__':run()
