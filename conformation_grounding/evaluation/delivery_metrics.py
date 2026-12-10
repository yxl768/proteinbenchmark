"""Continuous errors and resource use, replayed from immutable raw answers."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import math

from frozen.metrics import strict_object
from frozen.pairs import pair_rows


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def save(path, value):
    Path(path).write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8'))


def write_csv(path, records):
    fields=list(dict.fromkeys(k for row in records for k in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)


def numeric_rows(scores):
    records=[]
    for dataset, rows in scores.items():
        for row in rows:
            scorer=row['scorer']; request=row['request']; response=row['response']
            if scorer=='bsa':
                task='BSA'; unit='angstrom^2'; target=request['target']
                fields=('area_A','area_B','delta_B_minus_A')
            elif scorer=='pocket':
                task='pocket_volume'; unit='angstrom^3'; target=row['target']['expected']
                fields=('volume_A','volume_B')
            elif scorer=='composition' and request['task'] in ('interface_angle','interface_BSA','interface_count'):
                task=request['task']; unit={'interface_angle':'degree','interface_BSA':'angstrom^2','interface_count':'count'}[task]
                target=row['target']['expected']; fields=('value_A','value_B','delta_B_minus_A')
            else:
                continue
            try: prediction=strict_object(response.get('raw_response'))
            except (TypeError, ValueError): prediction={}
            for field in fields:
                truth=target[field]; value=prediction.get(field)
                eligible=finite(truth); available=eligible and finite(value)
                error=abs(value-truth) if available else None
                records.append(dict(dataset=dataset, model=row['model'], condition=request['condition'],
                    task=task, unit=unit, request_id=request['request_id'], question_id=request['question_id'],
                    field=field, truth=truth, predicted=value if finite(value) else None,
                    expected_numeric=eligible, numeric_available=available,
                    absolute_error=error, relative_absolute_error=error/abs(truth) if available and truth!=0 else None,
                    zero_truth=eligible and truth==0))
    return records


def summarize_numeric(records):
    buckets=defaultdict(list)
    for row in records:
        key=tuple(row[k] for k in ('dataset','model','condition','task','unit'))
        buckets[key+(row['field'],)].append(row)
        if row['field']!='delta_B_minus_A': buckets[key+('states_A_B',)].append(row)
        # Matched protocol pools, retaining each model and condition.
        pool='BSA_matched' if row['task']=='BSA' else 'interface_matched' if row['task'] in ('interface_angle','interface_count') and row['dataset'].startswith('composition') else None
        if pool:
            pooled=(pool,)+key[1:]
            buckets[pooled+(row['field'],)].append(row)
            if row['field']!='delta_B_minus_A': buckets[pooled+('states_A_B',)].append(row)
        if row['task']=='pocket_volume' and not row['model'].startswith('base_sample_'):
            pooled=(row['dataset'],'fixed_13_configurations')+key[2:]
            buckets[pooled+(row['field'],)].append(row)
            buckets[pooled+('states_A_B',)].append(row)
    result=[]
    for key, part in sorted(buckets.items()):
        absolute=[r['absolute_error'] for r in part if r['absolute_error'] is not None]
        relative=[r['relative_absolute_error'] for r in part if r['relative_absolute_error'] is not None]
        result.append(dict(zip(('dataset','model','condition','task','unit','field'),key)) | dict(
            responses=len({(r['dataset'],r['model'],r['request_id']) for r in part}),
            fields=len(part), expected_numeric=sum(r['expected_numeric'] for r in part),
            numeric_available=len(absolute), relative_available=len(relative), zero_truth=sum(r['zero_truth'] for r in part),
            MAE=math.fsum(absolute)/len(absolute) if absolute else None,
            mean_relative_absolute_error=math.fsum(relative)/len(relative) if relative else None))
    return result


def token_count(response, kind):
    # Agent totals must include every generation, including unsuccessful calls.
    generations=response.get('generations')
    if generations:
        values=[g.get(kind+'_tokens') for g in generations]
        return sum(values) if all(finite(v) for v in values) else None
    sources=(response, response.get('usage') or {}, response.get('inputs') or {})
    keys=(kind+'_tokens', 'prompt_tokens' if kind=='input' else 'completion_tokens')
    for source in sources:
        for key in keys:
            if finite(source.get(key)): return source[key]
    if kind=='output' and isinstance(response.get('output_ids'),list):return len(response['output_ids'])
    return None


def resources(response):
    inp=token_count(response,'input'); out=token_count(response,'output')
    seconds=None; method=None
    for key in ('elapsed_seconds','inference_seconds','seconds'):
        if finite(response.get(key)):
            seconds=response[key]; method=key; break
    if seconds is None and response.get('batch_request_ids') and finite(response.get('batch_seconds')):
        seconds=response['batch_seconds']/len(response['batch_request_ids'])
        method='batch_wall_seconds_equal_share'
    # Batch times without batch membership cannot be summed per request.
    tool=response.get('tool_trace')
    usage=response.get('usage') or {}
    calls=len(response['generations']) if response.get('generations') else usage.get('model_calls',1)
    return dict(input_tokens=inp, output_tokens=out, total_tokens=inp+out if inp is not None and out is not None else None,
        model_calls=calls, tool_calls=len(tool) if isinstance(tool,list) else usage.get('tool_calls'),
        seconds=seconds, seconds_method=method)


def is_success(row):
    score=row['score']
    for key in ('complete_answer_correct','complete_correct','triplet_correct','free_correct','greedy_correct'):
        if key in score:return bool(score[key])
    raise ValueError('Unknown success endpoint '+row['scorer'])


def cost_summary(scores):
    records=[]
    for dataset, rows in scores.items():
        buckets=defaultdict(list)
        for row in rows:
            request=row['request'];condition=request.get('scope',request['condition']) if dataset=='fullchain' else request['condition']
            if row['scorer']=='composition':condition=request['task']+':'+condition
            buckets[row['model'],condition].append(row)
        for (model,condition),part in sorted(buckets.items()):
            if part[0]['scorer']=='contact':
                pairs=pair_rows([r['request'] for r in part],[r['response'] for r in part])
                successes=sum(r['evidence_pair_correct'] for r in pairs); n=len(pairs)
                endpoint='evidence_pair_correct'; unit='paired_question'
            else:
                successes=sum(is_success(r) for r in part); n=len(part)
                endpoint='free_correct' if part[0]['scorer'] in ('atlas','visual_choice','native_choice') else 'triplet_correct' if part[0]['scorer']=='paired_labels' else 'complete_correct'
                unit='request'
            amounts=[resources(r['response']) for r in part]; totals={};coverage={};per_success={}
            for key in ('input_tokens','output_tokens','total_tokens','model_calls','tool_calls','seconds'):
                present=[a[key] for a in amounts if a[key] is not None]
                coverage[key]=len(present)
                totals[key]=math.fsum(present) if len(present)==len(part) else None
                per_success[key]=totals[key]/successes if successes and totals[key] is not None else None
            records.append(dict(dataset=dataset,model=model,condition=condition,endpoint=endpoint,unit=unit,
                responses=len(part),n=n,success=int(successes),totals=totals,coverage=coverage,per_success=per_success,
                seconds_methods=sorted({a['seconds_method'] for a in amounts if a['seconds_method']})))
    return records


def verify_batches(scores):
    batches=defaultdict(list)
    for rows in scores.values():
        for row in rows:
            response=row['response']
            if response.get('batch_request_ids'):
                key=(row['model'],response['job'],tuple(response['batch_request_ids']))
                batches[key].append(response)
    for (model,job,members),rows in batches.items():
        assert len(members)==len(set(members))
        assert len(rows)==len(members) and {r['request_id'] for r in rows}==set(members),(model,job,members)
        assert len({r['batch_seconds'] for r in rows})==1,(model,job,members)
    return dict(batches=len(batches),complete_membership=True,one_wall_time_per_batch=True)


def accounting(path):
    if not path.exists():return None
    records=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        job,state,exit_code,cpus,seconds,tres=line.split('|')[:6]
        if not cpus.isdigit() or not seconds.isdigit():continue
        allocated=dict(v.split('=',1) for v in tres.split(',') if '=' in v)
        gpu=int(allocated.get('gres/gpu',0))
        records.append(dict(job=job,state=state,exit_code=exit_code,cpus=int(cpus),elapsed_seconds=int(seconds),
            allocated_cpu_seconds=int(cpus)*int(seconds),allocated_gpu_seconds=gpu*int(seconds)))
    assert len({r['job'] for r in records})==len(records)
    return dict(jobs=records,allocated_cpu_seconds=sum(r['allocated_cpu_seconds'] for r in records),
        allocated_gpu_seconds=sum(r['allocated_gpu_seconds'] for r in records),
        includes_cancelled_and_calibration=True, monetary_cost=None)


def compute(scores, base, output):
    output=Path(output);base=Path(base)
    numeric=numeric_rows(scores);summary=summarize_numeric(numeric);costs=cost_summary(scores)
    threshold=json.loads((base/'labels_private/evidence/gap_closure_20261127/pocket/independent_geometry.json').read_text(encoding='utf-8'))['geometric_thresholds']
    result=dict(numeric_rows=numeric,summary=summary,relative_error_definition='abs(prediction-truth)/abs(truth); zero truths excluded and counted',
        numeric_denominator='finite expected fields; invalid/missing outputs remain in expected_numeric',
        pocket_PRPP_geometric_thresholds=threshold)
    save(output/'continuous_errors.json',result);write_csv(output/'continuous_errors.csv',summary)
    costs_result=dict(rows=costs,answer_records=sum(r['responses'] for r in costs),batch_accounting=verify_batches(scores),
        zero_success_conditions=sum(r['success']==0 for r in costs),
        policy='All failed and successful answers contribute cost. Zero-success ratios and incomplete resource totals are null. Batch wall time is equally apportioned only when full batch membership is available.',
        completion_accounting=accounting(base/'configs/delivery_20261210/completion_accounting.txt'))
    save(output/'success_cost.json',costs_result)
    flat=[]
    for row in costs:
        flat.append({k:v for k,v in row.items() if k not in ('totals','coverage','per_success','seconds_methods')} |
            {prefix+'_'+k:v for prefix in ('totals','coverage','per_success') for k,v in row[prefix].items()})
    write_csv(output/'success_cost.csv',flat)
    return dict(status='passed',numeric_fields=len(numeric),numeric_summary_rows=len(summary),cost_conditions=len(costs),
        answer_records=costs_result['answer_records'],zero_success_conditions=costs_result['zero_success_conditions'])
