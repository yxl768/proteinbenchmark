"""Fixed denominators and paired family bootstrap for the expanded distance panel."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.distance_panel_protocol_20261129 import score,digest,distance

EXP=ROOT/'experiments/distance_family_expansion_20261129'
OUT=ROOT/'review/distance_family_expansion_20261129'
METRICS=['schema_valid','change_correct','strict_change_correct','distances_correct','delta_correct','witness_correct','evidence_correct','complete_correct']


def assessed(target,response):
    value=score(target,response)
    value['strict_change_correct']=bool(value['schema_valid'] and value['change_correct'])
    def safe(v):
        if isinstance(v,float) and not math.isfinite(v):return str(v)
        if isinstance(v,list):return [safe(x) for x in v]
        if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
        return v
    value['parsed']=safe(value['parsed'])
    return value


def interval(values):
    mean=float(np.mean(values));n=len(values)
    if n<8:return dict(mean=mean,groups=n,ci95=None)
    rng=np.random.default_rng(20261129)
    estimates=np.mean(np.asarray(values)[rng.integers(0,n,(10000,n))],axis=1)
    return dict(mean=mean,groups=n,ci95=np.quantile(estimates,[.025,.975]).tolist(),bootstrap_degenerate=len(set(values))==1)


def wilson(success,n):
    if n<8:return None
    z=1.959963984540054;p=success/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['group']].append(r)
    result=dict(questions=len(rows),groups=len(groups),responses=sum(not r['score']['missing'] for r in rows),metrics={})
    for metric in METRICS:
        family_means=[sum(r['score'][metric] for r in v)/len(v) for v in groups.values()]
        all_correct=sum(all(r['score'][metric] for r in v) for v in groups.values())
        result['metrics'][metric]=dict(correct=sum(r['score'][metric] for r in rows),denominator=len(rows),family=interval(family_means),
            completely_correct_families=dict(correct=all_correct,denominator=len(groups),wilson95=wilson(all_correct,len(groups))))
    for metric in ('distance_A','distance_B','delta'):
        nums=[r['score']['absolute_error'].get(metric) for r in rows]
        vals=[v for v in nums if v is not None]
        result[metric+'_MAE']=dict(value=float(np.mean(vals)) if vals else None,numeric_predictions=len(vals),denominator=len(rows),
            family=interval([np.mean([r['score']['absolute_error'][metric] for r in v if r['score']['absolute_error'].get(metric) is not None])
                 for v in groups.values() if any(r['score']['absolute_error'].get(metric) is not None for r in v)]) if vals else None)
    return result


def consistency(rows):
    """Prediction-to-prediction checks on the preselected control subset."""
    by={(r['question_id'],r['condition']):r for r in rows}
    result={}
    for condition in ('swapped','se3'):
        selected=[r for r in rows if r['condition']==condition]
        families=defaultdict(list);valid=0;correct=0
        for r in selected:
            base=by.get((r['question_id'],'paired'));ok=False
            if base and base['score']['schema_valid'] and r['score']['schema_valid']:
                valid+=1;a=base['score']['parsed'];b=r['score']['parsed']
                keys=('distance_A','distance_B','delta')
                expected=(a['distance_B'],a['distance_A'],-a['delta']) if condition=='swapped' else tuple(a[k] for k in keys)
                label={'increased':'decreased','decreased':'increased','stable':'stable'}.get(a['change']) if condition=='swapped' else a['change']
                ok=all(math.isfinite(b[k]) and abs(b[k]-v)<=.5 for k,v in zip(keys,expected)) and b['change']==label
            correct+=int(ok);families[r['group']].append(int(ok))
        if selected:result[condition]=dict(denominator=len(selected),valid_output_pairs=valid,consistent=correct,
            family=interval([np.mean(v) for v in families.values()]),note='Consistency does not imply correctness; invalid outputs fail.')
    return result


def main(archive,expected_sha,experiment='distance_family_expansion_20261129'):
    global EXP,OUT
    EXP=ROOT/'experiments'/experiment;OUT=ROOT/'review'/experiment
    if sha256(archive)!=expected_sha:raise ValueError('independent_remote_archive_checksum_mismatch')
    lock=load(EXP/'packet.lock.json');protocol=load(EXP/'evaluation_protocol.json')
    execution_device=protocol.get('execution_device','gpu')
    if execution_device not in ('cpu','gpu'):raise ValueError('unregistered_execution_device')
    reqs={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')}
    targets={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    if reqs.keys()!=targets.keys():raise ValueError('request_target_mismatch')
    records=defaultdict(dict);completions={};combined={};amendment=None
    quality={r['question_id']:r for r in read_jsonl(OUT/'source_quality_audit.jsonl')} if (OUT/'source_quality_audit.jsonl').exists() else {}
    def accept(tag,r,expected_packet,rid_from_path):
        rid=r['request_id']
        if rid not in reqs or rid in records[tag] or rid_from_path!=rid:raise ValueError('response_id_mismatch')
        if r['prompt_sha256']!=reqs[rid]['prompt_sha256'] or r['packet_sha256']!=expected_packet:raise ValueError('response_input_changed')
        if r.get('arm')!=tag.removesuffix('_gpu').removesuffix('_cpu') or r.get('device')!=tag.rsplit('_',1)[-1]:raise ValueError('response_model_tag_mismatch')
        if r['arm'] not in protocol['models']:raise ValueError('unregistered_model_arm')
        if 'execution_device' in protocol and r['device']!=execution_device:raise ValueError('mixed_execution_devices')
        if r['output_tokens']!=len(r['output_ids']) or r['output_tokens']>protocol['max_new_tokens']:raise ValueError('output_budget_mismatch')
        if r.get('input_tokens',0)>protocol['max_input_tokens'] and not r.get('technical_error'):raise ValueError('unrecorded_input_budget_failure')
        trace=r.get('tool_trace',[]);generations=r.get('generations',[])
        if protocol.get('finite_logit_guard'):
            if not r.get('technical_error') and r.get('logits_finite_checked') is not True:raise ValueError('finite_logit_audit_missing')
            if any(g.get('logits_finite_checked') is not True for g in generations):raise ValueError('finite_logit_audit_missing')
        if len(trace)>3 or len(generations)>4 or (trace and reqs[rid]['condition']!='agent'):raise ValueError('tool_budget_mismatch')
        for g in generations:
            if len(g['output_ids'])!=g['output_tokens'] or g['output_tokens']>protocol['max_new_tokens']:raise ValueError('intermediate_generation_budget_mismatch')
        for step in trace:
            action=step['action']
            if set(action)!={'tool','state'} or action['tool']!='centroid_distance':raise ValueError('unknown_recorded_tool')
            try:expected=distance(json.loads(reqs[rid]['prompt'].split('Data: ',1)[1]),action['state'])
            except (ValueError,KeyError,TypeError) as exc:expected=dict(error=str(exc))
            actual=step['result']
            if 'distance' in expected:
                if set(actual)!=set(expected) or actual['state']!=expected['state'] or actual['witness']!=expected['witness'] or not math.isclose(actual['distance'],expected['distance'],rel_tol=0,abs_tol=1e-10):raise ValueError('recorded_tool_result_changed')
            elif actual!=expected:raise ValueError('recorded_tool_result_changed')
        records[tag][rid]=r
    with ZipFile(archive) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('duplicate_archive_member')
        if json.loads(z.read('packet.lock.json'))!=lock:raise ValueError('remote_packet_lock_mismatch')
        if 'execution_amendment.json' in z.namelist():
            amendment=json.loads(z.read('execution_amendment.json'))
            if amendment['original_packet_sha256']!=sha256(EXP/'packet.lock.json'):raise ValueError('shard_parent_packet_mismatch')
            for path,h in amendment['original_retained_files'].items():
                if digest_bytes(z.read(path))!=h:raise ValueError('retained_response_changed')
            combined=json.loads(z.read('combined_completion.json'))
        for name in z.namelist():
            parts=Path(name).parts
            if len(parts)<3 or parts[0]!='results' or parts[1].endswith('_profile'):continue
            tag=parts[1]
            if parts[-1]=='completion.json':completions[tag]=json.loads(z.read(name))
            if len(parts)!=4 or parts[2]!='responses' or not name.endswith('.json'):continue
            r=json.loads(z.read(name));accept(tag,r,sha256(EXP/'packet.lock.json'),Path(name).stem)
        if amendment:
            if set(amendment['original_retained_ids'])!=set(protocol['models']):raise ValueError('unregistered_sharded_arm')
            expected_runner=protocol.get('worker_runner_sha256') or sha256(ROOT/'deliverables/distance_shards_20261129/worker_runner.py')
            expected_by_arm={a:set(reqs)-set(ids) for a,ids in amendment['original_retained_ids'].items()}
            planned=defaultdict(set)
            worker_complete=defaultdict(list)
            for arm,ids in amendment['original_retained_ids'].items():
                if set(records[arm+'_'+execution_device])!=set(ids):raise ValueError('retained_response_set_changed')
            for w in amendment['workers']:
                if w.get('device',execution_device)!=execution_device:raise ValueError('mixed_execution_devices')
                prefix='workers/'+w['name']+'/'
                worker_lock_bytes=z.read(prefix+'packet.lock.json');worker_sha=digest_bytes(worker_lock_bytes)
                wl=json.loads(worker_lock_bytes)
                if worker_sha!=w['packet_sha256'] or wl['original_packet_sha256']!=sha256(EXP/'packet.lock.json'):raise ValueError('worker_packet_mismatch')
                if wl['files']['runner.py']!=expected_runner:raise ValueError('worker_inference_code_changed')
                for n,h in wl['files'].items():
                    if digest_bytes(z.read(prefix+n))!=h:raise ValueError('worker_file_changed:'+n)
                rr=[json.loads(s) for s in z.read(prefix+'requests.jsonl').decode().splitlines()]
                if any(r!=reqs[r['request_id']] for r in rr):raise ValueError('worker_question_changed')
                ids={r['request_id'] for r in rr}
                if ids!=set(w['request_ids']) or ids&planned[w['arm']]:raise ValueError('worker_assignment_overlap')
                planned[w['arm']].update(ids)
                tag=w['arm']+'_'+execution_device
                folder=prefix+'results/'+tag+'/responses/'
                worker_observed=set()
                for n in z.namelist():
                    if n.startswith(folder) and n.endswith('.json'):
                        r=json.loads(z.read(n))
                        if r['request_id'] not in ids:raise ValueError('worker_response_outside_assignment')
                        accept(tag,r,worker_sha,Path(n).stem)
                        worker_observed.add(r['request_id'])
                completion=prefix+'results/'+tag+'/completion.json'
                finished=False
                if completion in z.namelist():
                    c=json.loads(z.read(completion))
                    finished=set(c['request_ids'])==ids and worker_observed==ids and c['packet_sha256']==worker_sha
                worker_complete[tag].append(finished)
            if any(planned[a]!=ids for a,ids in expected_by_arm.items()):raise ValueError('worker_assignment_denominator')
            for tag,c in combined.items():
                if c['complete'] and not all(worker_complete[tag]):raise ValueError('worker_completion_mismatch')
    tags=[arm+'_'+execution_device for arm in protocol['models']]
    tags+=sorted(set(records)-set(tags))
    scores=[];report={}
    for tag in tags:
        rr=[]
        for rid,t in targets.items():
            s=dict(t,tag=tag,quality_qualified=quality.get(t['question_id'],{}).get('quality_qualified',True),score=assessed(t['target'],records[tag].get(rid)));rr.append(s)
        scores+=rr;report[tag]={}
        report[tag]['control_consistency']=consistency(rr)
        report[tag]['run_audit']=dict(output_token_cap=sum(r['output_tokens']==protocol['max_new_tokens'] for r in records[tag].values()),
            technical_errors=sum(bool(r.get('technical_error')) for r in records[tag].values()),jobs=sorted({r['job'] for r in records[tag].values()}),
            declared_precision=protocol.get('precision','original frozen runner'),
            finite_logit_checks=sum(r.get('logits_finite_checked') is True for r in records[tag].values()))
        cohorts=['all']+sorted({t['cohort'] for t in targets.values()})
        for cohort in cohorts:
            for condition in protocol['conditions']:
                selected=[r for r in rr if r['condition']==condition and (cohort=='all' or r['cohort']==cohort)]
                if selected:report[tag][cohort+'/'+condition]=summarize(selected)
                strict=[r for r in selected if r['quality_qualified']]
                if quality and strict:report[tag]['quality_qualified/'+cohort+'/'+condition]=summarize(strict)
                for stratum in ('increased','decreased','stable'):
                    sub=[r for r in selected if r['change_stratum']==stratum]
                    if sub:report[tag]['stratum/'+stratum+'/'+cohort+'/'+condition]=summarize(sub)
        complete=tag in completions and set(completions[tag]['request_ids'])==reqs.keys() and records[tag].keys()==reqs.keys()
        if tag in combined:
            complete=combined[tag]['complete'] and set(combined[tag]['request_ids'])==reqs.keys() and records[tag].keys()==reqs.keys()
        report[tag]['completion']=dict(complete=complete,expected=len(reqs),observed=len(records[tag]),metrics_provisional=not complete)
    paired={}
    for first in tags:
        for second in tags:
            if first>=second:continue
            for cohort in cohorts:
                selected=[t for t in targets.values() if t['condition']=='paired' and (cohort=='all' or t['cohort']==cohort)]
                if not selected:continue
                group_values=defaultdict(list)
                for t in selected:
                    rid=t['request_id']
                    a=assessed(t['target'],records[first].get(rid));b=assessed(t['target'],records[second].get(rid))
                    group_values[t['group']].append(int(b['complete_correct'])-int(a['complete_correct']))
                paired[first+' -> '+second+'/'+cohort]=interval([np.mean(v) for v in group_values.values()])
    write_jsonl(OUT/'model_scores.jsonl',scores)
    result=dict(archive_sha256=expected_sha,models=report,paired_complete_accuracy_differences=paired,
        operational_sharding=bool(amendment),quality_subset_available=bool(quality),
        note='Missing outputs remain failures; provisional metrics are not completed-run claims. Profile outputs excluded. Strict change accuracy requires the complete output schema; change_correct alone is a label-only diagnostic. Numeric MAE is finite predictions with coverage. Family macro percentile-bootstrap intervals may degenerate at boundaries; Wilson intervals separately refer to the binary event that every question in a family is correct.')
    dump(OUT/'model_summary.json',result);print(json.dumps({tag:report[tag]['completion'] for tag in tags}),flush=True)


def digest_bytes(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True);p.add_argument('--experiment',default='distance_family_expansion_20261129');a=p.parse_args();main(a.archive,a.sha256,a.experiment)
