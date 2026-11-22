"""Validate real model traces and score the matched 64-question tool comparison."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from cluster import heldout_tools_20261109 as launch
from conformation_grounding import week3_strong_20261029 as audit
from conformation_grounding.evaluate import score
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.run import extract_json

BASE = ROOT/'review/missing_runs_20261107/strong_heldout/runs/qwen35_27b_heldout_diagnostic'
MATCH = ROOT/'experiments/local_followup_20261107/matched_qa'
DEFAULT = ROOT/'review/contact_paper_20261109'
MODEL = '/public/home/hpc8205250602/qwen35_27b_20261027'
MODES = ('hf','hf_fixed_tools','hf_agent')


def sources():
    packet = ROOT/'deliverables'/launch.DIRECT
    launch.require(sha256(packet/'packet.lock.json')==launch.LOCKS[launch.DIRECT], 'Changed packet')
    spec,lookup = audit.verify(packet)
    ids = spec['runs']['qwen35_27b_heldout_diagnostic']['request_ids']
    questions = read_jsonl(MATCH/'matched_questions_private.jsonl')
    lock = load(MATCH/'results.lock.json')
    launch.require(sha256(MATCH/'matched_questions_private.jsonl')==lock['files']['matched_questions_private.jsonl'],
                   'Archived comparison changed')
    rows = [lookup[rid] for rid in ids]
    provenance = load(BASE/'completion.json')
    expected = load(BASE/'run_config.json')
    launch.require(expected['selected_request_ids']==ids and expected['revision']==launch.REV and
                   provenance['config_sha256']==sha256(BASE/'run_config.json') and
                   provenance['responses_sha256']==sha256(BASE/'responses.jsonl'),'Archived direct run changed')
    direct = {r['request_id']:r for r in read_jsonl(BASE/'responses.jsonl')}
    launch.require(len(questions)==64 and len({q['block_id'] for q in questions})==32 and
                   len(direct)==len(ids)==128 and set(ids)==set(direct),'Cohort mismatch')
    for row in rows:
        r = direct[row['request_id']]
        launch.require(row['prompt_sha256']==r['prompt_sha256'] and extract_json(r['raw_response'])==r['prediction'],
                       'Direct raw response or prompt mismatch')
    return spec,rows,questions,direct


def tokenizer_auditor():
    """Render and tokenize the actual per-round messages without loading any model weights."""
    files=ROOT/'resources/qwen35_27b_20261027'
    expected=load(ROOT/'deliverables'/launch.DIRECT/'checkpoint_expected.json')['files']
    for name in ('tokenizer.json','chat_template.jinja'):
        launch.require(sha256(files/name)==expected[name]['sha256'],'Tokenizer or template differs')
    tokenizer=Tokenizer.from_file(str(files/'tokenizer.json'))
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
    template=env.from_string((files/'chat_template.jinja').read_text(encoding='utf8'))
    def encode(prompt,system):
        msgs=[dict(role='system',content=[dict(type='text',text=system)])] if system else []
        msgs.append(dict(role='user',content=[dict(type='text',text=prompt)]))
        rendered=template.render(messages=msgs,add_generation_prompt=True,enable_thinking=False)
        ids=tokenizer.encode(rendered,add_special_tokens=False).ids
        return dict(input_tokens=len(ids),input_ids_sha256=audit.digest(ids),truncation=False,
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    system_instruction_sha256=hashlib.sha256((system or '').encode()).hexdigest())
    return encode


def verify_tokens(record, row, mode, protocol, encode):
    seen=[]
    usage=record['usage']
    class Captured:
        system_instruction=None
        metadata={}
        def __call__(self,prompt):
            current=encode(prompt,self.system_instruction)
            idx=len(seen)
            launch.require(current==usage['token_trace'][idx],'Independent tokenization differs')
            seen.append(current)
            if mode=='hf_agent':
                event=usage['model_trace'][idx]
                return event['raw_response'],event['usage']
            return record['raw_response'],usage
    model=Captured()
    backend=model if mode=='hf' else audit.replay_tool_backend(model,'fixed' if mode=='hf_fixed_tools' else 'agent',
                                              protocol,usage['tool_trace'])
    backend(row['prompt'])
    launch.require(len(seen)==len(usage['token_trace']),'Missing token replay')
    return seen[0]


def read_modes(directory,track,spec,rows,direct):
    encode=tokenizer_auditor()
    direct_lengths={r['request_id']:r['tokens'] for r in load(BASE/'preflight.json')['token_lengths']}
    ids={r['request_id'] for r in rows}
    if track=='gpu':
        runtime_ids=[d for d in MODES if d!='hf']
    else:
        runtime_ids=list(MODES)
        cfg=load(directory/'config.json')
        launch.require(cfg['launcher_sha256']==sha256(ROOT/'deliverables/heldout_cpu_20261109.pyz') and
                       cfg['precision']=='unquantized FP32 using released weights' and cfg['batch_size']==8 and
                       cfg['adapter_packet']==launch.LOCKS[launch.DEV] and cfg['request_packet']==launch.LOCKS[launch.DIRECT] and
                       cfg['revision']==launch.REV and cfg['selected_request_ids']==[r['request_id'] for r in rows] and
                       cfg['max_input_tokens']==4096 and cfg['max_new_tokens']==512 and not cfg['do_sample'] and not cfg['thinking'],
                       'CPU configuration changed')
        if track=='cpu_prefix':
            observed=read_jsonl(directory/'runs/hf/responses.jsonl')
            n=len(observed)
            launch.require(0<n<128 and n%cfg['batch_size']==0 and not (directory/'completion.json').exists(),
                           'Expected a time-limited prefix of complete batches')
            ids=set(cfg['selected_request_ids'][:n])
        else:
            complete=load(directory/'completion.json')
            launch.require(complete['per_mode']=={m:128 for m in MODES},'CPU completion changed')
    runs={}
    for mode in runtime_ids:
        d=directory/'runs'/mode
        records=read_jsonl(d/'responses.jsonl')
        db={r['request_id']:r for r in records}
        launch.require(len(records)==len(db)==len(ids) and set(db)==ids,'Incomplete or duplicate input IDs')
        protocol='strict_json_v2' if mode=='hf_agent' else 'legacy' if mode=='hf_fixed_tools' else None
        config=dict(backend=mode,max_rounds=3 if mode=='hf_agent' else 1,max_input_tokens=4096,tool_protocol=protocol)
        if track=='gpu':
            config=launch.config(audit,spec,rows,mode,MODEL,sha256(ROOT/'deliverables/heldout_tools_20261109.pyz'))
            launch.require(load(d/'run_config.json')==config and (d/'completion.json').is_file(),'GPU mode config differs')
            audit.validate_resume(d,rows,config)
        elif track=='cpu':
            launch.require(complete['sha256'][mode]==sha256(d/'responses.jsonl'),'CPU responses changed')
        for row in rows:
            if row['request_id'] not in ids:
                continue
            r=db[row['request_id']]
            launch.require(r['prompt_sha256']==row['prompt_sha256'] and
                           (r.get('error') or {}).get('type') in (None,'JSONDecodeError','ValueError','ToolBackendError'),
                           'Infrastructure failure or wrong prompt')
            if track!='gpu':
                session=load(directory/('runtime_'+r['job_id']+'.json'))
                launch.require(r['config_sha256']==sha256(directory/'config.json')==session['config_sha256'] and
                               session['devices']==['cpu'] and session['checkpoint_verified'] and session['job_id']==r['job_id'],
                               'CPU session binding differs')
            if mode=='hf':
                t=r['usage']['token_trace'][0]
                launch.require(t['prompt_sha256']==row['prompt_sha256'] and t['system_instruction_sha256']==hashlib.sha256(b'').hexdigest(),
                               'Direct CPU input mismatch')
            reference=verify_tokens(r,row,mode,protocol,encode)
            if mode=='hf':
                launch.require(reference['input_tokens']==direct_lengths[row['request_id']]==direct[row['request_id']]['usage']['input_tokens'],
                               'Historical direct length differs')
            audit.replay_context(r,row,config,reference)
        runs[mode]=db
    return runs


def stats(values):
    groups=defaultdict(lambda:defaultdict(list))
    for block,pair,value in values:
        groups[block][pair].append(value)
    blocks=np.array([np.mean([np.mean(v) for v in groups[k].values()]) for k in sorted(groups)])
    rng=np.random.default_rng(20261109)
    draws=blocks[rng.integers(0,len(blocks),(5000,len(blocks)))].mean(axis=1)
    return dict(mean=float(blocks.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),blocks=len(blocks))


def summarize(out,queries,runs,track):
    rows=[]
    for q in queries:
        unit={k:q[k] for k in ('question_id','block_id','pair_id','change')}
        unit['modes']={}
        for mode,records in runs.items():
            states={}
            for s,t in q['states'].items():
                target=dict(protocol='single',atom_pair=t['query_atoms'],answer=t['target'],
                            distance_angstrom=t['distance_Angstrom'],expected_abstain=False)
                r=records[t['request_id']]
                sc=score(r['prediction'],target,.5)
                states[s]=dict(request_id=t['request_id'],**sc,model_calls=r['usage'].get('model_calls',1),
                               tool_calls=r['usage'].get('tool_calls',0),reported_answer=(r['prediction'] or {}).get('answer'))
            unit['modes'][mode]=dict(states=states,**{k:all(s[k] for s in states.values()) for k in ('correct','evidence_correct')})
        rows.append(unit)
    totals={}
    for name,selected in [('all',rows),('changed',[q for q in rows if q['change'] in ('lost','gained')]),
                          ('stable',[q for q in rows if q['change'] in ('absent','retained')])]:
        by_mode={}
        for mode in runs:
            m={}
            for field in ('correct','evidence_correct'):
                v=[(q['block_id'],q['pair_id'],int(q['modes'][mode][field])) for q in selected]
                d=[(q['block_id'],q['pair_id'],int(q['modes'][mode][field])-int(q['modes']['hf'][field])) for q in selected]
                m[field]=dict(successes=sum(i[2] for i in v),questions=len(v),**stats(v),minus_direct=stats(d))
            by_mode[mode]=m
        totals[name]=by_mode
    cost={}
    for mode,db in runs.items():
        uses=[r['usage'] for r in db.values()]
        answers=[s for q in rows for s in q['modes'][mode]['states'].values()]
        cost[mode]=dict(responses=len(db),model_calls=sum(u.get('model_calls',1) for u in uses),
                tool_calls=sum(u.get('tool_calls',0) for u in uses),
                with_tool=sum(bool(u.get('tool_trace')) for u in uses),input_tokens=sum(u['input_tokens'] for u in uses),
                output_tokens=sum(u['output_tokens'] for u in uses),technical_failures=sum(s['technical_failure'] for s in answers),
                abstained=sum(s['abstain'] for s in answers),error_types=dict(Counter((r['error'] or {}).get('type','none') for r in db.values())))
    if 'hf_agent' in runs:
        grouped_calls={}
        for n in (0,1,2):
            b=[q for q in rows if sum(bool(s['tool_calls']) for s in q['modes']['hf_agent']['states'].values())==n]
            grouped_calls[n]=dict(questions=len(b),correct=sum(q['modes']['hf_agent']['correct'] for q in b),
                                  evidence_correct=sum(q['modes']['hf_agent']['evidence_correct'] for q in b))
        single={}
        for used in (False,True):
            b=[s for q in rows for s in q['modes']['hf_agent']['states'].values() if bool(s['tool_calls'])==used]
            single[str(used)]=dict(states=len(b),correct=sum(s['correct'] for s in b),
                   evidence_correct=sum(s['evidence_correct'] for s in b),
                   reported_distance_beyond_tolerance=sum(s['distance_error'] is not None and s['distance_error']>.5 for s in b))
        dump(out/'agent_routes.json',dict(observed_question_routes=grouped_calls,observed_state_routes=single,
             tool_names=dict(Counter(e['tool'] for r in runs['hf_agent'].values() for e in r['usage']['tool_trace'])),
             fixed_minus_agent={f:stats([(q['block_id'],q['pair_id'],int(q['modes']['hf_fixed_tools'][f])-int(q['modes']['hf_agent'][f])) for q in rows])
                                for f in ('correct','evidence_correct')}))
    write_jsonl(out/'questions.jsonl',rows)
    dump(out/'summary.json',dict(track=track,statistics=totals,cost=cost,seed=20261109,n_bootstrap=5000,
                                questions_sha256=sha256(out/'questions.jsonl'),human_signatures=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('track',choices=['archived_direct','cpu','cpu_prefix','gpu'])
    p.add_argument('--archive',type=Path)
    p.add_argument('--sha256')
    p.add_argument('--output',type=Path,default=DEFAULT)
    a=p.parse_args()
    spec,rows,questions,direct=sources()
    out=a.output/a.track
    if a.track=='archived_direct':
        summarize(out,questions,{'hf':direct},a.track)
        return
    launch.require(a.archive and sha256(a.archive)==a.sha256,'Require the independently observed remote archive SHA-256')
    with TemporaryDirectory() as tmp, ZipFile(a.archive) as z:
        names=z.namelist()
        launch.require(len(names)==len(set(names)) and sum(i.file_size for i in z.infolist())<100_000_000,'Invalid archive inventory')
        for name in names:
            path=PurePosixPath(name)
            launch.require(not path.is_absolute() and '..' not in path.parts and '\\' not in name and ':' not in name and
                           path.suffix in ('.json','.jsonl'),'Unexpected archive member')
            dest=Path(tmp).joinpath(*path.parts)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(z.read(name))
        runs=read_modes(Path(tmp),a.track,spec,rows,direct)
        if a.track=='gpu':
            runs={'hf':direct,**runs}
        included=[q for q in questions if all(s['request_id'] in runs['hf'] for s in q['states'].values())]
        launch.require(len(included)*2==len(runs['hf']),'Time limit cut a question in half')
        summarize(out,included,runs,a.track)
        if a.track!='gpu':
            cpu=runs['hf']
            dump(out/'cpu_gpu_direct_agreement.json',dict(requests=len(cpu),identical_raw=sum(cpu[k]['raw_response']==direct[k]['raw_response'] for k in cpu),
                 same_parsed_answer=sum((cpu[k]['prediction'] or {}).get('answer')==(direct[k]['prediction'] or {}).get('answer') for k in cpu)))
    dump(out/'import_receipt.json',dict(archive_sha256=a.sha256,archive_bytes=a.archive.stat().st_size,
         score_code_sha256=sha256(__file__),trace_replay=True,independent_tool_result_replay=True,
         independently_retokenized_model_rounds=sum(r['usage'].get('model_calls',1) for m in runs if a.track!='gpu' or m!='hf'
                                                     for r in runs[m].values()),
         responses_per_measured_mode=len(runs['hf']),questions_recovered=len(included),planned_questions=64,
         source_archive=a.archive.name))


if __name__=='__main__':
    main()
