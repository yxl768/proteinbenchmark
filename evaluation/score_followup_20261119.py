"""Verify complete archives and apply frozen numeric/readout criteria."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from tokenizers import Tokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.score_native_positive_20261119 import strict_json,equal


def paths(mode):
    name='native_position_ablation_20261119' if mode=='native' else 'fixed_roi_blind_qa_20261119'
    return ROOT/'experiments'/name,ROOT/'review'/name


def freeze_plans():
    for mode in ['native','roi']:
        exp,out=paths(mode)
        tokenizer=ROOT/('resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json' if mode=='native' else 'resources/qwen35_27b_20261027/tokenizer.json')
        gold=ROOT/'experiments/native_positive_calibration_20261119/gold.json' if mode=='native' else exp/'targets_private.jsonl'
        freeze(exp/'scoring_plan.json',dict(scorer_sha256=sha256(__file__),tokenizer_sha256=sha256(tokenizer),
            private_gold_sha256=sha256(gold),packet_lock_sha256=sha256(out/'packet/packet.lock.json'),
            protocol_sha256=sha256(exp/'protocol.json'),
            strict_parse_helper_sha256=sha256(ROOT/'evaluation/score_native_positive_20261119.py'),
            criteria='Apply the already frozen protocol and private targets verbatim, preserving all malformed/missing/capped answers in fixed denominators. No nested extraction, text repairs or reranking.',
            freeze_timing='ROI verification/scoring code frozen before its upload/submission; native criteria inherited unchanged from the previous calibration and its pre-submission position protocol. New native verification wrapper frozen during generation, before any new raw answer was inspected.',
            native_old_raw_reference_sha256=sha256(ROOT/'review/native_positive_calibration_20261119/received/nc19_results.zip') if mode=='native' else None))
    print('FOLLOWUP_SCORING_PLANS_FROZEN',flush=True)


def read_verified(mode,archive,expected):
    exp,out=paths(mode);plan=load(exp/'scoring_plan.json')
    assert sha256(__file__)==plan['scorer_sha256'] and sha256(archive)==expected
    assert sha256(exp/'protocol.json')==plan['protocol_sha256']
    assert sha256(ROOT/'evaluation/score_native_positive_20261119.py')==plan['strict_parse_helper_sha256']
    packet=out/'packet';lock=load(packet/'packet.lock.json')
    assert sha256(packet/'packet.lock.json')==plan['packet_lock_sha256']
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        manifest=json.loads(z.read('archive_manifest.json'))['files']
        assert set(manifest)|{'archive_manifest.json'}==set(z.namelist())
        for n,v in manifest.items():
            data=z.read(n);assert len(data)==v['bytes'] and hashlib.sha256(data).hexdigest()==v['sha256']
        def j(n):return json.loads(z.read(n))
        assert j('packet.lock.json')==lock
        for n,h in lock['files'].items():assert hashlib.sha256(z.read(n)).hexdigest()==h,n
        receipt=j('collection_receipt.json');assert receipt['complete']
        assert all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in receipt['accounting'])
        count=42 if mode=='native' else 36;assert receipt['response_count']==count
        rows=[json.loads(s) for s in z.read('requests.jsonl').splitlines()];assert len(rows)==count
        runtimes={};answers={};checks={}
        for shard in ([0] if mode=='native' else range(6)):
            p='results/'+str(shard)+'/'
            runtime=j(p+'runtime.json');runtimes[shard]=runtime
            assert runtime['device']=='cpu' and runtime['dtype']=='float32' and runtime['max_new_tokens']==256
            assert runtime['requests_sha256']==lock['files']['requests.jsonl']
            assert runtime['runner_sha256']==lock['files']['runner.py']
            assert runtime['max_input_tokens']==(4096 if mode=='native' else 131072)
            assert runtime['threads']==(24 if mode=='native' else 32)
            completed=j(p+'completion.json')
            wanted=sum(r['shard']==shard for r in rows)
            assert completed['requests']==completed['actual_files']==wanted and completed['job']==runtime['job']
            assert j(p+'status.json')['status']=='completed'
            if mode=='roi':
                check=j(p+'prefill_validation.json');assert check['passed'] and all(c['greedy_equal'] for c in check['checks'])
                assert [c['input_tokens'] for c in check['checks']]==[2051,3073]
                assert runtime['prefill_chunk_size']==1024
            else:check=j(p+'position_implementation_check.json');assert check['passed']
            checks[shard]=check
        runtime_ids={r['job'] for r in runtimes.values()}
        assert runtime_ids=={r['JobIDRaw'] for r in receipt['accounting']}
        for name in z.namelist():
            if not name.startswith('results/') or '/responses/' not in name or not name.endswith('.json'):continue
            row=j(name);rid=row['request_id'];assert rid==Path(name).stem and rid not in answers;answers[rid]=row
        assert set(answers)=={r['request_id'] for r in rows}
    return rows,answers,runtimes,checks,receipt


def native(archive,expected):
    exp,out=paths('native');rows,answers,runtimes,checks,receipt=read_verified('native',archive,expected)
    plan=load(exp/'scoring_plan.json');goldfile=ROOT/'experiments/native_positive_calibration_20261119/gold.json'
    assert sha256(goldfile)==plan['private_gold_sha256']
    tokenizer=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'
    assert sha256(tokenizer)==plan['tokenizer_sha256'];tok=Tokenizer.from_file(str(tokenizer))
    gold={r['question_id']:r for r in load(goldfile)};scored=[]
    old={}
    with ZipFile(ROOT/'review/native_positive_calibration_20261119/received/nc19_results.zip') as z:
        for n in z.namelist():
            if n.startswith('results/0/responses/') and n.endswith('.json'):
                r=json.loads(z.read(n));old[r['request_id']]=r
    for q in rows:
        r=answers[q['request_id']];assert all(r[k]==v for k,v in q.items() if k not in ['prompt','sequences'])
        assert r['runner_sha256']==runtimes[0]['runner_sha256'] and r['job']=='20569634'
        assert 0<r['input_tokens']<=4096 and len(r['output_ids'])==r['output_tokens']<=256
        assert r['native_structure_blocks']==len(q['pdb_files'])
        raw=PreTrainedTokenizerBase.clean_up_tokenization(tok.decode(r['output_ids'],skip_special_tokens=True));assert raw==r['raw_response']
        pp=r['prepared_position_ids'];assert len(pp)==r['input_tokens']
        trace=r['actual_position_trace'];assert len(trace)==r['output_tokens']
        width=r['input_tokens']
        for step,t in enumerate(trace):
            pos=(pp if step==0 else [pp[-1]+step]) if q['position_policy']=='prepared_positions' else (list(range(width)) if step==0 else [width-1+step])
            assert t['step']==step and t['width']==len(pos) and t['first']==pos[0] and t['last']==pos[-1]
            assert t['physical_cache_last']==width-1+step
            assert t['positions_sha256']==hashlib.sha256(np.asarray(pos,dtype='<i8').tobytes()).hexdigest()
        parsed=strict_json(raw);g=gold[q['question_id']]
        prior=old[q['parent_request_id']]
        scored.append(dict(request_id=q['request_id'],question_id=q['question_id'],condition=q['condition'],position_policy=q['position_policy'],kind=q['kind'],
            json_valid=parsed is not None,schema_valid=parsed is not None and parsed.keys()==g['expected'].keys(),
            complete_correct=equal(parsed,g['expected']),literal_exact=(raw==g['literal']) if g['literal'] is not None else None,
            output_tokens=r['output_tokens'],at_token_limit=r['output_tokens']==256,raw_response=raw,parsed=parsed,
            prior_input_embedding_match=r['input_embeddings_sha256']==prior['input_embeddings_sha256'],
            prior_default_tokens_match=(r['output_ids']==prior['output_ids']) if q['position_policy']=='official_default' else None))
    counts=[]
    for c,p in sorted({(r['condition'],r['position_policy']) for r in scored}):
        for kind in ['all','literal_copy','visible_fact']:
            rr=[r for r in scored if (r['condition'],r['position_policy'])==(c,p) and (kind=='all' or r['kind']==kind)]
            counts.append(dict(condition=c,position_policy=p,kind=kind,n=len(rr),**{k:sum(r[k] is True for r in rr) for k in ['json_valid','schema_valid','complete_correct','literal_exact','at_token_limit']}))
    paired=[]
    for q in rows:
        if q['position_policy']!='prepared_positions':continue
        a=next(r for r in rows if r['parent_request_id']==q['parent_request_id'] and r['position_policy']=='official_default')
        x,y=answers[a['request_id']],answers[q['request_id']]
        paired.append(dict(question_id=q['question_id'],condition=q['condition'],matched_embeddings=x['input_embeddings_sha256']==y['input_embeddings_sha256'],matched_input_width=x['input_tokens']==y['input_tokens']))
    summary=dict(complete=True,job='20569634',terminal_requests=42,raw_outputs_redecoded=42,position_traces_verified=42,
        independent_control_prompts=6,new_protein_geometry_questions=0,new_independent_families=0,
        by_condition=counts,within_run_pairs=paired,all_within_run_inputs_identical=all(r['matched_embeddings'] and r['matched_input_width'] for r in paired),
        prior_default_exact_token_replays=sum(r['prior_default_tokens_match'] is True for r in scored),prior_default_replays=24,
        historical_scores_unchanged=True,archive_sha256=expected,allocated_cpu_hours=receipt['allocated_cpu_hours'],gpu_hours=0,
        execution=runtimes,implementation_checks=checks,accounting=receipt['accounting'])
    write_jsonl(out/'per_request.jsonl',scored);dump(out/'scored_summary.json',summary);print(json.dumps(summary),flush=True)


def roi(archive,expected):
    exp,out=paths('roi');rows,answers,runtimes,checks,receipt=read_verified('roi',archive,expected)
    plan=load(exp/'scoring_plan.json');goldfile=exp/'targets_private.jsonl';assert sha256(goldfile)==plan['private_gold_sha256']
    tokenizer=ROOT/'resources/qwen35_27b_20261027/tokenizer.json';assert sha256(tokenizer)==plan['tokenizer_sha256']
    tok=Tokenizer.from_file(str(tokenizer));targets={r['request_id']:r for r in read_jsonl(goldfile)};scored=[]
    for q in rows:
        r=answers[q['request_id']];assert all(r[k]==v for k,v in q.items() if k!='prompt')
        assert r['runner_sha256']==runtimes[q['shard']]['runner_sha256'] and r['job']==runtimes[q['shard']]['job']
        assert 0<r['input_tokens']<=131072 and len(r['output_ids'])==r['output_tokens']<=256 and r['prefill_chunk_size']==1024
        raw=tok.decode(r['output_ids'],skip_special_tokens=True);assert raw==r['raw_response']
        obj=strict_json(raw);expected_values=targets[q['request_id']]['expected']
        schema=obj is not None and obj.keys()==expected_values.keys();values=obj or {};fields={}
        for k,v in expected_values.items():
            got=values.get(k)
            if v is None:fields[k]=k in values and got is None;schema &= fields[k]
            elif k.startswith('reachable'):
                fields[k]=type(got) is int and got==v;schema &= type(got) is int
            else:
                finite=type(got) in (float,int) and math.isfinite(got);schema &= finite
                if k=='delta_aperture':tol=.02
                elif k.startswith('aperture'):tol=.1
                elif k=='delta_volume':tol=max(1,.02*max(expected_values['volume_A'],expected_values['volume_B']))
                else:tol=max(1,.02*v)
                fields[k]=bool(finite and abs(got-v)<=tol)
        scored.append({k:q[k] for k in ['request_id','question_id','condition','group','shard']}|dict(json_valid=obj is not None,schema_valid=bool(schema),
            complete_correct=bool(schema and all(fields.values())),correct_fields=fields,parsed=obj,raw_response=raw,
            input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],at_token_limit=r['output_tokens']==256))
    counts=[]
    for c in load(exp/'protocol.json')['conditions']:
        rr=[r for r in scored if r['condition']==c];assert len(rr)==6
        counts.append(dict(condition=c,n=6,**{k:sum(r[k] is True for r in rr) for k in ['json_valid','schema_valid','complete_correct','at_token_limit']},
            component_correct={k:sum(r['correct_fields'][k] for r in rr) for k in next(iter(targets.values()))['expected']}))
    summary=dict(complete=True,terminal_requests=36,raw_outputs_redecoded=36,questions=6,independent_families=6,
        strict_opening_positive_pairs=0,task='Primary target-chain continuous fixed-ROI geometry; stable-aperture, family-isolated model-blind extension',
        by_condition=counts,archive_sha256=expected,allocated_cpu_hours=receipt['allocated_cpu_hours'],gpu_hours=0,
        execution=runtimes,prefill_checks=checks,accounting=receipt['accounting'],historical_scores_unchanged=True)
    write_jsonl(out/'per_request.jsonl',scored);dump(out/'scored_summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','native','roi']);p.add_argument('--archive',type=Path);p.add_argument('--sha256');a=p.parse_args()
    if a.mode=='freeze':freeze_plans()
    else:{'native':native,'roi':roi}[a.mode](a.archive,a.sha256)
