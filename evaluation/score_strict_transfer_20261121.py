"""Receive and grade actual generations for three historical, training-held-out pocket families."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean
from zipfile import ZipFile

from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation.score_pocket_qa_20261114 import score
from evaluation.strict_transfer_packet_20261121 import EXP,OUT,SOURCES


def receive(name,size,digest):
    target=OUT/'received'/name
    assert Path(name).name==name and name.startswith('strict_transfer_results_') and len(digest)==64
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.exists():
        candidates=[p for p in (Path.home()/'Downloads').iterdir() if p.is_file() and p.stat().st_size==size]
        source=next(p for p in candidates if sha256(p)==digest)
        shutil.copyfile(source,target)
    assert target.stat().st_size==size and sha256(target)==digest
    return target


def evaluate(path,digest):
    assert sha256(path)==digest
    latest=OUT/'latest_verified.json'
    if latest.is_file():
        previous=load(latest);old_path=ROOT/previous['source_archive']
        assert sha256(old_path)==previous['archive_sha256']
        if old_path!=path:
            with ZipFile(old_path) as old,ZipFile(path) as new:
                for member in old.namelist():
                    if '/responses/' in member or member in ('protocol.json','submission.json'):
                        assert old.read(member)==new.read(member),member
    protocol=load(EXP/'protocol.json');ph=sha256(EXP/'protocol.json')
    req={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')};truth={}
    assert len(req)==24 and sha256(EXP/'requests.jsonl')==protocol['files']['requests.jsonl']
    tokenizer_path=ROOT/'resources/qwen35_27b_20261027/tokenizer.json'
    lock=load(ROOT/'review/md_reaudit_20261114/compositional_qa_v2/received_complete_20261115/base.lock.json')
    assert sha256(tokenizer_path)==lock['files']['tokenizer.json']['sha256']
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    for n in SOURCES:
        p=ROOT/'experiments'/n/'targets_private.jsonl'
        assert sha256(p)==protocol['sources'][n]['target_sha256']
        truth.update((r['request_id'],r) for r in read_jsonl(p))
    assert req.keys()==truth.keys()
    ckpts={u['id']:u for u in protocol['checkpoints']}
    expected={(run,rid) for run in ckpts for rid in req}
    sampled={('base_sample_'+str(seed),rid) for seed in protocol['sampling_seeds'] for rid,q in req.items() if q['condition'] in protocol['sampled_conditions']}
    assert (len(expected),len(sampled))==(312,24)
    seen=set();graded=[];completions=[];totals=defaultdict(int)
    with ZipFile(path) as z:
        names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
        get=lambda n:json.loads(z.read(n))
        assert get('protocol.json')==protocol
        sub=get('submission.json');assert sub['protocol_sha256']==ph and sub['job'].isdigit()
        for name in sorted(n for n in names if n.endswith('/complete.json')):
            data=get(name)
            assert name==f"results/{data['task']}/complete.json" and data['task'] in range(4)
            assert data['protocol_sha256']==ph and get(f"results/{data['task']}/runtime.json")['job']==data['job']
            completions.append(data)
        for name in sorted(n for n in names if '/responses/' in n):
            root,shard,run,folder,filename=name.split('/');assert root=='results' and folder=='responses'
            r=get(name);rid=r['request_id'];entry=(run,rid)
            assert entry in expected|sampled and entry not in seen and filename==rid+'.json';seen.add(entry)
            q=req[rid];sample=entry in sampled;ck=ckpts['base' if sample else run]
            runtime=get('/'.join((root,shard,'runtime.json')))
            if runtime['job']!=r['job']:
                runtime=get('/'.join((root,shard,'runtime-'+str(r['job'])+'.json')))
            assert runtime['job']==r['job'] and runtime['dtype']=='float32' and runtime['model_revision']==protocol['base_revision']
            assert runtime['protocol_sha256']==r['protocol_sha256']==ph and runtime['runner_sha256']==r['runner_sha256']==protocol['files']['runner.py']
            assert r['run']==run and ck['task']==runtime['task']==int(shard) and r['checkpoint_sha256']==ck['sha256']
            assert r['prompt_sha256']==q['prompt_sha256']==hashlib.sha256(q['prompt'].encode()).hexdigest() and r['question_id']==q['question_id']
            assert tokenizer.decode(r['output_ids'],skip_special_tokens=True)==r['raw_response'] and 0<len(r['output_ids'])==r['output_tokens']<=256
            assert 0<r['input_tokens']<=q['max_input_tokens'] and r['generation']['do_sample']==sample
            if sample:
                assert run=='base_sample_'+str(r['seed']) and r['seed'] in protocol['sampling_seeds'] and r['generation']['temperature']==.7 and r['generation']['top_p']==.9
            else:assert r['seed'] is None
            if q['condition'] in protocol['long_conditions']:
                kind='prefill_fab' if q['group'].startswith('CATH:') else 'prefill_original'
                val=get('/'.join((root,shard,run,kind,'prefill_validation.json')))
                assert val['passed'] and [v['input_tokens'] for v in val['checks']]==[2051,3073] and all(v['greedy_equal'] and v['chunk_size']==r['generation']['prefill_chunk_size'] for v in val['checks'])
            grade=score(q,truth[rid],r)
            graded.append(dict(grade,run=run,job=r['job'],seed=r['seed'],input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],elapsed_seconds=r['elapsed_seconds']))
            for k in ('input_tokens','output_tokens','elapsed_seconds'):totals[k]+=r[k]
    by_run={}
    for run in sorted({v['run'] for v in graded}):
        subset=[r for r in graded if r['run']==run]
        conds={}
        for cond in sorted({r['condition'] for r in subset}):
            rows=[r for r in subset if r['condition']==cond]
            fam={f:[r for r in rows if r['group']==f] for f in sorted({r['group'] for r in rows})}
            conds[cond]=dict(n=len(rows),complete=sum(r['complete_answer_correct'] for r in rows),label=sum(r['label_correct'] for r in rows),
                family_n=len(fam),family_macro=mean(mean(r['complete_answer_correct'] for r in rs) for rs in fam.values()),
                by_family={g:[sum(r['complete_answer_correct'] for r in rs),len(rs)] for g,rs in fam.items()})
        by_run[run]=conds
    rsmap={(r['run'],r['request_id']):r for r in graded};comparisons={}
    for run in sorted(set(ckpts)-{'base'}):
        conditions={}
        for cond in sorted({q['condition'] for q in req.values()}):
            diff=defaultdict(list)
            for rid,q in req.items():
                if q['condition']!=cond or (run,rid) not in rsmap or ('base',rid) not in rsmap:continue
                diff[q['group']].append(int(rsmap[run,rid]['complete_answer_correct'])-int(rsmap['base',rid]['complete_answer_correct']))
            if diff:
                conditions[cond]=dict(matched_pairs=sum(map(len,diff.values())),families=len(diff),
                    family_macro_difference=mean(map(mean,diff.values())),by_family={k:mean(v) for k,v in diff.items()})
        comparisons[run]=conditions
    sample_stability={}
    for rid in req:
        rows=[rsmap.get(('base_sample_'+str(s),rid)) for s in protocol['sampling_seeds']]
        if not all(rows):continue
        assigned=[r['parsed'].get('more_open') if r['schema_valid'] else None for r in rows]
        sample_stability[rid]=dict(question_id=req[rid]['question_id'],condition=req[rid]['condition'],group=req[rid]['group'],answers=assigned,
            three_valid_same_label=None not in assigned and len(set(assigned))==1,all_three_complete=all(r['complete_answer_correct'] for r in rows))
    complete=seen==expected|sampled and {v['task'] for v in completions}==set(range(4))
    out=dict(source_archive=path.relative_to(ROOT).as_posix(),archive_sha256=digest,job=sub['job'],generation_job_ids=sorted({r['job'] for r in graded}),verified_greedy=len(seen&expected),expected_greedy=312,
        verified_sampled=len(seen&sampled),expected_sampled=24,complete=complete,task_completions=completions,totals=dict(totals),
        by_run=by_run,matched_against_base=comparisons,stochastic_repetitions=sample_stability)
    folder=OUT/'scored'/path.stem;write_jsonl(folder/'rows.jsonl',graded);dump(folder/'summary.json',out)
    if latest.exists():
        prev=load(latest);assert len(seen)>=prev['verified_greedy']+prev['verified_sampled'],'Older snapshot cannot replace a more complete one.'
    out['scored_rows']=(folder/'rows.jsonl').relative_to(ROOT).as_posix();out['rows_sha256']=sha256(folder/'rows.jsonl')
    dump(latest,out)
    print('VERIFIED',out['job'],out['verified_greedy'],'/312',out['verified_sampled'],'/24','complete',complete)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');ap.add_argument('bytes',type=int);ap.add_argument('sha256')
    a=ap.parse_args();evaluate(receive(a.name,a.bytes,a.sha256),a.sha256)
