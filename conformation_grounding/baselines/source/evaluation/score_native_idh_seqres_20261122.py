"""Verify and grade full-sequence masked native responses from all three Slurm shards."""
import argparse
from collections import defaultdict
import hashlib
import json
from math import exp,isfinite
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation.native_idh_choice_20261122 import logsum
from evaluation.score_remaining_qa_20261113 import score_row


NAME='native_idh_seqres_20261122'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))


def score(name,size,digest):
    assert re.fullmatch(r'native_idh_seqres_results_20261122_[a-z0-9_]+\.zip',name) and re.fullmatch(r'[0-9a-f]{64}',digest)
    path=OUT/'received'/name;path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        src=next(p for p in (Path.home()/'Downloads').iterdir() if p.is_file() and p.stat().st_size==size and sha256(p)==digest)
        shutil.copyfile(src,path)
    assert path.stat().st_size==size and sha256(path)==digest
    plan=load(EXP/'protocol.json');lock=load(EXP/'packet.lock.json')
    for f,h in [('requests.jsonl',plan['requests_sha256']),('choices.jsonl',plan['choices_sha256']),('targets_private.jsonl',plan['free_labels']),('choice_targets_private.jsonl',plan['choice_labels'])]:
        assert sha256(EXP/f)==h
    support=load(OUT/'coordinate_support.json');assert sha256(OUT/'coordinate_support.json')==plan['mask_sha256'] and support['full_rows']==693 and support['observed_rows']==plan['common_rows']
    assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==plan['free_scorer'] and sha256(OUT/'parser_control.json')==plan['parser_control']
    assert load(OUT/'parser_control.json')['identical_features']
    queries={r['request_id']:(mode,r) for file,mode in [('requests.jsonl','json'),('choices.jsonl','choice')] for r in read_jsonl(EXP/file)}
    truth={r['request_id']:r for f in ('targets_private.jsonl','choice_targets_private.jsonl') for r in read_jsonl(EXP/f)}
    assert len(queries)==171 and queries.keys()==truth.keys()
    model=load(ROOT/'experiments/evolllama_native_20261115/model_manifest.json');tokfile=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'
    assert sha256(tokfile)==next(f['sha256'] for f in model['files'] if f['path']=='llm/tokenizer.json')
    tok=Tokenizer.from_file(str(tokfile));letter_ids={k:[tok.encode(w,add_special_tokens=False).ids[0] for w in (k,' '+k)] for k in 'ABCDE'}
    seen=set();free=[];choices=[];jobs={};proofs={}
    with ZipFile(path) as z:
        names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
        read=lambda n:json.loads(z.read(n))
        assert read('protocol.json')==plan and read('packet.lock.json')==lock
        sent=read('submitted.json')
        for k in range(3):
            prefix=f'results/{k}/';rt=read(prefix+'runtime.json');proof=read(prefix+'input_audit.json');done=read(prefix+'completion.json')
            job=sent['pb_idhmask22_'+str(k)]['job'];jobs[str(k)]=job
            assert job==rt['job']==done['job'] and rt['shard']==done['shard']==str(k) and rt['dtype']=='float32' and not rt['do_sample']
            assert rt['runner']==lock['files']['worker.py'] and rt['parser']==lock['files']['input_parser.py'] and rt['option_tokens']==letter_ids
            assert rt['protocol']==sha256(EXP/'protocol.json') and rt['model_manifest']==plan['model_manifest_sha256'] and rt['audit']==hashlib.sha256(z.read(prefix+'input_audit.json')).hexdigest()
            assert all(proof[p] for p in ('passed','actual_encoder','masked_structure_representation_zero','masked_fused_rows_equal_across_states','no_truncation'))
            assert proof['fused_A']!=proof['fused_B'] and proof['full_rows']==693 and proof['common_rows']==support['observed_rows']
            assert set(proof['projection_errors'])=={'se3','renumber','anonymous','swapped','identical_A'} and max(proof['projection_errors'].values())<=.002
            assert all(v['mask_sha256']==plan['mask_bits_sha256'] and v['interchain_edges']>0 for v in proof['states'].values())
            proofs[str(k)]=proof
            members=[n for n in names if n.startswith(prefix+'responses/') and n.endswith('.json')]
            assert len(members)==done['requests']==done['responses']==plan['per_shard'][str(k)]
            for n in sorted(members):
                r=read(n);rid=r['request_id'];mode,q=queries[rid];t=truth[rid]
                assert rid not in seen and n==prefix+'responses/'+rid+'.json' and q['shard']==k and r['mode']==mode;seen.add(rid)
                assert r['job']==job and r['runner']==rt['runner'] and r['parser']==rt['parser'] and r['native_blocks']==len(q['pdb_files'])
                assert r['prompt_sha256']==q['prompt_sha256']==hashlib.sha256(q['prompt'].encode()).hexdigest()
                assert r['output_tokens']==len(r['output_ids']) and re.fullmatch(r'[0-9a-f]{64}',r['embeddings_sha256'])
                lim=1 if mode=='choice' else 256;assert 0<r['output_tokens']<=lim and 0<r['input_tokens'] and r['input_tokens']+lim<=4096
                meta=dict(job=job,row_sha256=hashlib.sha256(z.read(n)).hexdigest(),native_blocks=r['native_blocks'],input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],seconds=r['seconds'])
                if mode=='json':
                    assert r['raw_response']==PreTrainedTokenizerBase.clean_up_tokenization(tok.decode(r['output_ids'],skip_special_tokens=True))
                    free.append(dict(score_row(q,t,r),**meta));continue
                assert r['raw_response']==tok.decode(r['output_ids'],skip_special_tokens=False)
                oscores=r['option_scores'];assert set(oscores)==set('ABCDE') and all(len(v)==2 and all(map(isfinite,v)) for v in oscores.values())
                logs={k:logsum(v) for k,v in oscores.items()};mass=exp(logsum(list(logs.values()))-r['vocabulary_logsumexp']);assert 0<=mass<=1.0001
                raw=r['raw_response'];actual=q['options'].get(raw.strip()) if re.fullmatch(' ?[A-E]',raw) else None
                restricted=q['options'][max(logs,key=logs.get)]
                choices.append(dict(request_id=rid,question_id=q['question_id'],condition=q['condition'],permutation=q['permutation'],raw=raw,
                    greedy_correct=actual==t['expected'],greedy_valid=actual is not None,restricted_correct=restricted==t['expected'],expected=t['expected'],
                    restricted_prediction=restricted,option_mass=mass,**meta))
        accounting={}
        for line in z.read('results/sacct.txt').decode().splitlines():
            job,display,state,seconds,cpus,partition,account,exitcode=line.strip().rstrip('|').split('|')
            assert job==display and job in jobs.values() and job not in accounting
            assert state=='COMPLETED' and exitcode=='0:0' and partition=='freecpuQ' and account=='free'
            assert int(seconds)>0 and int(cpus)==24
            accounting[job]=dict(state=state,exit_code=exitcode,partition=partition,elapsed_seconds=int(seconds),allocated_cpus=int(cpus))
        assert set(accounting)==set(jobs.values())
    assert seen==queries.keys() and len(free)==99 and len(choices)==72
    scorefile=OUT/'free_scores.jsonl';choicefile=OUT/'choice_scores.jsonl';write_jsonl(scorefile,free);write_jsonl(choicefile,choices)
    metrics=('json_valid','schema_valid','labels_correct','distances_correct','witnesses_correct','change_correct','complete_answer_correct')
    free_stats={c:{m:sum(r[m] is True for r in free if r['condition']==c) for m in metrics} for c in sorted({r['condition'] for r in free})}
    conds={};all_matched=defaultdict(dict)
    for r in choices:all_matched[r['question_id'],r['permutation']][r['condition']]=r
    assert len(all_matched)==18
    for group in all_matched.values():
        assert len(group)==4 and all(queries[r['request_id']][1]['options']==queries[group['native_AB']['request_id']][1]['options'] for r in group.values())
    for c in sorted({r['condition'] for r in choices}):
        rs=[r for r in choices if r['condition']==c];pairs=defaultdict(list)
        for r in rs:pairs[r['question_id']].append(r)
        assert len(rs)==18 and len(pairs)==9 and all({v['permutation'] for v in g}=={0,1} for g in pairs.values())
        conds[c]=dict(greedy=sum(r['greedy_correct'] for r in rs),restricted=sum(r['restricted_correct'] for r in rs),
            both_greedy=sum(all(r['greedy_correct'] for r in g) for g in pairs.values()),both_restricted=sum(all(r['restricted_correct'] for r in g) for g in pairs.values()),mean_mass=sum(r['option_mass'] for r in rs)/len(rs))
    core_dir=ROOT/'review/native_idh_choice_20261122'
    core_receipt=load(core_dir/'latest_verified.json')
    assert core_receipt['complete'] and sha256(core_dir/'scores.jsonl')==core_receipt['scores_sha256']
    core={(r['question_id'],r['condition'],r['permutation']):r for r in read_jsonl(core_dir/'scores.jsonl')}
    core_inputs={r['request_id']:r for r in read_jsonl(ROOT/'experiments/native_idh_choice_20261122/requests.jsonl')}
    matches=[]
    for r in choices:
        old=core[r['question_id'],r['condition'],r['permutation']]
        old_q=core_inputs[old['request_id']];new_q=queries[r['request_id']][1]
        assert old_q['options']==new_q['options'] and old_q['pair_id']==new_q['pair_id'] and old['expected']==r['expected']
        matches.append(dict(question_id=r['question_id'],condition=r['condition'],order=r['permutation'],options=new_q['options'],
            core_id=old['request_id'],full_id=r['request_id'],expected=r['expected'],core_category=old['restricted_category'],
            full_category=r['restricted_prediction'],core_correct=old['restricted_correct'],full_correct=r['restricted_correct']))
    assert len(matches)==len(core)==72
    matched_file=OUT/'paired_with_contiguous_regions.jsonl';write_jsonl(matched_file,matches)
    result=dict(complete=True,questions=9,free=99,choices=72,physical_pairs=1,full_sequence_rows=693,observed_backbone_rows=plan['common_rows'],
        symmetric_masked_rows=support['masked_rows'],fully_observed_assembly=False,shard_jobs=jobs,json_by_condition=free_stats,choice_by_condition=conds,
        unchanged_native_swapped_sequence=sum(len({d[c]['restricted_prediction'] for c in ('native_AB','swapped','sequence')})==1 for d in all_matched.values()),
        native_blocks_free=sum(r['native_blocks']>0 for r in free),native_blocks_choice=sum(r['native_blocks']>0 for r in choices),
        source_archive=path.relative_to(ROOT).as_posix(),archive_sha256=digest,free_scores_sha256=sha256(scorefile),choice_scores_sha256=sha256(choicefile),
        slurm_records=accounting,allocated_cpu_core_hours=sum(v['elapsed_seconds']*v['allocated_cpus'] for v in accounting.values())/3600,
        matched_with_contiguous_regions_sha256=sha256(matched_file),native_category_unchanged_after_extending_input=sum(
            r['core_category']==r['full_category'] for r in matches if r['condition']=='native_AB'),
        max_invariance_error=max(max(p['projection_errors'].values()) for p in proofs.values()))
    dump(OUT/'latest_verified.json',result);print('VERIFIED_FULL_SEQRES',jobs,'rows',result['observed_backbone_rows'],'free',free_stats['paired'],'choices',conds,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');ap.add_argument('size',type=int);ap.add_argument('sha256');args=ap.parse_args();score(args.name,args.size,args.sha256)
