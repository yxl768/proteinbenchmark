"""Verify actual token IDs, joint native embeddings and per-question scores for human IDH3."""
from collections import Counter,defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation.score_remaining_qa_20261113 import score_row

NAME='native_idh_core_qa_20261121'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))


def receive(name,size,checksum):
    assert re.fullmatch(r'native_idh_core_results_[0-9]{8}_[0-9]{6}\.zip',name)
    assert re.fullmatch('[0-9a-f]{64}',checksum)
    target=OUT/'received'/name
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.exists():
        found=next(p for p in (Path.home()/'Downloads').iterdir() if p.is_file() and p.stat().st_size==size and sha256(p)==checksum)
        shutil.copyfile(found,target)
    assert sha256(target)==checksum and target.stat().st_size==size
    return target


def score(path):
    plan=load(EXP/'protocol.json')
    rules=load(EXP/'packet.lock.json')
    req={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')}
    gold={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    assert req.keys()==gold.keys() and len(req)==plan['requests']==99
    assert sha256(EXP/'requests.jsonl')==plan['request_sha256'] and sha256(EXP/'targets_private.jsonl')==plan['private_target_sha256']
    assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==plan['score_sha256']
    manifest=ROOT/'experiments/evolllama_native_20261115/model_manifest.json'
    assert sha256(manifest)==plan['model_manifest_sha256']
    tokens=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'
    tinfo,=[v for v in load(manifest)['files'] if v['path']=='llm/tokenizer.json']
    assert sha256(tokens)==tinfo['sha256']
    tokenizer=Tokenizer.from_file(str(tokens))
    rows=[];jobs={};complete=set();seen=set()
    latest=OUT/'latest_verified.json'
    with ZipFile(path) as z:
        names=set(z.namelist())
        assert len(names)==len(z.namelist()) and z.testzip() is None
        get=lambda n:json.loads(z.read(n))
        assert get('protocol.json')==plan and get('packet.lock.json')==rules
        if latest.is_file():
            prev=load(latest)
            assert sha256(ROOT/prev['archive'])==prev['archive_sha256']
            with ZipFile(ROOT/prev['archive']) as old:
                assert all(z.read(n)==old.read(n) for n in old.namelist() if '/responses/' in n)
        sent=get('submitted.json')
        for s in range(3):
            part='results/'+str(s)+'/'
            entry=sent['pb_idhcore21_'+str(s)]
            job=entry['job'];jobs[str(s)]=job
            assert job.isdigit() and entry['unit']==str(s)
            if part+'runtime.json' not in names:continue
            rt=get(part+'runtime.json')
            assert rt['job']==job and rt['dtype']=='float32' and rt['device']=='cpu' and rt['do_sample'] is False
            assert rt['requests_sha256']==plan['request_sha256'] and rt['protocol_sha256']==sha256(EXP/'protocol.json')
            assert rt['model_manifest_sha256']==plan['model_manifest_sha256'] and rt['runner_sha256']==rules['files']['engine.py']
            assert rt['input_audit_sha256']==hashlib.sha256(z.read(part+'input_audit.json')).hexdigest()
            aa=get(part+'input_audit.json');assert aa['passed'] and len(aa['pairs'])==1
            a=aa['pairs'][0]
            assert a['passed'] and a['all_backbone_rows_present'] and not a['sequence_fallback'] and a['truncated_residues']==0
            assert a['state_features_differ'] and a['chains']==2 and a['residues']==plan['native_rows_per_state']==571
            assert a['identical_projected_difference']<=.002 and a['se3_projected_difference']<=.002
            members=sorted(n for n in names if n.startswith(part+'responses/') and n.endswith('.json'))
            for n in members:
                r=get(n);rid=r['request_id'];q=req[rid]
                assert rid not in seen and n==part+'responses/'+rid+'.json' and q['shard']==s
                seen.add(rid)
                assert r['job']==job and r['runner_sha256']==rt['runner_sha256']
                assert all(r[k]==v for k,v in q.items() if k not in ('prompt','sequences'))
                assert hashlib.sha256(q['prompt'].encode()).hexdigest()==q['prompt_sha256']
                assert 0<r['input_tokens']<=4096 and 0<len(r['output_ids'])==r['output_tokens']<=256
                assert re.fullmatch('[0-9a-f]{64}',r['input_embeddings_sha256'])
                assert r['native_structure_blocks']==len(q['pdb_files']) and r['projection_fusion_flags']==[q['projection_fusion']]*2
                text=PreTrainedTokenizerBase.clean_up_tokenization(tokenizer.decode(r['output_ids'],skip_special_tokens=True))
                assert text==r['raw_response']
                rows.append(dict(score_row(q,gold[rid],r),job=job,input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],
                    inference_seconds=r['inference_seconds'],native_blocks=r['native_structure_blocks'],gold_change=gold[rid]['change'],
                    source_row_sha256=hashlib.sha256(z.read(n)).hexdigest()))
            if part+'completion.json' in names:
                done=get(part+'completion.json')
                assert done['job']==job and done['shard']==s and len(members)==done['actual_files']==done['requests']==33
                complete.add(s)
    groups=defaultdict(list)
    for r in rows:groups[r['condition']].append(r)
    metrics=('json_valid','schema_valid','complete_answer_correct','labels_correct','distances_correct','witnesses_correct','change_correct')
    stats={k:dict(n=len(vals),**{m:sum(r[m] is True for r in vals) for m in metrics}) for k,vals in sorted(groups.items())}
    folder=OUT/'scored'/path.stem
    write_jsonl(folder/'rows.jsonl',rows)
    result=dict(complete=seen==req.keys() and complete=={0,1,2},responses=len(rows),questions=len({r['question_id'] for r in rows}),
        full_assembly=False,common_native_rows_per_state=571,shard_jobs=jobs,completed_shards=sorted(complete),
        projection_fused_responses=sum(r['native_blocks']>0 for r in rows),by_condition=stats,
        archive=path.relative_to(ROOT).as_posix(),archive_sha256=sha256(path),rows=(folder/'rows.jsonl').relative_to(ROOT).as_posix(),
        rows_sha256=sha256(folder/'rows.jsonl'),input_tokens=sum(r['input_tokens'] for r in rows),output_tokens=sum(r['output_tokens'] for r in rows),
        inference_seconds=sum(r['inference_seconds'] for r in rows))
    dump(folder/'summary.json',result);dump(latest,result)
    print('VERIFIED_NATIVE',len(rows),result['complete'],stats.get('paired'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name');parser.add_argument('bytes',type=int);parser.add_argument('sha256')
    args=parser.parse_args()
    score(receive(args.name,args.bytes,args.sha256))
