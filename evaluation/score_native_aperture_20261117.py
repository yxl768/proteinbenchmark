"""Accept an independently checksummed Slurm result and score its eleven frozen requests."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from tokenizers import Tokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256, write_jsonl
from evaluation.score_remaining_qa_20261113 import score_row

EXP=ROOT/'experiments/native_aperture_20261117'
OUT=ROOT/'review/native_aperture_20261117'
PACKET=ROOT/'deliverables/native_aperture_20261117.zip'
TOKENIZER=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'

def prepared():
    proto=load(EXP/'protocol.json')
    assert sha256(EXP/'targets_private.jsonl')==proto['target_sha256']
    assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==proto['scorer_sha256']
    assert sha256(TOKENIZER)==proto['tokenizer_sha256']
    reqs=read_jsonl(EXP/'requests.jsonl');lookup={r['request_id']:r for r in reqs}
    targets={t['request_id']:t for t in read_jsonl(EXP/'targets_private.jsonl')}
    assert len(reqs)==len(lookup)==len(targets)==11 and targets.keys()==lookup.keys()
    assert {r['condition'] for r in reqs}==set(proto['conditions'])
    lock=load(EXP/'packet.lock.json')['files']
    with ZipFile(PACKET) as p:
        assert p.testzip() is None and set(p.namelist())==set(lock)|{'packet.lock.json'}
        for f,h in lock.items():assert hashlib.sha256(p.read(f)).hexdigest()==h
    for r in reqs:
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        assert [hashlib.sha256(s.encode()).hexdigest() for s in r['sequences']]==r['sequence_sha256']
        for f in r['pdb_files']:assert sha256(EXP/f['path'])==f['sha256']==lock[f['path']]
    return proto,lookup,targets,lock

def score(archive,expected_sha):
    assert sha256(archive)==expected_sha,'result differs from independent remote SHA-256'
    proto,lookup,targets,lock=prepared()
    tok=Tokenizer.from_file(str(TOKENIZER));scored=[];seen=set()
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        def record(key):return json.loads(z.read(key))
        assert record('packet.lock.json')==load(EXP/'packet.lock.json')
        for f,h in lock.items():
            if not f.startswith('inputs/'):assert hashlib.sha256(z.read(f)).hexdigest()==h
        receipt=record('receipt.json');acct,=receipt['sacct'].strip().splitlines();a=acct.split('|')
        job=receipt['job'];assert job=='20561722' and a[2:4]==['COMPLETED','0:0'] and receipt['response_count']==11
        submission=record('submission.json');assert submission['job'].split(';')[0]==job and '--partition=freecpuQ' in submission['command']
        prefix='results/0/';runtime=record(prefix+'runtime.json');audit=record(prefix+'input_audit.json')
        assert runtime['job']==a[0] and runtime['device']=='cpu' and runtime['dtype']=='float32' and not runtime['do_sample']
        assert runtime['threads']==int(a[5]) and runtime['max_new_tokens']==proto['max_new_tokens']==512 and runtime['max_input_tokens']==4096
        for key,f in [('runner','runner.py'),('requests','requests.jsonl'),('protocol','protocol.json'),('model_manifest','model_manifest.json')]:
            assert runtime[key+'_sha256']==lock[f]
        assert hashlib.sha256(z.read(prefix+'input_audit.json')).hexdigest()==runtime['input_audit_sha256']
        check,=audit['pairs'];assert audit['passed'] and check['passed'] and check['chains']==1 and check['residues']==241
        assert check['all_backbone_rows_present'] and check['state_features_differ'] and not check['sequence_fallback'] and not check['truncated_residues']
        assert max(check['se3_raw_difference'],check['se3_projected_difference'],check['identical_projected_difference'],*check['identifier_projected_errors'].values())<=check['atol']
        completion=record(prefix+'completion.json');assert completion['job']==runtime['job'] and completion['requests']==completion['actual_files']==11
        for name in z.namelist():
            if not name.startswith(prefix+'responses/') or not name.endswith('.json'):continue
            r=record(name);rid=r['request_id'];assert rid==Path(name).stem and rid not in seen
            seen.add(rid);q=lookup[rid]
            assert all(r[k]==v for k,v in q.items() if k not in ('prompt','sequences'))
            assert r['runner_sha256']==lock['runner.py'] and r['job']==runtime['job'] and r['native_structure_blocks']==len(q['pdb_files'])
            assert r['projection_fusion_flags']==[q['projection_fusion']]*2 and 0<r['input_tokens']<=4096-512
            assert len(r['output_ids'])==r['output_tokens']<=512 and r['inference_seconds']>0
            raw=PreTrainedTokenizerBase.clean_up_tokenization(tok.decode(r['output_ids'],skip_special_tokens=True))
            assert raw==r['raw_response'],'token decoding mismatch'
            row=score_row(q,targets[rid],r)
            row.update(at_token_limit=r['output_tokens']==512,output_tokens=r['output_tokens'],input_tokens=r['input_tokens'])
            scored.append(row)
        assert seen==lookup.keys()
    scored.sort(key=lambda r:proto['conditions'].index(r['condition']))
    write_jsonl(OUT/'per_request.jsonl',scored)
    summary=dict(job=job,complete=True,questions=1,families=1,actual_generations=len(scored),raw_redecoded=len(scored),
        full_correct=sum(r['complete_answer_correct'] for r in scored),json_valid=sum(r['json_valid'] for r in scored),
        sequence_abstention_correct=next(r['complete_answer_correct'] for r in scored if r['condition']=='sequence'),
        allocated_cpu_hours=int(a[4])*int(a[5])/3600,actual_threads=runtime['threads'],gpu_hours=0,archive_sha256=expected_sha,
        packet_sha256=sha256(PACKET),full_chain_input_audit=audit,sacct=receipt['sacct'],per_request_sha256=sha256(OUT/'per_request.jsonl'))
    dump(OUT/'scored_summary.json',summary);print(json.dumps(summary))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path,nargs='?');p.add_argument('--sha256');a=p.parse_args()
    if a.archive:
        assert a.sha256;score(a.archive,a.sha256)
    else:
        _,rows,_,_=prepared();print('Verified frozen public and private files for',len(rows),'requests. No model responses scored.')
