"""Evidence verification for new packets; delegates to unchanged frozen scorers."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.score_pocket_qa_20261114 import score as pocket_score, METRICS as POCKET_METRICS
from evaluation.score_remaining_qa_20261113 import score_row as native_score


def read_archive(path, expected_sha):
    assert sha256(path) == expected_sha, 'Independent transfer checksum mismatch'
    with ZipFile(path) as z:
        assert len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None
        assert sum(x.file_size for x in z.infolist()) < 100_000_000
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in info.filename
            assert (info.external_attr >> 16) & 0o170000 != 0o120000
        return {n: json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}


def counts(rows, fields):
    return {k: dict(correct=sum(r[k] is True for r in rows), n=sum(r[k] is not None for r in rows)) for k in fields}


def verify_output(row, req, runtime, runner, max_input):
    assert row['runner_sha256'] == runtime['runner_sha256'] == runner
    assert row['job'] == runtime['job'] and row['shard'] == runtime['shard'] == req['shard']
    assert hashlib.sha256(req['prompt'].encode()).hexdigest() == req['prompt_sha256']
    assert 0 < len(row['output_ids']) == row['output_tokens'] <= 256
    assert all(type(x) is int and x >= 0 for x in row['output_ids'])
    assert 0 < row['input_tokens'] <= max_input
    assert isinstance(row['raw_response'], str)
    assert runtime['device'] == 'cpu' and runtime['dtype'] == 'float32' and runtime['gpu_seconds'] == 0
    assert runtime['max_input_tokens'] == max_input and runtime['max_new_tokens'] == 256 and runtime['batch'] == 1
    for key in req:
        if key not in ('prompt', 'sequences'):
            assert row[key] == req[key], (req['request_id'], key)


def fab(data, archive_sha):
    exp=ROOT/'experiments/fab_pocket_qa_20261115';lock=load(exp/'packet.lock.json');protocol=load(exp/'protocol.json')
    requests=read_jsonl(exp/'requests.jsonl');targets={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')}
    assert len(requests)==6 and sha256(exp/'requests.jsonl')==lock['requests_sha256']
    assert sha256(exp/'protocol.json')==lock['protocol_sha256']
    assert sha256(ROOT/'evaluation/score_pocket_qa_20261114.py')==protocol['scorer_sha256']
    request_map={r['request_id']:r for r in requests};found={};execution={};completed=set()
    roots={'fab_pocket_qa_20261115':None,'fab_pocket_retry_20261115':'fab_pocket_retry_20261115',
           'fab_pocket_retry2_20261115':'fab_pocket_retry2_20261115'}
    for root,version in roots.items():
        if root+'/packet.lock.json' not in data:continue
        assert data[root+'/packet.lock.json']==lock
        assert data[root+'/input_audit.json']['passed'] is True
        runner=lock['runner_sha256'];amendment=None
        if version:
            ap=ROOT/'experiments'/version/'amendment.json';amendment=load(ap)
            assert data[root+'/amendment.json']==amendment
            runner=sha256(ROOT/'cluster'/(version+'.py'));assert amendment['runner_sha256']==runner
            assert amendment['original_runner_sha256']==lock['runner_sha256']
            assert amendment['requests_sha256']==lock['requests_sha256'] and amendment['protocol_sha256']==lock['protocol_sha256']
        else:assert runner==sha256(ROOT/'cluster/fab_pocket_cpu_20261115.py')
        for shard in (0,1):
            prefix=f'{root}/results/{shard}/';names=[n for n in data if n.startswith(prefix+'responses/')]
            if not names:continue
            assert prefix+'failure.json' not in data
            runtime=data[prefix+'runtime.json'];validation=data[prefix+'prefill_validation.json']
            assert validation['passed'] is True and validation['rtol']==1e-4 and validation['atol']==.002
            assert [c['input_tokens'] for c in validation['checks']]==[2051,3073]
            chunk=runtime['prefill_chunk_size']
            assert all(c['greedy_equal'] is True and c['chunk_size']==chunk for c in validation['checks'])
            assert runtime['base_revision']==lock['base_revision'] and runtime['requests_sha256']==lock['requests_sha256']
            assert runtime['transformers']=='5.19.0'
            if amendment:
                assert runtime['amendment_sha256']==sha256(ap)
                assert chunk in amendment['prefill_chunk_candidates'] and shard==0
                selection=data[prefix+'prefill_selection.json']
                assert selection['selected']==chunk and selection['candidates']==amendment['prefill_chunk_candidates']
                assert selection['attempts'][-1]==dict(chunk=chunk,passed=True)
            else:assert chunk==1024
            ids=[]
            for name in names:
                row=data[name];rid=row['request_id'];assert rid not in found
                req=request_map[rid];verify_output(row,req,runtime,runner,196608)
                assert row['prefill_chunk_size']==chunk
                if req['condition'] in ('full_atoms','se3_full_atoms'):
                    assert row['input_tokens']>130000, 'Complete atom input must not be truncated'
                found[rid]=row;ids.append(rid)
            done=data.get(prefix+'completion.json')
            if done:
                assert done['job']==runtime['job'] and done['shard']==shard and done['requests']==done['actual_files']==len(ids)==3
                assert {request_map[i]['shard'] for i in ids}=={shard};completed.add(shard)
            execution[f'{root}/{shard}']=dict(runtime=runtime,prefill_validation=validation,completion=done)
    scored=[pocket_score(r,targets[r['request_id']],found.get(r['request_id'])) for r in requests]
    result=dict(complete=len(found)==6 and completed=={0,1},requests=6,actual_responses=len(found),missing=6-len(found),questions=1,families=1,
        conditions={c:counts([r for r in scored if r['condition']==c],POCKET_METRICS) for c in protocol['conditions']},
        archive_sha256=archive_sha,requests_sha256=lock['requests_sha256'],targets_sha256=sha256(exp/'targets_private.jsonl'),
        frozen_scorer_sha256=protocol['scorer_sha256'],execution=execution,
        scope='One additional curated Fab pair in one immunoglobulin group; complete atom coordinate text and facts reported separately. No native-encoder or new family-blind test claim; no confidence interval from one family.')
    return scored,result


def native(data, archive_sha):
    exp=ROOT/'experiments/evolllama_native_20261115';lock=load(exp/'packet.lock.json');protocol=load(exp/'protocol.json')
    requests=read_jsonl(exp/'requests.jsonl');targets={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')}
    assert len(requests)==72 and sha256(exp/'requests.jsonl')==lock['files']['requests.jsonl']
    assert sha256(exp/'protocol.json')==lock['files']['protocol.json']
    runner=sha256(ROOT/'cluster/evolllama_native_20261115.py');assert runner==lock['runner_sha256']
    assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==protocol['scorer_sha256']
    root='native_evolllama_20261115';request_map={r['request_id']:r for r in requests};found={};execution={};completed=set()
    if root+'/packet.lock.json' in data:assert data[root+'/packet.lock.json']==lock
    variant='qa_results'
    if any(n.startswith(root+'/qa_results_v2/') and '/responses/' in n for n in data):
        assert not any(n.startswith(root+'/qa_results/') and '/responses/' in n for n in data), 'Do not pool execution variants'
        variant='qa_results_v2'
        amended=ROOT/'experiments/evolllama_native_cpu_v2_20261115'
        amended_lock=load(amended/'native_cpu_v2.lock.json')
        assert all(amended_lock['files'][k]==v for k,v in lock['files'].items())
        assert set(amended_lock['files'])==set(lock['files'])|{'native_cpu_v2_amendment.json'}
        assert data[root+'/native_cpu_v2.lock.json']==amended_lock
        runner=sha256(ROOT/'cluster/evolllama_native_cpu_v2_20261115.py');assert runner==amended_lock['runner_sha256']
        amended_sha=sha256(amended/'native_cpu_v2_amendment.json')
        assert amended_lock['files']['native_cpu_v2_amendment.json']==amended_sha
    for shard in (0,1,2):
        prefix=f'{root}/{variant}/{shard}/';names=[n for n in data if n.startswith(prefix+'responses/')]
        if not names:continue
        assert prefix+'failure.json' not in data
        assert data[root+'/model_manifest.json']==load(exp/'model_manifest.json')
        stage=data[root+'/stage_completion.json'];assert stage['status']=='complete'
        assert stage['model_manifest_sha256']==lock['files']['model_manifest.json']
        runtime=data[prefix+'runtime.json'];audit=data[prefix+'input_path_audit.json']
        assert audit['passed'] is True and audit['sequence_fallback'] is False and audit['truncated_residues']==0
        assert audit['observed_chains_per_state']==4 and audit['residues_per_state']==574 and audit['state_features_differ'] is True
        assert audit['structure_embedding_shape']==[2,574,128] and audit['sequence_embedding_shape']==[2,574,1280] and audit['fused_embedding_shape']==[2,574,4096]
        assert audit['se3_atol']==.002 and audit['se3_max_abs_difference']<=.002 and audit['projected_se3_max_abs_difference']<=.002
        assert runtime['requests_sha256']==lock['files']['requests.jsonl'] and runtime['protocol_sha256']==lock['files']['protocol.json']
        assert runtime['model_manifest_sha256']==lock['files']['model_manifest.json'] and runtime['transformers']=='4.43.2'
        assert runtime['do_sample'] is False and runtime['seed']==20261115 and runtime['official_classes_unchanged'] is True
        if variant=='qa_results_v2':assert runtime['operational_amendment_sha256']==amended_sha
        for name in names:
            row=data[name];rid=row['request_id'];assert rid not in found
            req=request_map[rid];verify_output(row,req,runtime,runner,4096)
            assert row['native_structure_blocks']==len(req['pdb_files'])
            assert len(row['input_embeddings_sha256'])==64
            if variant=='qa_results_v2':assert row['projection_fusion_flags']==[req['projection_fusion']]*2
            found[rid]=row
        done=data.get(prefix+'completion.json')
        if done:
            assert done['job']==runtime['job'] and done['shard']==shard and done['requests']==done['actual_files']==len(names)==24
            completed.add(shard)
        execution[str(shard)]=dict(runtime=runtime,input_path_audit=audit,completion=done)
    scored=[native_score(r,targets[r['request_id']],found.get(r['request_id'])) for r in requests]
    metrics=('json_valid','schema_valid','labels_correct','change_correct','distances_correct','witnesses_correct','complete_answer_correct','missing','at_token_limit')
    result=dict(complete=len(found)==72 and completed=={0,1,2},requests=72,actual_responses=len(found),missing=72-len(found),questions=9,families=1,
        actual_native_structure_responses=sum(r['condition'] in protocol['native_primary_conditions'] for r in found.values()),
        actual_facts_sequence_controls=sum(r['condition'] in ('facts','sequence') for r in found.values()),
        conditions={c:counts([r for r in scored if r['condition']==c],metrics) for c in protocol['conditions']},
        archive_sha256=archive_sha,requests_sha256=lock['files']['requests.jsonl'],targets_sha256=sha256(exp/'targets_private.jsonl'),
        frozen_scorer_sha256=protocol['scorer_sha256'],execution=execution,
        scope='One hemoglobin family, frozen nine questions; 54 native structure requests and 18 facts/sequence controls. Not multi-family evidence. No confidence interval from one family.')
    return scored,result


def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--require-complete',action='store_true')
    a=p.parse_args();data=read_archive(a.archive,a.sha256)
    for name,fn in [('fab',fab),('evolllama',native)]:
        rows,result=fn(data,a.sha256)
        if a.require_complete:assert result['complete'],name+' remains incomplete'
        result['verification_wrapper_sha256']=sha256(__file__)
        write_jsonl(a.output/name/'per_request.jsonl',rows);dump(a.output/name/'summary.json',result)
        print(json.dumps(dict(task=name,complete=result['complete'],actual_responses=result['actual_responses'],missing=result['missing'],
            conditions={c:r['complete_answer_correct'] for c,r in result['conditions'].items()})))


if __name__=='__main__':main()
