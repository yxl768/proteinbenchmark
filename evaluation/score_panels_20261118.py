"""Verify both archived late follow-ups against evaluator-only targets and actual token IDs."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256,write_jsonl
from evaluation.score_remaining_qa_20261113 import score_row
from evaluation.supplementary_metrics_20261113 import single_pairs,summarize

PANELS={'cdk':('native_cdk2_qa_20261117','native_cdk2_exact_partners_20261117','20561848',99),
        'gate':('cryptobank_aperture_qa_20261118','cryptobank_aperture_20261118','20561862',77)}

def score(panel,archive,expected):
    name,folder,job,n=PANELS[panel]
    exp=ROOT/'experiments'/name;out=ROOT/'review'/folder;native=panel=='cdk'
    assert sha256(archive)==expected
    reqs=read_jsonl(exp/'requests.jsonl');lookup={r['request_id']:r for r in reqs};targets={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')}
    assert len(reqs)==len(lookup)==n and lookup.keys()==targets.keys()
    proto=load(exp/'protocol.json');lock=load(exp/'packet.lock.json')
    assert sha256(exp/'targets_private.jsonl')==proto['target_sha256'] and sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==proto['scorer_sha256']
    hashes=lock['files'] if native else {k:lock[key] for k,key in [('runner.py','runner_sha256'),('requests.jsonl','requests_sha256'),('protocol.json','protocol_sha256'),('base.lock.json','base_lock_sha256')]}
    with ZipFile(ROOT/'deliverables'/(name+'.zip')) as p:
        assert p.testzip() is None
        for f,h in hashes.items():assert hashlib.sha256(p.read(f)).hexdigest()==h
    runtime_dir='results/0/' if native else 'results/'
    tokenizer=Tokenizer.from_file(str(ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json')) if native else AutoTokenizer.from_pretrained(ROOT/'resources/qwen35_27b_20261027',local_files_only=True)
    rows=[];seen=set()
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        def read(f):return json.loads(z.read(f))
        receipt=read('receipt.json');assert receipt['experiment']==name and receipt['job']==job and receipt['response_count']==n and receipt['state']=='COMPLETED'
        acct,=receipt['sacct'].strip().splitlines();a=acct.split('|');assert a[0]==job and a[2:4]==['COMPLETED','0:0']
        for f,h in hashes.items():
            if f.startswith('inputs/'):assert sha256(exp/f)==h
            else:assert hashlib.sha256(z.read(f)).hexdigest()==h
        assert read('packet.lock.json')==lock and read('submission.json')['job'].split(';')[0]==job
        runtime=read(runtime_dir+'runtime.json');done=read(runtime_dir+'completion.json')
        assert runtime['job']==done['job']==job and done['requests']==done['actual_files']==n
        assert runtime['device']=='cpu' and runtime['dtype']=='float32' and runtime['threads']==int(a[5]) and runtime['max_new_tokens']==proto['max_new_tokens']
        assert runtime['runner_sha256']==hashes['runner.py'] and runtime['requests_sha256']==hashes['requests.jsonl']
        if native:
            assert not runtime['do_sample'] and runtime['max_input_tokens']==4096 and runtime['model_manifest_sha256']==hashes['model_manifest.json']
            audit=read(runtime_dir+'input_audit.json')
            assert hashlib.sha256(z.read(runtime_dir+'input_audit.json')).hexdigest()==runtime['input_audit_sha256']
            check,=audit['pairs'];assert audit['passed'] and check['passed'] and check['chains']==2 and check['residues']==558
            assert check['all_backbone_rows_present'] and check['state_features_differ'] and not check['truncated_residues'] and not check['sequence_fallback']
            assert max(check['se3_raw_difference'],check['se3_projected_difference'],check['identical_projected_difference'],*check['identifier_projected_errors'].values())<=.002
        else:
            assert runtime['batch']==8 and runtime['base_revision']==lock['base_revision']
        for f in z.namelist():
            if not f.startswith(runtime_dir+'responses/') or not f.endswith('.json'):continue
            r=read(f);rid=r['request_id'];assert rid==Path(f).stem and rid not in seen
            seen.add(rid);q=lookup[rid];assert q['prompt_sha256']==hashlib.sha256(q['prompt'].encode()).hexdigest()
            assert all(r[k]==v for k,v in q.items() if k not in ['prompt','sequences'])
            assert r['job']==job and r['runner_sha256']==hashes['runner.py'] and len(r['output_ids'])==r['output_tokens']<=proto['max_new_tokens']
            assert 0<r['input_tokens']<=4096-proto['max_new_tokens']
            if native:
                assert r['native_structure_blocks']==len(q['pdb_files']) and r['projection_fusion_flags']==[q['projection_fusion']]*2
                assert r['sequence_sha256']==[hashlib.sha256(s.encode()).hexdigest() for s in q['sequences']]
                decoded=PreTrainedTokenizerBase.clean_up_tokenization(tokenizer.decode(r['output_ids'],skip_special_tokens=True))
            else:
                ids=tokenizer.apply_chat_template([dict(role='user',content=[dict(type='text',text=q['prompt'])])],add_generation_prompt=True,enable_thinking=False)
                assert len(ids)==r['input_tokens'] and hashlib.sha256(json.dumps(ids).encode()).hexdigest()==r['input_ids_sha256']==q['expected_input_ids_sha256']
                decoded=tokenizer.decode(r['output_ids'],skip_special_tokens=True)
            assert decoded==r['raw_response']
            s=score_row(q,targets[rid],r);s.update(at_token_limit=r['output_tokens']==proto['max_new_tokens'],output_tokens=r['output_tokens'],input_tokens=r['input_tokens'])
            rows.append(s)
    assert seen==lookup.keys()
    rows.sort(key=lambda r:(r['question_id'],r['condition']));write_jsonl(out/'per_request.jsonl',rows)
    single=single_pairs(rows);write_jsonl(out/'derived_single_pairs.jsonl',single)
    metrics=summarize(rows+single)
    report=dict(complete=True,questions=proto['questions'],families=1 if native else 4,actual_generations=n,job=job,accounting=a,decoded_responses=len(seen),
        overall_complete_correct=sum(r['complete_answer_correct'] for r in rows),overall_strict_json=sum(r['json_valid'] for r in rows),metrics=metrics,
        outcomes={c:{k:metrics[c][k]['success'] for k in ['json_valid','distances_correct','change_correct','complete_answer_correct']} for c in proto['conditions']},
        source_archive_sha256=expected,scorer_sha256=proto['scorer_sha256'],per_request_sha256=sha256(out/'per_request.jsonl'),
        native_official_input_audit=audit if native else None,actual_threads=int(a[5]),allocated_cpu_hours=int(a[4])*int(a[5])/3600,gpu_hours=0)
    dump(out/'scored_summary.json',report);print(json.dumps({k:report[k] for k in ['job','actual_generations','overall_complete_correct','overall_strict_json','outcomes']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=PANELS);p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True);a=p.parse_args();score(a.panel,a.archive,a.sha256)
