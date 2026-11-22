"""Freeze an operational prefill retry without rewriting the original experiment."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from conformation_grounding.io import ROOT, dump, load, sha256


def main():
    original = ROOT/'experiments/pocket_qa_20261114'
    target = ROOT/'experiments/pocket_qa_chunked_20261114'
    source = ROOT/'cluster/pocket_qa_cpu_20261114.py'
    runner = ROOT/'cluster/pocket_qa_chunked_20261114.py'
    lock = load(original/'packet.lock.json')
    assert sha256(source) == lock['runner_sha256']
    text = source.read_text(encoding='utf-8')
    text = text.replace('Frozen three-shard full-heavy-atom pocket QA, CPU only, no prompt truncation.',
                        'Operational chunked-prefill retry of the unchanged frozen pocket QA.')
    text = text.replace("NAME='pb_pocket_qa_20261114'", "NAME='pb_pocket_chunked_20261114'\nCHUNK=1024")
    text = text.replace("('submission.json','packet.lock.json')", "('submission.json','packet.lock.json','amendment.json')")
    text = text.replace("assert sha(__file__)==lock['runner_sha256'] and", "amendment=load(ROOT/'amendment.json')\n    assert sha(__file__)==amendment['runner_sha256']\n    assert amendment['original_runner_sha256']==lock['runner_sha256']\n    assert")
    text = text.replace("import torch,transformers\n", "import torch,transformers\n    assert transformers.__version__=='5.19.0'\n    assert hasattr(transformers.GenerationConfig(),'prefill_chunk_size')\n")
    text = text.replace("attention='sdpa',gpu_seconds=0)", "attention='sdpa',prefill_chunk_size=CHUNK,amendment_sha256=sha(ROOT/'amendment.json'),gpu_seconds=0)")
    needle = "    for r in rows:\n"
    assert text.count(needle) == 1
    text = text.replace(needle, "    validate_prefill(model,processor,rows[0],out,torch)\n"+needle)
    text = text.replace("max_new_tokens=256,use_cache=True)", "max_new_tokens=256,use_cache=True,prefill_chunk_size=CHUNK)")
    text = text.replace("inference_seconds=time.monotonic()-ts))", "inference_seconds=time.monotonic()-ts,prefill_chunk_size=CHUNK,amendment_sha256=sha(ROOT/'amendment.json')))" )
    validator = '''
def validate_prefill(model,processor,row,out,torch):
    """Unscored prefixes exercise recurrent state and attention cache boundaries.

    These are execution tests, not shortened benchmark answers. Formal prompts
    below remain byte-identical and include every deposited heavy atom.
    """
    tokens=processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':row['prompt']}]}],
        add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False)
    assert set(tokens).issubset({'input_ids','attention_mask'}),set(tokens)
    assert tokens['input_ids'].shape[0]==1 and tokens['attention_mask'].all()
    checks=[]
    for length in (2051,3073):
        fixture={k:v[:,:length] for k,v in tokens.items()}
        assert fixture['input_ids'].shape[1]==length
        common=dict(do_sample=False,max_new_tokens=4,use_cache=True,return_dict_in_generate=True,output_scores=True)
        ts=time.monotonic()
        with torch.inference_mode():
            full=model.generate(**fixture,**common)
            chunked=model.generate(**fixture,**common,prefill_chunk_size=CHUNK)
        a=torch.stack(full.scores);b=torch.stack(chunked.scores)
        record=dict(input_tokens=length,chunk_size=CHUNK,output_tokens=full.sequences[0,length:].tolist(),
            input_ids_sha256=hashlib.sha256(json.dumps(fixture['input_ids'][0].tolist()).encode()).hexdigest(),
            greedy_equal=bool(torch.equal(full.sequences,chunked.sequences)),
            max_abs_logit_difference=float((a-b).abs().max()),elapsed_seconds=time.monotonic()-ts)
        checks.append(record)
        save(out/'prefill_validation.json',dict(passed=False,checks=checks,rtol=1e-4,atol=.002,
            scope='Unscored execution tests on input prefixes; no changes to formal prompts or answers.'))
        assert record['greedy_equal'],'Chunked prefill changes greedy validation output'
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        torch.testing.assert_close(a,b,rtol=1e-4,atol=.002)
        del full,chunked,a,b
    save(out/'prefill_validation.json',dict(passed=True,checks=checks,rtol=1e-4,atol=.002,
        scope='Unscored execution tests, batch1 without padding, exact same four greedy output tokens.'))
    print('PREFILL_VALIDATION_PASSED',out.name,flush=True)

'''
    text = text.replace("if __name__=='__main__':",validator+"if __name__=='__main__':")
    # A new file, new directory and new submission receipt preserve every failed attempt.
    if runner.exists(): assert runner.read_text(encoding='utf-8') == text
    else: runner.write_text(text,encoding='utf-8',newline='\n')
    amendment = dict(date='2026-11-14',reason='All three original shards failed before producing any answer: CPU SDPA full-prefill allocation exceeded memory.',
        original_job='20546328',original_runner_sha256=lock['runner_sha256'],runner_sha256=sha256(runner),
        requests_sha256=lock['requests_sha256'],protocol_sha256=lock['protocol_sha256'],original_packet_lock_sha256=sha256(original/'packet.lock.json'),
        operational_change='Use the installed Transformers5.19.0 built-in generation prefill_chunk_size=1024. Batch1, no padding. CPU FP32 SDPA, full context, same greedy decoding and frozen weights.',
        unchanged='All 18 request texts, targets, selection, ordering, geometric thresholds, scoring, model revision, output256 and input49152 limits.',
        validation='Each shard must pass unscored2051/3073-token prefix tests against ordinary prefill: identical four greedy tokens, finite scores, rtol1e-4/atol0.002, before any formal generation. Failure stops the shard.',
        preservation='Original packet, job, logs, zero-output failures and CPU cost retained separately. No answer repair or label-dependent stopping.',
        expected_gpu_seconds=0)
    target.mkdir(parents=True,exist_ok=True)
    ap=target/'amendment.json'
    if ap.exists(): assert load(ap)==amendment
    else: dump(ap,amendment)
    archive=ROOT/'deliverables/pocket_qa_chunked_20261114.zip'
    base=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p,n in [(runner,'runner.py'),(original/'requests.jsonl','requests.jsonl'),(original/'protocol.json','protocol.json'),
                    (original/'packet.lock.json','packet.lock.json'),(base,'base.lock.json'),(ap,'amendment.json')]: z.write(p,n)
    deploy=ROOT/'cluster/deploy_pocket_chunked_20261114.py'
    deploy.write_text('''"""Install the frozen prefill retry in a separate directory; never overwrite old evidence."""
import hashlib,json
from pathlib import Path
from zipfile import ZipFile
source=Path(__file__).resolve().parent/'pocket_qa_chunked_20261114.zip'
expected=%r
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
target=Path.home()/'pocket_qa_chunked_20261114'
allowed={'runner.py','requests.jsonl','protocol.json','packet.lock.json','base.lock.json','amendment.json'}
assert not (target/'submission.json').exists(),'Already submitted'
with ZipFile(source) as z:
    assert len(z.namelist())==6 and set(z.namelist())==allowed
    target.mkdir(exist_ok=True)
    for name in sorted(allowed):
        p=target/name;data=z.read(name)
        if p.exists():assert p.read_bytes()==data,'Refuse to overwrite different files'
        else:p.write_bytes(data)
lock=json.loads((target/'packet.lock.json').read_text());amendment=json.loads((target/'amendment.json').read_text())
for name,key in [('requests.jsonl','requests_sha256'),('protocol.json','protocol_sha256')]:assert hashlib.sha256((target/name).read_bytes()).hexdigest()==lock[key]==amendment[key]
assert hashlib.sha256((target/'runner.py').read_bytes()).hexdigest()==amendment['runner_sha256']
print('INSTALLED_CHUNKED_RETRY',str(target),'requests=18','sha256='+expected,'NOT_SUBMITTED')
''' % sha256(archive),encoding='utf-8',newline='\n')
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha256(archive),amendment_sha256=sha256(ap))))

if __name__=='__main__': main()
