"""Permit the processor's all-text modality metadata; retain the rejected v1 attempt."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from conformation_grounding.io import ROOT,load,dump,sha256

def main():
    old=ROOT/'cluster/pocket_qa_chunked_20261114.py'
    source=old.read_text(encoding='utf8')
    before="assert set(tokens).issubset({'input_ids','attention_mask'}),set(tokens)"
    assert source.count(before)==1
    text=source.replace(before,"assert set(tokens).issubset({'input_ids','attention_mask','mm_token_type_ids'}),set(tokens)\n    if 'mm_token_type_ids' in tokens: assert not tokens['mm_token_type_ids'].any(),'Only text input is allowed'")
    text=text.replace("NAME='pb_pocket_chunked_20261114'","NAME='pb_pocket_chunked_v2_20261114'")
    runner=ROOT/'cluster/pocket_qa_chunked_v2_20261114.py'
    if runner.exists():assert runner.read_text(encoding='utf8')==text
    else:runner.write_text(text,encoding='utf8',newline='\n')
    amendment=load(ROOT/'experiments/pocket_qa_chunked_20261114/amendment.json')
    amendment.update(runner_sha256=sha256(runner),previous_attempt_job='20546435',previous_attempt_runner_sha256=sha256(old),
        metadata_guard_fix='V1 rejected the processor mm_token_type_ids field before validation or formal generation. V2 accepts that existing field only when entirely zero (text-only). All model inputs, including this field, are retained. No change to prefill, equivalence criteria, prompts, labels or scoring.')
    target=ROOT/'experiments/pocket_qa_chunked_v2_20261114';target.mkdir(exist_ok=True)
    ap=target/'amendment.json'
    if ap.exists():assert load(ap)==amendment
    else:dump(ap,amendment)
    original=ROOT/'experiments/pocket_qa_20261114'
    archive=ROOT/'deliverables/pocket_qa_chunked_v2_20261114.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p,n in [(runner,'runner.py'),(original/'requests.jsonl','requests.jsonl'),(original/'protocol.json','protocol.json'),
            (original/'packet.lock.json','packet.lock.json'),(ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json','base.lock.json'),(ap,'amendment.json')]:z.write(p,n)
    oldzip=ROOT/'deliverables/pocket_qa_chunked_20261114.zip'
    deploy=(ROOT/'cluster/deploy_pocket_chunked_20261114.py').read_text(encoding='utf8').replace('pocket_qa_chunked_20261114','pocket_qa_chunked_v2_20261114').replace(sha256(oldzip),sha256(archive))
    (ROOT/'cluster/deploy_pocket_chunked_v2_20261114.py').write_text(deploy,encoding='utf8',newline='\n')
    monitor=(ROOT/'cluster/monitor_pocket_chunked_20261114.py').read_text(encoding='utf8').replace('pocket_qa_chunked_20261114','pocket_qa_chunked_v2_20261114').replace('pocket_chunked_progress','pocket_chunked_v2_progress').replace('pocket_chunked_results','pocket_chunked_v2_results')
    (ROOT/'cluster/monitor_pocket_chunked_v2_20261114.py').write_text(monitor,encoding='utf8',newline='\n')
    print(dict(sha256=sha256(archive),bytes=archive.stat().st_size,runner_sha256=sha256(runner)))

if __name__=='__main__':main()
