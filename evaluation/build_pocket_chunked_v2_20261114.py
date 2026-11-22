"""Permit the processor's all-text modality metadata; retain the rejected v1 attempt."""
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
    sources = {
        'runner.py': runner,
        'requests.jsonl': original/'requests.jsonl',
        'protocol.json': original/'protocol.json',
        'packet.lock.json': original/'packet.lock.json',
        'base.lock.json': ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json',
        'amendment.json': ap,
    }
    if not archive.exists():
        with ZipFile(archive,'x',ZIP_DEFLATED) as z:
            for name, path in sources.items():
                z.write(path, name)
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(sources) or set(z.namelist()) != sources.keys():
            raise ValueError(f'Unexpected members in {archive}')
        for name, path in sources.items():
            if z.read(name) != path.read_bytes():
                raise ValueError(f'Existing packet member differs: {name}')

    old_digest = sha256(ROOT/'deliverables/pocket_qa_chunked_20261114.zip')
    deploy = (ROOT/'cluster/deploy_pocket_chunked_20261114.py').read_text(encoding='utf-8')
    if deploy.count(old_digest) != 1:
        raise ValueError('The v1 installer does not pin the existing v1 archive')
    deploy = deploy.replace('pocket_qa_chunked_20261114','pocket_qa_chunked_v2_20261114')
    deploy = deploy.replace(old_digest, sha256(archive))

    monitor = (ROOT/'cluster/monitor_pocket_chunked_20261114.py').read_text(encoding='utf-8')
    if monitor.count("'pocket_chunked'") != 1:
        raise ValueError('Expected one v1 monitor output prefix')
    monitor = monitor.replace('pocket_qa_chunked_20261114','pocket_qa_chunked_v2_20261114')
    monitor = monitor.replace("'pocket_chunked'", "'pocket_chunked_v2'")
    for name, source in (
        ('deploy_pocket_chunked_v2_20261114.py', deploy),
        ('monitor_pocket_chunked_v2_20261114.py', monitor),
    ):
        path = ROOT/'cluster'/name
        body = source.encode('utf-8')
        try:
            with path.open('xb') as stream:
                stream.write(body)
        except FileExistsError:
            if path.read_bytes() != body:
                raise ValueError(f'Existing v2 helper differs: {path}') from None
    print(dict(sha256=sha256(archive),bytes=archive.stat().st_size,runner_sha256=sha256(runner)))

if __name__=='__main__':main()
